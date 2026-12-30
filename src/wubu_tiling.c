#include "wubu_tiling.h"
#include "wubu_register.h"
#include "wubu_space.h"
#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
#include <cpuid.h>
#include <immintrin.h>
#define WUBU_HAS_X86_INTRINSICS 1
#endif

/* Runtime-dispatched SIMD: on x86-64/GCC the AVX2 and AVX-512F kernels are
 * always compiled with explicit target attributes so a baseline (-O2) build
 * still reaches them through CPUID + XCR0 dispatch instead of silently
 * falling back to the scalar path. */
#if defined(__x86_64__) && defined(__GNUC__)
#define WUBU_TARGET_AVX2   __attribute__((target("avx2,fma")))
#define WUBU_TARGET_AVX512 __attribute__((target("avx512f")))
#define WUBU_HAS_RUNTIME_SIMD 1
#else
#define WUBU_TARGET_AVX2
#define WUBU_TARGET_AVX512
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

/* Thread-local cache of the CPUID/XCR0 probe so per-call dispatch is a
 * predictable branch instead of a CPUID instruction. */
static WuBuSimdCaps wubu_simd_cached(void)
{
    static _Thread_local WuBuSimdCaps caps;
    static _Thread_local int ready = 0;
    if (!ready) {
        caps = wubu_simd_detect();
        ready = 1;
    }
    return caps;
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

enum {
    WUBU_TILING_OK = 0,
    WUBU_TILING_ERR_ARGUMENT = -1,
    WUBU_TILING_ERR_ALLOC = -2,
    WUBU_TILING_ERR_OVERFLOW = -3,
    WUBU_TILING_ERR_NONFINITE = -4,
    WUBU_TILING_ERR_CAPACITY = -5
};

#define WUBU_PANEL_ALIGN_FLOATS 16u
#define WUBU_SECTION_ALIGN_BYTES 64u

static bool wubu_safe_mul(size_t a, size_t b, size_t *out)
{
    if (a != 0u && b > SIZE_MAX / a) return false;
    *out = a * b;
    return true;
}

static bool wubu_safe_add(size_t a, size_t b, size_t *out)
{
    if (b > SIZE_MAX - a) return false;
    *out = a + b;
    return true;
}

static bool wubu_safe_align_up(size_t n, size_t align, size_t *out)
{
    if (align == 0u) { *out = n; return true; }
    size_t rem = n % align;
    size_t add = (rem == 0u) ? 0u : (align - rem);
    return wubu_safe_add(n, add, out);
}

static size_t wubu_halve_size(size_t v)
{
    return (v / 2u) + (v & 1u);
}

static size_t wubu_cache_bytes(int level)
{
#if defined(_SC_LEVEL1_DCACHE_SIZE) && defined(_SC_LEVEL2_CACHE_SIZE)
    long v;
    if (level <= 1) {
        v = sysconf(_SC_LEVEL1_DCACHE_SIZE);
    } else if (level == 2) {
        v = sysconf(_SC_LEVEL2_CACHE_SIZE);
    } else {
#if defined(_SC_LEVEL3_CACHE_SIZE)
        v = sysconf(_SC_LEVEL3_CACHE_SIZE);
#else
        v = sysconf(_SC_LEVEL2_CACHE_SIZE);
#endif
    }
    if (v > 0) return (size_t)v;
#else
    (void)level;
#endif
    if (level <= 1) return 32u * 1024u;
    if (level == 2) return 256u * 1024u;
    return 8u * 1024u * 1024u;
}

/* Scan a float buffer once, rejecting NaN/Inf and reporting the largest |value|. */
static bool wubu_scan_finite_maxabs(const float *p, size_t n, float *max_abs)
{
    float m = 0.0f;
    if (!p) {
        if (max_abs) *max_abs = 0.0f;
        return false;
    }
    size_t i = 0u;
#if defined(__AVX512F__)
    __m512 vmax = _mm512_setzero_ps();
    const __m512 vzero = _mm512_setzero_ps();
    const __m512 vfltmax = _mm512_set1_ps(FLT_MAX);
    for (; i + 16u <= n; i += 16u) {
        __m512 v = _mm512_loadu_ps(p + i);
        __m512 vabs = _mm512_max_ps(v, _mm512_sub_ps(vzero, v));
        if (_mm512_cmp_ps_mask(vabs, vfltmax, _CMP_LE_OQ) != (__mmask16)0xFFFFu) return false;
        vmax = _mm512_max_ps(vmax, vabs);
    }
    m = _mm512_reduce_max_ps(vmax);
#elif defined(__AVX2__)
    __m256 vmax = _mm256_setzero_ps();
    const __m256 vzero = _mm256_setzero_ps();
    const __m256 vfltmax = _mm256_set1_ps(FLT_MAX);
    for (; i + 8u <= n; i += 8u) {
        __m256 v = _mm256_loadu_ps(p + i);
        __m256 vabs = _mm256_max_ps(v, _mm256_sub_ps(vzero, v));
        if (_mm256_movemask_ps(_mm256_cmp_ps(vabs, vfltmax, _CMP_LE_OQ)) != 0xFF) return false;
        vmax = _mm256_max_ps(vmax, vabs);
    }
    if (i >= 8u) {
        float tmp[8];
        _mm256_storeu_ps(tmp, vmax);
        for (int t = 0; t < 8; t++) {
            if (tmp[t] > m) m = tmp[t];
        }
    }
#endif
    for (; i < n; i++) {
        float v = p[i];
        if (!isfinite(v)) return false;
        float a = fabsf(v);
        if (a > m) m = a;
    }
    if (max_abs) *max_abs = m;
    return true;
}

/* Saturation guard: maps non-finite accumulations into the finite [-bound, bound] range. */
static inline float wubu_clamp_output(float v, float bound)
{
    if (isnan(v)) return 0.0f;
    if (v > bound) return bound;
    if (v < -bound) return -bound;
    return v;
}

static float wubu_gemv_output_bound(void)
{
    return (float)((long double)FLT_MAX * 0.25L);
}

typedef struct {
    size_t a_sz;
    size_t b_sz;
    size_t c_sz;
    size_t ar_sz;
    size_t br_sz;
    size_t alloc_total;
    size_t working_total;
    size_t lda_packed;
    size_t ldb_packed;
    size_t k_regs;
} WuBuTileLayout;

/* Compute the 64-byte-aligned scratch layout for packed A/B panels (and optional
 * f16 register tiles). Every panel row stride is a multiple of 64 bytes so the
 * microkernels can use aligned loads without needing a separate edge buffer. */
static bool wubu_tile_layout(size_t mt, size_t nt, size_t kt, bool use_reg_f16,
                             WuBuTileLayout *out)
{
    memset(out, 0, sizeof(*out));
    if (mt == 0u || nt == 0u || kt == 0u) return true;

    size_t elems = 0u, bytes = 0u;
    if (!wubu_safe_mul(mt, kt, &elems) ||
        !wubu_safe_mul(elems, sizeof(float), &bytes) ||
        !wubu_safe_align_up(bytes, WUBU_SECTION_ALIGN_BYTES, &out->a_sz)) return false;
    out->lda_packed = kt;

    if (!wubu_safe_mul(mt, nt, &elems) ||
        !wubu_safe_mul(elems, sizeof(float), &bytes) ||
        !wubu_safe_align_up(bytes, WUBU_SECTION_ALIGN_BYTES, &out->c_sz)) return false;

    if (use_reg_f16) {
        if (!wubu_safe_mul(nt, kt, &elems) ||
            !wubu_safe_mul(elems, sizeof(float), &bytes) ||
            !wubu_safe_align_up(bytes, WUBU_SECTION_ALIGN_BYTES, &out->b_sz)) return false;
        out->ldb_packed = kt;

        size_t kregs = 0u;
        if (!wubu_safe_align_up(kt, 4u, &kregs)) return false;
        kregs /= 4u;
        out->k_regs = kregs;
        if (!wubu_safe_mul(mt, kregs, &elems) ||
            !wubu_safe_mul(elems, sizeof(uint64_t), &bytes) ||
            !wubu_safe_align_up(bytes, WUBU_SECTION_ALIGN_BYTES, &out->ar_sz)) return false;
        if (!wubu_safe_mul(nt, kregs, &elems) ||
            !wubu_safe_mul(elems, sizeof(uint64_t), &bytes) ||
            !wubu_safe_align_up(bytes, WUBU_SECTION_ALIGN_BYTES, &out->br_sz)) return false;
    } else {
        if (!wubu_safe_mul(kt, nt, &elems) ||
            !wubu_safe_mul(elems, sizeof(float), &bytes) ||
            !wubu_safe_align_up(bytes, WUBU_SECTION_ALIGN_BYTES, &out->b_sz)) return false;
        out->ldb_packed = nt;
    }

    size_t alloc_total = 0u;
    if (!wubu_safe_add(out->a_sz, out->b_sz, &alloc_total) ||
        !wubu_safe_add(alloc_total, use_reg_f16 ? out->c_sz : 0u, &alloc_total) ||
        !wubu_safe_add(alloc_total, out->ar_sz, &alloc_total) ||
        !wubu_safe_add(alloc_total, out->br_sz, &alloc_total)) return false;

    /* The C accumulator tile only exists on the f16 register path; the SIMD
     * and scalar kernels write directly into caller-owned C. Charge only the
     * buffers that are actually allocated so the tile chooser does not shrink
     * mt/nt to pay for an unused scratch buffer. */
    size_t working_total = 0u;
    if (!wubu_safe_add(out->a_sz, out->b_sz, &working_total) ||
        !wubu_safe_add(working_total, use_reg_f16 ? out->c_sz : 0u, &working_total) ||
        !wubu_safe_add(working_total, out->ar_sz, &working_total) ||
        !wubu_safe_add(working_total, out->br_sz, &working_total)) return false;

    out->alloc_total = alloc_total;
    out->working_total = working_total;
    return true;
}

static size_t tile_bytes_for(size_t mt, size_t nt, size_t kt, bool use_reg_f16)
{
    WuBuTileLayout layout;
    if (!wubu_tile_layout(mt, nt, kt, use_reg_f16, &layout)) return SIZE_MAX;
    return layout.working_total;
}

void wubu_tile_choose_shape(size_t M, size_t N, size_t K,
                            const WuBuTileConfig *cfg,
                            size_t *out_mt, size_t *out_nt, size_t *out_kt,
                            size_t *out_scratch_bytes)
{
    if (M == 0u || N == 0u || K == 0u) {
        if (out_mt) *out_mt = 0u;
        if (out_nt) *out_nt = 0u;
        if (out_kt) *out_kt = 0u;
        if (out_scratch_bytes) *out_scratch_bytes = 0u;
        return;
    }

    size_t budget = (cfg && cfg->max_scratch_bytes > 0u) ? cfg->max_scratch_bytes : (48u * 1024u);
    if (budget == 0u) budget = 1u;
    bool use_reg  = cfg ? cfg->use_register_f16 : false;

    size_t mt = (cfg && cfg->force_mt > 0u) ? cfg->force_mt : M;
    size_t nt = (cfg && cfg->force_nt > 0u) ? cfg->force_nt : N;
    size_t kt = (cfg && cfg->force_kt > 0u) ? cfg->force_kt : K;
    if (mt > M) mt = M;
    if (nt > N) nt = N;
    if (kt > K) kt = K;
    if (mt == 0u) mt = 1u;
    if (nt == 0u) nt = 1u;
    if (kt == 0u) kt = 1u;

    /* Derive kt analytically from the L1d budget when not forced (W2500-1609, W2500-1610). */
    if (!cfg || cfg->force_kt == 0u) {
        size_t denom = 0u;
        if (wubu_safe_add(mt, nt, &denom) && denom > 0u) {
            size_t kt_l1 = (budget / sizeof(float)) / denom;
            if (kt_l1 >= 16u) kt_l1 &= ~(size_t)7u;
            if (kt_l1 > 0u && kt_l1 < kt) kt = kt_l1;
        }
    }

    /* The scratch budget bounds the allocated A/B panels. The C accumulator tile
     * lives in caller-owned memory and is streamed once per k-block, so bound it
     * separately by a cache-derived cap to keep accumulation resident instead of
     * charging it against the scratch budget (which would over-shrink the tiles). */
    size_t c_cache_cap = wubu_cache_bytes(2) / 4u;
    if (c_cache_cap == 0u) c_cache_cap = budget;

    WuBuTileLayout layout;
    for (;;) {
        if (!wubu_tile_layout(mt, nt, kt, use_reg, &layout)) break;
        bool scratch_over = layout.alloc_total > budget;
        bool c_over = layout.c_sz > c_cache_cap;
        if (!scratch_over && !c_over) break;
        if (mt <= 1u && nt <= 1u && kt <= 1u) break;
        if (c_over && (mt > 1u || nt > 1u)) {
            if (mt >= nt && mt > 1u)  mt = wubu_halve_size(mt);
            else if (nt > 1u)         nt = wubu_halve_size(nt);
            else if (kt > 1u)         kt = wubu_halve_size(kt);
        } else if (kt >= mt && kt >= nt && kt > 1u) {
            kt = wubu_halve_size(kt);
        } else if (mt >= nt && mt > 1u) {
            mt = wubu_halve_size(mt);
        } else if (nt > 1u) {
            nt = wubu_halve_size(nt);
        } else break;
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

#if defined(WUBU_HAS_RUNTIME_SIMD)
/* W2500-1516: Fast permute + shuffle horizontal sum for __m256 */
WUBU_TARGET_AVX2 static inline float wubu_hsum256_ps(__m256 v)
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

/* ============================================================================
 * Wave 09 lane 3: shared cache-blocked GEMV kernels (GAP-0061/0062/0063).
 * The four public GEMV entry points share one cache-derived plan and one
 * row-block kernel so load, prefetch and edge logic are not duplicated.
 * Row/K blocks and prefetch distance come from the detected cache sizes;
 * aligned streaming loads are used when the operand pointers allow it.
 * ========================================================================== */

static inline float wubu_gemv_eps_floor(void)
{
    return FLT_MIN;
}

/* Cache-derived GEMV k-block: half of L1d, 64-byte aligned, >= one vector. */
static size_t wubu_gemv_kblock(size_t cols)
{
    size_t l1 = wubu_cache_bytes(1);
    size_t kb = (l1 / 2u) / sizeof(float);
    if (kb < 16u) kb = 16u;
    kb &= ~(size_t)15u;
    if (cols > 0u && kb > cols) kb = cols;
    return kb;
}

/* Cache-derived GEMV row block: largest register-friendly row block whose
 * row strip (one k-block wide) still fits in half of L2. */
static size_t wubu_gemv_row_block(size_t cols, size_t max_rows)
{
    size_t l2 = wubu_cache_bytes(2);
    size_t kb = wubu_gemv_kblock(cols);
    if (kb == 0u) kb = (cols > 0u) ? cols : 1u;
    size_t strip_bytes = kb * sizeof(float);
    if (strip_bytes == 0u) strip_bytes = sizeof(float);
    size_t fit = (l2 / 2u) / strip_bytes;
    if (fit >= max_rows) return max_rows;
    if (fit >= 12u) return 12u;
    if (fit >= 8u) return 8u;
    if (fit >= 4u) return 4u;
    if (fit >= 2u) return 2u;
    return 1u;
}

static size_t wubu_gemv_cache_line(void)
{
#if defined(_SC_LEVEL1_DCACHE_LINESIZE)
    long v = sysconf(_SC_LEVEL1_DCACHE_LINESIZE);
    if (v >= 16 && v <= 256) return (size_t)v;
#endif
    return 64u;
}

/* Norm-derived output clamp plus epsilon floor: extreme scale/curvature
 * inputs saturate into a finite range instead of propagating NaN/Inf. */
static inline float wubu_gemv_norm_bound(size_t cols)
{
    long double ceiling = (long double)wubu_gemv_output_bound();
    if (cols > 0u) {
        long double scale = sqrtl((long double)cols);
        if (scale > 1.0L) ceiling /= scale;
    }
    long double floor_v = (long double)wubu_gemv_eps_floor();
    if (ceiling < floor_v) ceiling = floor_v;
    return (float)ceiling;
}

static inline float wubu_gemv_finish(float s, float prev, bool accumulate, float bound)
{
    float v = accumulate ? (prev + s) : s;
    v = wubu_clamp_output(v, bound);
    if (fabsf(v) < wubu_gemv_eps_floor()) v = 0.0f;
    return v;
}

static _Thread_local int wubu_gemv_last_error_state = 0;

static int wubu_gemv_set_error(int code)
{
    wubu_gemv_last_error_state = code;
    return code;
}

int wubu_gemv_last_error_code(void)
{
    return wubu_gemv_last_error_state;
}

static int wubu_gemv_validate(const float *W, const float *x, float *y,
                              size_t rows, size_t cols)
{
    if (!W || !x || !y) return wubu_gemv_set_error(WUBU_TILING_ERR_ARGUMENT);
    size_t total = 0u;
    if (!wubu_safe_mul(rows, cols, &total))
        return wubu_gemv_set_error(WUBU_TILING_ERR_OVERFLOW);
    if (total > SIZE_MAX / sizeof(float))
        return wubu_gemv_set_error(WUBU_TILING_ERR_CAPACITY);
    return wubu_gemv_set_error(WUBU_TILING_OK);
}

typedef struct {
    size_t k_block;
    size_t row_block;
    size_t prefetch_floats;
    bool   prefetch_nta;
    bool   aligned;
    int    isa;
} WuBuGemvPlan;

static int wubu_gemv_isa(void)
{
#if defined(WUBU_HAS_RUNTIME_SIMD)
    WuBuSimdCaps caps = wubu_simd_cached();
    if (caps.has_avx512f && caps.xcr0_avx512) return 512;
    if (caps.has_avx2 && caps.has_fma && caps.xcr0_avx) return 2;
#endif
    return 0;
}

static WuBuGemvPlan wubu_gemv_plan(const float *W, const float *x,
                                   size_t rows, size_t cols)
{
    WuBuGemvPlan plan;
    memset(&plan, 0, sizeof(plan));
    plan.isa = wubu_gemv_isa();
    size_t plan_total = 0u;
    if (wubu_safe_mul(rows, cols, &plan_total) &&
        plan_total < wubu_cache_bytes(1) / sizeof(float)) {
        plan.isa = 0;
    }
    size_t max_rows = (plan.isa == 512) ? 16u : 12u;
    if (max_rows < 8u) max_rows = 8u;
    plan.k_block = wubu_gemv_kblock(cols);
    plan.row_block = wubu_gemv_row_block(cols, max_rows);
    size_t line = wubu_gemv_cache_line();
    size_t pf = (4u * line) / sizeof(float);
    if (pf < 16u) pf = 16u;
    plan.prefetch_floats = pf;
    plan.prefetch_nta = false;
    size_t align_req = (plan.isa == 512) ? 64u : 32u;
    size_t step = (plan.isa == 512) ? 16u : 8u;
    plan.aligned = (plan.isa != 0) &&
                   (((uintptr_t)W & (align_req - 1u)) == 0u) &&
                   (((uintptr_t)x & (align_req - 1u)) == 0u) &&
                   ((cols % step) == 0u);
    return plan;
}

#if defined(WUBU_HAS_RUNTIME_SIMD)

#define WUBU_GEMV_AVX2_BODY8(LOAD, HINT) \
    const float *w0 = W; \
    const float *w1 = W + 1u * stride; \
    const float *w2 = W + 2u * stride; \
    const float *w3 = W + 3u * stride; \
    const float *w4 = W + 4u * stride; \
    const float *w5 = W + 5u * stride; \
    const float *w6 = W + 6u * stride; \
    const float *w7 = W + 7u * stride; \
    __m256 a0 = _mm256_setzero_ps(); \
    __m256 a1 = _mm256_setzero_ps(); \
    __m256 a2 = _mm256_setzero_ps(); \
    __m256 a3 = _mm256_setzero_ps(); \
    __m256 a4 = _mm256_setzero_ps(); \
    __m256 a5 = _mm256_setzero_ps(); \
    __m256 a6 = _mm256_setzero_ps(); \
    __m256 a7 = _mm256_setzero_ps(); \
    size_t k = 0u; \
    for (; k + 8u <= len; k += 8u) { \
        if (k + pf < len) { \
            _mm_prefetch((const char *)(w0 + k + pf), HINT); \
            _mm_prefetch((const char *)(w1 + k + pf), HINT); \
            _mm_prefetch((const char *)(w2 + k + pf), HINT); \
            _mm_prefetch((const char *)(w3 + k + pf), HINT); \
            _mm_prefetch((const char *)(w4 + k + pf), HINT); \
            _mm_prefetch((const char *)(w5 + k + pf), HINT); \
            _mm_prefetch((const char *)(w6 + k + pf), HINT); \
            _mm_prefetch((const char *)(w7 + k + pf), HINT); \
        } \
        __m256 vx = LOAD(x + k); \
        a0 = _mm256_fmadd_ps(LOAD(w0 + k), vx, a0); \
        a1 = _mm256_fmadd_ps(LOAD(w1 + k), vx, a1); \
        a2 = _mm256_fmadd_ps(LOAD(w2 + k), vx, a2); \
        a3 = _mm256_fmadd_ps(LOAD(w3 + k), vx, a3); \
        a4 = _mm256_fmadd_ps(LOAD(w4 + k), vx, a4); \
        a5 = _mm256_fmadd_ps(LOAD(w5 + k), vx, a5); \
        a6 = _mm256_fmadd_ps(LOAD(w6 + k), vx, a6); \
        a7 = _mm256_fmadd_ps(LOAD(w7 + k), vx, a7); \
    } \
    float t0 = wubu_hsum256_ps(a0); \
    float t1 = wubu_hsum256_ps(a1); \
    float t2 = wubu_hsum256_ps(a2); \
    float t3 = wubu_hsum256_ps(a3); \
    float t4 = wubu_hsum256_ps(a4); \
    float t5 = wubu_hsum256_ps(a5); \
    float t6 = wubu_hsum256_ps(a6); \
    float t7 = wubu_hsum256_ps(a7); \
    for (; k < len; k++) { \
        float xk = x[k]; \
        t0 += w0[k] * xk; \
        t1 += w1[k] * xk; \
        t2 += w2[k] * xk; \
        t3 += w3[k] * xk; \
        t4 += w4[k] * xk; \
        t5 += w5[k] * xk; \
        t6 += w6[k] * xk; \
        t7 += w7[k] * xk; \
    } \
    s[0] += t0; \
    s[1] += t1; \
    s[2] += t2; \
    s[3] += t3; \
    s[4] += t4; \
    s[5] += t5; \
    s[6] += t6; \
    s[7] += t7; \
    _mm256_zeroupper();

#define WUBU_GEMV_AVX2_BODY12(LOAD, HINT) \
    const float *w0 = W; \
    const float *w1 = W + 1u * stride; \
    const float *w2 = W + 2u * stride; \
    const float *w3 = W + 3u * stride; \
    const float *w4 = W + 4u * stride; \
    const float *w5 = W + 5u * stride; \
    const float *w6 = W + 6u * stride; \
    const float *w7 = W + 7u * stride; \
    const float *w8 = W + 8u * stride; \
    const float *w9 = W + 9u * stride; \
    const float *w10 = W + 10u * stride; \
    const float *w11 = W + 11u * stride; \
    __m256 a0 = _mm256_setzero_ps(); \
    __m256 a1 = _mm256_setzero_ps(); \
    __m256 a2 = _mm256_setzero_ps(); \
    __m256 a3 = _mm256_setzero_ps(); \
    __m256 a4 = _mm256_setzero_ps(); \
    __m256 a5 = _mm256_setzero_ps(); \
    __m256 a6 = _mm256_setzero_ps(); \
    __m256 a7 = _mm256_setzero_ps(); \
    __m256 a8 = _mm256_setzero_ps(); \
    __m256 a9 = _mm256_setzero_ps(); \
    __m256 a10 = _mm256_setzero_ps(); \
    __m256 a11 = _mm256_setzero_ps(); \
    size_t k = 0u; \
    for (; k + 8u <= len; k += 8u) { \
        if (k + pf < len) { \
            _mm_prefetch((const char *)(w0 + k + pf), HINT); \
            _mm_prefetch((const char *)(w1 + k + pf), HINT); \
            _mm_prefetch((const char *)(w2 + k + pf), HINT); \
            _mm_prefetch((const char *)(w3 + k + pf), HINT); \
            _mm_prefetch((const char *)(w4 + k + pf), HINT); \
            _mm_prefetch((const char *)(w5 + k + pf), HINT); \
            _mm_prefetch((const char *)(w6 + k + pf), HINT); \
            _mm_prefetch((const char *)(w7 + k + pf), HINT); \
            _mm_prefetch((const char *)(w8 + k + pf), HINT); \
            _mm_prefetch((const char *)(w9 + k + pf), HINT); \
            _mm_prefetch((const char *)(w10 + k + pf), HINT); \
            _mm_prefetch((const char *)(w11 + k + pf), HINT); \
        } \
        __m256 vx = LOAD(x + k); \
        a0 = _mm256_fmadd_ps(LOAD(w0 + k), vx, a0); \
        a1 = _mm256_fmadd_ps(LOAD(w1 + k), vx, a1); \
        a2 = _mm256_fmadd_ps(LOAD(w2 + k), vx, a2); \
        a3 = _mm256_fmadd_ps(LOAD(w3 + k), vx, a3); \
        a4 = _mm256_fmadd_ps(LOAD(w4 + k), vx, a4); \
        a5 = _mm256_fmadd_ps(LOAD(w5 + k), vx, a5); \
        a6 = _mm256_fmadd_ps(LOAD(w6 + k), vx, a6); \
        a7 = _mm256_fmadd_ps(LOAD(w7 + k), vx, a7); \
        a8 = _mm256_fmadd_ps(LOAD(w8 + k), vx, a8); \
        a9 = _mm256_fmadd_ps(LOAD(w9 + k), vx, a9); \
        a10 = _mm256_fmadd_ps(LOAD(w10 + k), vx, a10); \
        a11 = _mm256_fmadd_ps(LOAD(w11 + k), vx, a11); \
    } \
    float t0 = wubu_hsum256_ps(a0); \
    float t1 = wubu_hsum256_ps(a1); \
    float t2 = wubu_hsum256_ps(a2); \
    float t3 = wubu_hsum256_ps(a3); \
    float t4 = wubu_hsum256_ps(a4); \
    float t5 = wubu_hsum256_ps(a5); \
    float t6 = wubu_hsum256_ps(a6); \
    float t7 = wubu_hsum256_ps(a7); \
    float t8 = wubu_hsum256_ps(a8); \
    float t9 = wubu_hsum256_ps(a9); \
    float t10 = wubu_hsum256_ps(a10); \
    float t11 = wubu_hsum256_ps(a11); \
    for (; k < len; k++) { \
        float xk = x[k]; \
        t0 += w0[k] * xk; \
        t1 += w1[k] * xk; \
        t2 += w2[k] * xk; \
        t3 += w3[k] * xk; \
        t4 += w4[k] * xk; \
        t5 += w5[k] * xk; \
        t6 += w6[k] * xk; \
        t7 += w7[k] * xk; \
        t8 += w8[k] * xk; \
        t9 += w9[k] * xk; \
        t10 += w10[k] * xk; \
        t11 += w11[k] * xk; \
    } \
    s[0] += t0; \
    s[1] += t1; \
    s[2] += t2; \
    s[3] += t3; \
    s[4] += t4; \
    s[5] += t5; \
    s[6] += t6; \
    s[7] += t7; \
    s[8] += t8; \
    s[9] += t9; \
    s[10] += t10; \
    s[11] += t11; \
    _mm256_zeroupper();

#define WUBU_GEMV_AVX512_BODY8(LOAD, HINT) \
    const float *w0 = W; \
    const float *w1 = W + 1u * stride; \
    const float *w2 = W + 2u * stride; \
    const float *w3 = W + 3u * stride; \
    const float *w4 = W + 4u * stride; \
    const float *w5 = W + 5u * stride; \
    const float *w6 = W + 6u * stride; \
    const float *w7 = W + 7u * stride; \
    __m512 a0 = _mm512_setzero_ps(); \
    __m512 a1 = _mm512_setzero_ps(); \
    __m512 a2 = _mm512_setzero_ps(); \
    __m512 a3 = _mm512_setzero_ps(); \
    __m512 a4 = _mm512_setzero_ps(); \
    __m512 a5 = _mm512_setzero_ps(); \
    __m512 a6 = _mm512_setzero_ps(); \
    __m512 a7 = _mm512_setzero_ps(); \
    size_t k = 0u; \
    for (; k + 16u <= len; k += 16u) { \
        if (k + pf < len) { \
            _mm_prefetch((const char *)(w0 + k + pf), HINT); \
            _mm_prefetch((const char *)(w1 + k + pf), HINT); \
            _mm_prefetch((const char *)(w2 + k + pf), HINT); \
            _mm_prefetch((const char *)(w3 + k + pf), HINT); \
            _mm_prefetch((const char *)(w4 + k + pf), HINT); \
            _mm_prefetch((const char *)(w5 + k + pf), HINT); \
            _mm_prefetch((const char *)(w6 + k + pf), HINT); \
            _mm_prefetch((const char *)(w7 + k + pf), HINT); \
        } \
        __m512 vx = LOAD(x + k); \
        a0 = _mm512_fmadd_ps(LOAD(w0 + k), vx, a0); \
        a1 = _mm512_fmadd_ps(LOAD(w1 + k), vx, a1); \
        a2 = _mm512_fmadd_ps(LOAD(w2 + k), vx, a2); \
        a3 = _mm512_fmadd_ps(LOAD(w3 + k), vx, a3); \
        a4 = _mm512_fmadd_ps(LOAD(w4 + k), vx, a4); \
        a5 = _mm512_fmadd_ps(LOAD(w5 + k), vx, a5); \
        a6 = _mm512_fmadd_ps(LOAD(w6 + k), vx, a6); \
        a7 = _mm512_fmadd_ps(LOAD(w7 + k), vx, a7); \
    } \
    float t0 = _mm512_reduce_add_ps(a0); \
    float t1 = _mm512_reduce_add_ps(a1); \
    float t2 = _mm512_reduce_add_ps(a2); \
    float t3 = _mm512_reduce_add_ps(a3); \
    float t4 = _mm512_reduce_add_ps(a4); \
    float t5 = _mm512_reduce_add_ps(a5); \
    float t6 = _mm512_reduce_add_ps(a6); \
    float t7 = _mm512_reduce_add_ps(a7); \
    for (; k < len; k++) { \
        float xk = x[k]; \
        t0 += w0[k] * xk; \
        t1 += w1[k] * xk; \
        t2 += w2[k] * xk; \
        t3 += w3[k] * xk; \
        t4 += w4[k] * xk; \
        t5 += w5[k] * xk; \
        t6 += w6[k] * xk; \
        t7 += w7[k] * xk; \
    } \
    s[0] += t0; \
    s[1] += t1; \
    s[2] += t2; \
    s[3] += t3; \
    s[4] += t4; \
    s[5] += t5; \
    s[6] += t6; \
    s[7] += t7;

#define WUBU_GEMV_AVX512_BODY12(LOAD, HINT) \
    const float *w0 = W; \
    const float *w1 = W + 1u * stride; \
    const float *w2 = W + 2u * stride; \
    const float *w3 = W + 3u * stride; \
    const float *w4 = W + 4u * stride; \
    const float *w5 = W + 5u * stride; \
    const float *w6 = W + 6u * stride; \
    const float *w7 = W + 7u * stride; \
    const float *w8 = W + 8u * stride; \
    const float *w9 = W + 9u * stride; \
    const float *w10 = W + 10u * stride; \
    const float *w11 = W + 11u * stride; \
    __m512 a0 = _mm512_setzero_ps(); \
    __m512 a1 = _mm512_setzero_ps(); \
    __m512 a2 = _mm512_setzero_ps(); \
    __m512 a3 = _mm512_setzero_ps(); \
    __m512 a4 = _mm512_setzero_ps(); \
    __m512 a5 = _mm512_setzero_ps(); \
    __m512 a6 = _mm512_setzero_ps(); \
    __m512 a7 = _mm512_setzero_ps(); \
    __m512 a8 = _mm512_setzero_ps(); \
    __m512 a9 = _mm512_setzero_ps(); \
    __m512 a10 = _mm512_setzero_ps(); \
    __m512 a11 = _mm512_setzero_ps(); \
    size_t k = 0u; \
    for (; k + 16u <= len; k += 16u) { \
        if (k + pf < len) { \
            _mm_prefetch((const char *)(w0 + k + pf), HINT); \
            _mm_prefetch((const char *)(w1 + k + pf), HINT); \
            _mm_prefetch((const char *)(w2 + k + pf), HINT); \
            _mm_prefetch((const char *)(w3 + k + pf), HINT); \
            _mm_prefetch((const char *)(w4 + k + pf), HINT); \
            _mm_prefetch((const char *)(w5 + k + pf), HINT); \
            _mm_prefetch((const char *)(w6 + k + pf), HINT); \
            _mm_prefetch((const char *)(w7 + k + pf), HINT); \
            _mm_prefetch((const char *)(w8 + k + pf), HINT); \
            _mm_prefetch((const char *)(w9 + k + pf), HINT); \
            _mm_prefetch((const char *)(w10 + k + pf), HINT); \
            _mm_prefetch((const char *)(w11 + k + pf), HINT); \
        } \
        __m512 vx = LOAD(x + k); \
        a0 = _mm512_fmadd_ps(LOAD(w0 + k), vx, a0); \
        a1 = _mm512_fmadd_ps(LOAD(w1 + k), vx, a1); \
        a2 = _mm512_fmadd_ps(LOAD(w2 + k), vx, a2); \
        a3 = _mm512_fmadd_ps(LOAD(w3 + k), vx, a3); \
        a4 = _mm512_fmadd_ps(LOAD(w4 + k), vx, a4); \
        a5 = _mm512_fmadd_ps(LOAD(w5 + k), vx, a5); \
        a6 = _mm512_fmadd_ps(LOAD(w6 + k), vx, a6); \
        a7 = _mm512_fmadd_ps(LOAD(w7 + k), vx, a7); \
        a8 = _mm512_fmadd_ps(LOAD(w8 + k), vx, a8); \
        a9 = _mm512_fmadd_ps(LOAD(w9 + k), vx, a9); \
        a10 = _mm512_fmadd_ps(LOAD(w10 + k), vx, a10); \
        a11 = _mm512_fmadd_ps(LOAD(w11 + k), vx, a11); \
    } \
    float t0 = _mm512_reduce_add_ps(a0); \
    float t1 = _mm512_reduce_add_ps(a1); \
    float t2 = _mm512_reduce_add_ps(a2); \
    float t3 = _mm512_reduce_add_ps(a3); \
    float t4 = _mm512_reduce_add_ps(a4); \
    float t5 = _mm512_reduce_add_ps(a5); \
    float t6 = _mm512_reduce_add_ps(a6); \
    float t7 = _mm512_reduce_add_ps(a7); \
    float t8 = _mm512_reduce_add_ps(a8); \
    float t9 = _mm512_reduce_add_ps(a9); \
    float t10 = _mm512_reduce_add_ps(a10); \
    float t11 = _mm512_reduce_add_ps(a11); \
    for (; k < len; k++) { \
        float xk = x[k]; \
        t0 += w0[k] * xk; \
        t1 += w1[k] * xk; \
        t2 += w2[k] * xk; \
        t3 += w3[k] * xk; \
        t4 += w4[k] * xk; \
        t5 += w5[k] * xk; \
        t6 += w6[k] * xk; \
        t7 += w7[k] * xk; \
        t8 += w8[k] * xk; \
        t9 += w9[k] * xk; \
        t10 += w10[k] * xk; \
        t11 += w11[k] * xk; \
    } \
    s[0] += t0; \
    s[1] += t1; \
    s[2] += t2; \
    s[3] += t3; \
    s[4] += t4; \
    s[5] += t5; \
    s[6] += t6; \
    s[7] += t7; \
    s[8] += t8; \
    s[9] += t9; \
    s[10] += t10; \
    s[11] += t11;

#define WUBU_GEMV_AVX512_BODY16(LOAD, HINT) \
    const float *w0 = W; \
    const float *w1 = W + 1u * stride; \
    const float *w2 = W + 2u * stride; \
    const float *w3 = W + 3u * stride; \
    const float *w4 = W + 4u * stride; \
    const float *w5 = W + 5u * stride; \
    const float *w6 = W + 6u * stride; \
    const float *w7 = W + 7u * stride; \
    const float *w8 = W + 8u * stride; \
    const float *w9 = W + 9u * stride; \
    const float *w10 = W + 10u * stride; \
    const float *w11 = W + 11u * stride; \
    const float *w12 = W + 12u * stride; \
    const float *w13 = W + 13u * stride; \
    const float *w14 = W + 14u * stride; \
    const float *w15 = W + 15u * stride; \
    __m512 a0 = _mm512_setzero_ps(); \
    __m512 a1 = _mm512_setzero_ps(); \
    __m512 a2 = _mm512_setzero_ps(); \
    __m512 a3 = _mm512_setzero_ps(); \
    __m512 a4 = _mm512_setzero_ps(); \
    __m512 a5 = _mm512_setzero_ps(); \
    __m512 a6 = _mm512_setzero_ps(); \
    __m512 a7 = _mm512_setzero_ps(); \
    __m512 a8 = _mm512_setzero_ps(); \
    __m512 a9 = _mm512_setzero_ps(); \
    __m512 a10 = _mm512_setzero_ps(); \
    __m512 a11 = _mm512_setzero_ps(); \
    __m512 a12 = _mm512_setzero_ps(); \
    __m512 a13 = _mm512_setzero_ps(); \
    __m512 a14 = _mm512_setzero_ps(); \
    __m512 a15 = _mm512_setzero_ps(); \
    size_t k = 0u; \
    for (; k + 16u <= len; k += 16u) { \
        if (k + pf < len) { \
            _mm_prefetch((const char *)(w0 + k + pf), HINT); \
            _mm_prefetch((const char *)(w1 + k + pf), HINT); \
            _mm_prefetch((const char *)(w2 + k + pf), HINT); \
            _mm_prefetch((const char *)(w3 + k + pf), HINT); \
            _mm_prefetch((const char *)(w4 + k + pf), HINT); \
            _mm_prefetch((const char *)(w5 + k + pf), HINT); \
            _mm_prefetch((const char *)(w6 + k + pf), HINT); \
            _mm_prefetch((const char *)(w7 + k + pf), HINT); \
            _mm_prefetch((const char *)(w8 + k + pf), HINT); \
            _mm_prefetch((const char *)(w9 + k + pf), HINT); \
            _mm_prefetch((const char *)(w10 + k + pf), HINT); \
            _mm_prefetch((const char *)(w11 + k + pf), HINT); \
            _mm_prefetch((const char *)(w12 + k + pf), HINT); \
            _mm_prefetch((const char *)(w13 + k + pf), HINT); \
            _mm_prefetch((const char *)(w14 + k + pf), HINT); \
            _mm_prefetch((const char *)(w15 + k + pf), HINT); \
        } \
        __m512 vx = LOAD(x + k); \
        a0 = _mm512_fmadd_ps(LOAD(w0 + k), vx, a0); \
        a1 = _mm512_fmadd_ps(LOAD(w1 + k), vx, a1); \
        a2 = _mm512_fmadd_ps(LOAD(w2 + k), vx, a2); \
        a3 = _mm512_fmadd_ps(LOAD(w3 + k), vx, a3); \
        a4 = _mm512_fmadd_ps(LOAD(w4 + k), vx, a4); \
        a5 = _mm512_fmadd_ps(LOAD(w5 + k), vx, a5); \
        a6 = _mm512_fmadd_ps(LOAD(w6 + k), vx, a6); \
        a7 = _mm512_fmadd_ps(LOAD(w7 + k), vx, a7); \
        a8 = _mm512_fmadd_ps(LOAD(w8 + k), vx, a8); \
        a9 = _mm512_fmadd_ps(LOAD(w9 + k), vx, a9); \
        a10 = _mm512_fmadd_ps(LOAD(w10 + k), vx, a10); \
        a11 = _mm512_fmadd_ps(LOAD(w11 + k), vx, a11); \
        a12 = _mm512_fmadd_ps(LOAD(w12 + k), vx, a12); \
        a13 = _mm512_fmadd_ps(LOAD(w13 + k), vx, a13); \
        a14 = _mm512_fmadd_ps(LOAD(w14 + k), vx, a14); \
        a15 = _mm512_fmadd_ps(LOAD(w15 + k), vx, a15); \
    } \
    float t0 = _mm512_reduce_add_ps(a0); \
    float t1 = _mm512_reduce_add_ps(a1); \
    float t2 = _mm512_reduce_add_ps(a2); \
    float t3 = _mm512_reduce_add_ps(a3); \
    float t4 = _mm512_reduce_add_ps(a4); \
    float t5 = _mm512_reduce_add_ps(a5); \
    float t6 = _mm512_reduce_add_ps(a6); \
    float t7 = _mm512_reduce_add_ps(a7); \
    float t8 = _mm512_reduce_add_ps(a8); \
    float t9 = _mm512_reduce_add_ps(a9); \
    float t10 = _mm512_reduce_add_ps(a10); \
    float t11 = _mm512_reduce_add_ps(a11); \
    float t12 = _mm512_reduce_add_ps(a12); \
    float t13 = _mm512_reduce_add_ps(a13); \
    float t14 = _mm512_reduce_add_ps(a14); \
    float t15 = _mm512_reduce_add_ps(a15); \
    for (; k < len; k++) { \
        float xk = x[k]; \
        t0 += w0[k] * xk; \
        t1 += w1[k] * xk; \
        t2 += w2[k] * xk; \
        t3 += w3[k] * xk; \
        t4 += w4[k] * xk; \
        t5 += w5[k] * xk; \
        t6 += w6[k] * xk; \
        t7 += w7[k] * xk; \
        t8 += w8[k] * xk; \
        t9 += w9[k] * xk; \
        t10 += w10[k] * xk; \
        t11 += w11[k] * xk; \
        t12 += w12[k] * xk; \
        t13 += w13[k] * xk; \
        t14 += w14[k] * xk; \
        t15 += w15[k] * xk; \
    } \
    s[0] += t0; \
    s[1] += t1; \
    s[2] += t2; \
    s[3] += t3; \
    s[4] += t4; \
    s[5] += t5; \
    s[6] += t6; \
    s[7] += t7; \
    s[8] += t8; \
    s[9] += t9; \
    s[10] += t10; \
    s[11] += t11; \
    s[12] += t12; \
    s[13] += t13; \
    s[14] += t14; \
    s[15] += t15;

#define WUBU_GEMV_AVX2_DEFINE8(NAME, LOAD, HINT) \
WUBU_TARGET_AVX2 static void NAME(const float *W, const float *x, float *s, \
                          size_t stride, size_t len, size_t pf) \
{ WUBU_GEMV_AVX2_BODY8(LOAD, HINT) }

#define WUBU_GEMV_AVX2_DEFINE12(NAME, LOAD, HINT) \
WUBU_TARGET_AVX2 static void NAME(const float *W, const float *x, float *s, \
                          size_t stride, size_t len, size_t pf) \
{ WUBU_GEMV_AVX2_BODY12(LOAD, HINT) }

#define WUBU_GEMV_AVX512_DEFINE8(NAME, LOAD, HINT) \
WUBU_TARGET_AVX512 static void NAME(const float *W, const float *x, float *s, \
                          size_t stride, size_t len, size_t pf) \
{ WUBU_GEMV_AVX512_BODY8(LOAD, HINT) }

#define WUBU_GEMV_AVX512_DEFINE12(NAME, LOAD, HINT) \
WUBU_TARGET_AVX512 static void NAME(const float *W, const float *x, float *s, \
                          size_t stride, size_t len, size_t pf) \
{ WUBU_GEMV_AVX512_BODY12(LOAD, HINT) }

#define WUBU_GEMV_AVX512_DEFINE16(NAME, LOAD, HINT) \
WUBU_TARGET_AVX512 static void NAME(const float *W, const float *x, float *s, \
                          size_t stride, size_t len, size_t pf) \
{ WUBU_GEMV_AVX512_BODY16(LOAD, HINT) }

WUBU_GEMV_AVX2_DEFINE8(wubu_gemv_avx2_k8_a_nta, _mm256_load_ps, _MM_HINT_NTA)
WUBU_GEMV_AVX2_DEFINE8(wubu_gemv_avx2_k8_a_t0, _mm256_load_ps, _MM_HINT_T0)
WUBU_GEMV_AVX2_DEFINE8(wubu_gemv_avx2_k8_u_nta, _mm256_loadu_ps, _MM_HINT_NTA)
WUBU_GEMV_AVX2_DEFINE8(wubu_gemv_avx2_k8_u_t0, _mm256_loadu_ps, _MM_HINT_T0)
WUBU_GEMV_AVX2_DEFINE12(wubu_gemv_avx2_k12_a_nta, _mm256_load_ps, _MM_HINT_NTA)
WUBU_GEMV_AVX2_DEFINE12(wubu_gemv_avx2_k12_a_t0, _mm256_load_ps, _MM_HINT_T0)
WUBU_GEMV_AVX2_DEFINE12(wubu_gemv_avx2_k12_u_nta, _mm256_loadu_ps, _MM_HINT_NTA)
WUBU_GEMV_AVX2_DEFINE12(wubu_gemv_avx2_k12_u_t0, _mm256_loadu_ps, _MM_HINT_T0)
WUBU_GEMV_AVX512_DEFINE8(wubu_gemv_avx512_k8_a_nta, _mm512_load_ps, _MM_HINT_NTA)
WUBU_GEMV_AVX512_DEFINE8(wubu_gemv_avx512_k8_a_t0, _mm512_load_ps, _MM_HINT_T0)
WUBU_GEMV_AVX512_DEFINE8(wubu_gemv_avx512_k8_u_nta, _mm512_loadu_ps, _MM_HINT_NTA)
WUBU_GEMV_AVX512_DEFINE8(wubu_gemv_avx512_k8_u_t0, _mm512_loadu_ps, _MM_HINT_T0)
WUBU_GEMV_AVX512_DEFINE12(wubu_gemv_avx512_k12_a_nta, _mm512_load_ps, _MM_HINT_NTA)
WUBU_GEMV_AVX512_DEFINE12(wubu_gemv_avx512_k12_a_t0, _mm512_load_ps, _MM_HINT_T0)
WUBU_GEMV_AVX512_DEFINE12(wubu_gemv_avx512_k12_u_nta, _mm512_loadu_ps, _MM_HINT_NTA)
WUBU_GEMV_AVX512_DEFINE12(wubu_gemv_avx512_k12_u_t0, _mm512_loadu_ps, _MM_HINT_T0)
WUBU_GEMV_AVX512_DEFINE16(wubu_gemv_avx512_k16_a_nta, _mm512_load_ps, _MM_HINT_NTA)
WUBU_GEMV_AVX512_DEFINE16(wubu_gemv_avx512_k16_a_t0, _mm512_load_ps, _MM_HINT_T0)
WUBU_GEMV_AVX512_DEFINE16(wubu_gemv_avx512_k16_u_nta, _mm512_loadu_ps, _MM_HINT_NTA)
WUBU_GEMV_AVX512_DEFINE16(wubu_gemv_avx512_k16_u_t0, _mm512_loadu_ps, _MM_HINT_T0)

static void wubu_gemv_avx2_dispatch_k8(const float *W, const float *x, float *s,
                              size_t stride, size_t len, bool aligned,
                              bool nta, size_t pf)
{
    if (nta) {
        if (aligned) wubu_gemv_avx2_k8_a_nta(W, x, s, stride, len, pf);
        else wubu_gemv_avx2_k8_u_nta(W, x, s, stride, len, pf);
    } else {
        if (aligned) wubu_gemv_avx2_k8_a_t0(W, x, s, stride, len, pf);
        else wubu_gemv_avx2_k8_u_t0(W, x, s, stride, len, pf);
    }
}

static void wubu_gemv_avx2_dispatch_k12(const float *W, const float *x, float *s,
                              size_t stride, size_t len, bool aligned,
                              bool nta, size_t pf)
{
    if (nta) {
        if (aligned) wubu_gemv_avx2_k12_a_nta(W, x, s, stride, len, pf);
        else wubu_gemv_avx2_k12_u_nta(W, x, s, stride, len, pf);
    } else {
        if (aligned) wubu_gemv_avx2_k12_a_t0(W, x, s, stride, len, pf);
        else wubu_gemv_avx2_k12_u_t0(W, x, s, stride, len, pf);
    }
}

static void wubu_gemv_avx512_dispatch_k8(const float *W, const float *x, float *s,
                              size_t stride, size_t len, bool aligned,
                              bool nta, size_t pf)
{
    if (nta) {
        if (aligned) wubu_gemv_avx512_k8_a_nta(W, x, s, stride, len, pf);
        else wubu_gemv_avx512_k8_u_nta(W, x, s, stride, len, pf);
    } else {
        if (aligned) wubu_gemv_avx512_k8_a_t0(W, x, s, stride, len, pf);
        else wubu_gemv_avx512_k8_u_t0(W, x, s, stride, len, pf);
    }
}

static void wubu_gemv_avx512_dispatch_k12(const float *W, const float *x, float *s,
                              size_t stride, size_t len, bool aligned,
                              bool nta, size_t pf)
{
    if (nta) {
        if (aligned) wubu_gemv_avx512_k12_a_nta(W, x, s, stride, len, pf);
        else wubu_gemv_avx512_k12_u_nta(W, x, s, stride, len, pf);
    } else {
        if (aligned) wubu_gemv_avx512_k12_a_t0(W, x, s, stride, len, pf);
        else wubu_gemv_avx512_k12_u_t0(W, x, s, stride, len, pf);
    }
}

static void wubu_gemv_avx512_dispatch_k16(const float *W, const float *x, float *s,
                              size_t stride, size_t len, bool aligned,
                              bool nta, size_t pf)
{
    if (nta) {
        if (aligned) wubu_gemv_avx512_k16_a_nta(W, x, s, stride, len, pf);
        else wubu_gemv_avx512_k16_u_nta(W, x, s, stride, len, pf);
    } else {
        if (aligned) wubu_gemv_avx512_k16_a_t0(W, x, s, stride, len, pf);
        else wubu_gemv_avx512_k16_u_t0(W, x, s, stride, len, pf);
    }
}

#endif /* WUBU_HAS_RUNTIME_SIMD */

static void wubu_gemv_block_f32(const float *W, const float *x, float *s,
                                size_t nrows, size_t stride, size_t len,
                                const WuBuGemvPlan *plan)
{
    if (nrows == 0u || len == 0u) return;
#if defined(WUBU_HAS_RUNTIME_SIMD)
    if (plan->isa == 512 && len >= 16u && nrows >= 8u) {
        if (nrows == 12u) {
            wubu_gemv_avx512_dispatch_k12(W, x, s, stride, len, plan->aligned,
                                          plan->prefetch_nta, plan->prefetch_floats);
            return;
        }
        size_t i = 0u;
        for (; i + 16u <= nrows; i += 16u)
            wubu_gemv_avx512_dispatch_k16(W + i * stride, x, s + i, stride, len,
                                          plan->aligned, plan->prefetch_nta,
                                          plan->prefetch_floats);
        for (; i + 8u <= nrows; i += 8u)
            wubu_gemv_avx512_dispatch_k8(W + i * stride, x, s + i, stride, len,
                                         plan->aligned, plan->prefetch_nta,
                                         plan->prefetch_floats);
        for (; i < nrows; i++)
            s[i] += wubu_dot_dual_acc_f32(W + i * stride, x, len);
        return;
    }
    if (plan->isa >= 2 && len >= 8u && nrows >= 8u) {
        if (nrows == 12u) {
            wubu_gemv_avx2_dispatch_k12(W, x, s, stride, len, plan->aligned,
                                        plan->prefetch_nta, plan->prefetch_floats);
            return;
        }
        size_t i = 0u;
        for (; i + 8u <= nrows; i += 8u)
            wubu_gemv_avx2_dispatch_k8(W + i * stride, x, s + i, stride, len,
                                       plan->aligned, plan->prefetch_nta,
                                       plan->prefetch_floats);
        for (; i < nrows; i++)
            s[i] += wubu_dot_dual_acc_f32(W + i * stride, x, len);
        return;
    }
#endif
    for (size_t i = 0u; i < nrows; i++)
        s[i] += wubu_dot_dual_acc_f32(W + i * stride, x, len);
}

static void wubu_gemv_block_accumulate(const float *W, const float *x, float *s,
                                       size_t nrows, size_t cols, size_t k_block,
                                       const WuBuGemvPlan *plan)
{
    if (k_block == 0u || k_block >= cols) {
        wubu_gemv_block_f32(W, x, s, nrows, cols, cols, plan);
        return;
    }
    for (size_t k0 = 0u; k0 < cols; k0 += k_block) {
        size_t klen = (k0 + k_block <= cols) ? k_block : (cols - k0);
        wubu_gemv_block_f32(W + k0, x + k0, s, nrows, cols, klen, plan);
    }
}

/* Wave 4B: 8-row unrolled AVX-512F / AVX2+FMA GEMV (W2500-1501, W2500-0463).
 * Row blocks and the k blocking factor are derived from the cache size,
 * loads are aligned where possible and streamed with prefetch hints. */
void wubu_gemv_f32_simd(const float *W, const float *x, float *y,
                        size_t rows, size_t cols, bool accumulate)
{
    if (wubu_gemv_validate(W, x, y, rows, cols) != WUBU_TILING_OK) return;
    if (rows == 0u || cols == 0u) return;
    if (!wubu_scan_finite_maxabs(x, cols, NULL)) {
        if (!accumulate) memset(y, 0, rows * sizeof(float));
        wubu_gemv_set_error(WUBU_TILING_ERR_NONFINITE);
        return;
    }
    const float bound = wubu_gemv_norm_bound(cols);
    const WuBuGemvPlan plan = wubu_gemv_plan(W, x, rows, cols);
    if (plan.isa == 0) {
        for (size_t r = 0u; r < rows; r++) {
            const float *wr = W + r * cols;
            float s = 0.0f;
            for (size_t k = 0u; k < cols; k++) s += wr[k] * x[k];
            y[r] = wubu_gemv_finish(s, y[r], accumulate, bound);
        }
        return;
    }
    size_t r = 0u;
    for (; r + 7u < rows; r += 8u) {
        float s[8] = {0.0f, 0.0f};
        wubu_gemv_block_accumulate(W + r * cols, x, s, 8u, cols,
                                   plan.k_block, &plan);
        for (size_t u = 0u; u < 8u; u++)
            y[r + u] = wubu_gemv_finish(s[u], y[r + u], accumulate, bound);
    }
    for (; r < rows; r++) {
        const float *wr = W + r * cols;
        float s = 0.0f;
        for (size_t k = 0u; k < cols; k++) s += wr[k] * x[k];
        y[r] = wubu_gemv_finish(s, y[r], accumulate, bound);
    }
}

/* ============================================================================
 * Packed-panel GEMM microkernels with explicit M/N/K edge handling and
 * runtime AVX-512F / AVX2+FMA dispatch. The scalar kernel is always the
 * portable oracle fallback.
 * ========================================================================== */

static inline void tile_kernel_scalar(size_t bm, size_t bn, size_t bk,
                                      const float *restrict A, size_t lda,
                                      const float *restrict B, size_t ldb,
                                      float *restrict C, size_t ldc,
                                      float bound)
{
    for (size_t i = 0u; i < bm; i++) {
        const float *restrict arow = A + i * lda;
        float *restrict crow = C + i * ldc;
        for (size_t k = 0u; k < bk; k++) {
            float aik = arow[k];
            const float *restrict brow = B + k * ldb;
            size_t j = 0u;
            for (; j + 3u < bn; j += 4u) {
                crow[j + 0u] += aik * brow[j + 0u];
                crow[j + 1u] += aik * brow[j + 1u];
                crow[j + 2u] += aik * brow[j + 2u];
                crow[j + 3u] += aik * brow[j + 3u];
            }
            for (; j < bn; j++) crow[j] += aik * brow[j];
        }
        for (size_t j = 0u; j < bn; j++) {
            crow[j] = wubu_clamp_output(crow[j], bound);
        }
    }
}

#if defined(__AVX2__) && defined(__FMA__)
static inline __m256 wubu_vclamp256(__m256 v, __m256 vlo, __m256 vhi)
{
    v = _mm256_max_ps(v, vlo);
    v = _mm256_min_ps(v, vhi);
    return v;
}

static inline __m256i wubu_tail_mask256(size_t count)
{
    int32_t m[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (size_t t = 0u; t < count && t < 8u; t++) m[t] = -1;
    return _mm256_loadu_si256((const __m256i *)m);
}

static void tile_kernel_avx2(size_t bm, size_t bn, size_t bk,
                             const float *restrict A, size_t lda,
                             const float *restrict B, size_t ldb,
                             float *restrict C, size_t ldc,
                             float bound)
{
    const __m256 vhi = _mm256_set1_ps(bound);
    const __m256 vlo = _mm256_set1_ps(-bound);
    const size_t pf = 64u / sizeof(float);
    size_t i = 0u;

    for (; i + 3u < bm; i += 4u) {
        const float *restrict a0 = A + (i + 0u) * lda;
        const float *restrict a1 = A + (i + 1u) * lda;
        const float *restrict a2 = A + (i + 2u) * lda;
        const float *restrict a3 = A + (i + 3u) * lda;
        float *restrict c0p = C + (i + 0u) * ldc;
        float *restrict c1p = C + (i + 1u) * ldc;
        float *restrict c2p = C + (i + 2u) * ldc;
        float *restrict c3p = C + (i + 3u) * ldc;
        size_t j = 0u;
        for (; j + 15u < bn; j += 16u) {
            __m256 c00 = _mm256_loadu_ps(c0p + j);
            __m256 c01 = _mm256_loadu_ps(c0p + j + 8u);
            __m256 c10 = _mm256_loadu_ps(c1p + j);
            __m256 c11 = _mm256_loadu_ps(c1p + j + 8u);
            __m256 c20 = _mm256_loadu_ps(c2p + j);
            __m256 c21 = _mm256_loadu_ps(c2p + j + 8u);
            __m256 c30 = _mm256_loadu_ps(c3p + j);
            __m256 c31 = _mm256_loadu_ps(c3p + j + 8u);
            #define WUBU_AVX2_4X16_STEP(KK) do { \
                const float *brow_ = B + (KK) * ldb + j; \
                __m256 bv0_ = _mm256_loadu_ps(brow_); \
                __m256 bv1_ = _mm256_loadu_ps(brow_ + 8u); \
                __m256 av_; \
                av_ = _mm256_broadcast_ss(&a0[(KK)]); c00 = _mm256_fmadd_ps(av_, bv0_, c00); c01 = _mm256_fmadd_ps(av_, bv1_, c01); \
                av_ = _mm256_broadcast_ss(&a1[(KK)]); c10 = _mm256_fmadd_ps(av_, bv0_, c10); c11 = _mm256_fmadd_ps(av_, bv1_, c11); \
                av_ = _mm256_broadcast_ss(&a2[(KK)]); c20 = _mm256_fmadd_ps(av_, bv0_, c20); c21 = _mm256_fmadd_ps(av_, bv1_, c21); \
                av_ = _mm256_broadcast_ss(&a3[(KK)]); c30 = _mm256_fmadd_ps(av_, bv0_, c30); c31 = _mm256_fmadd_ps(av_, bv1_, c31); \
            } while (0)
            size_t k = 0u;
            for (; k + 3u < bk; k += 4u) {
                if (k + pf < bk) {
                    _mm_prefetch((const char *)(B + (k + pf) * ldb + j), _MM_HINT_T0);
                }
                WUBU_AVX2_4X16_STEP(k);
                WUBU_AVX2_4X16_STEP(k + 1u);
                WUBU_AVX2_4X16_STEP(k + 2u);
                WUBU_AVX2_4X16_STEP(k + 3u);
            }
            for (; k < bk; k++) WUBU_AVX2_4X16_STEP(k);
            #undef WUBU_AVX2_4X16_STEP
            _mm256_storeu_ps(c0p + j, wubu_vclamp256(c00, vlo, vhi));
            _mm256_storeu_ps(c0p + j + 8u, wubu_vclamp256(c01, vlo, vhi));
            _mm256_storeu_ps(c1p + j, wubu_vclamp256(c10, vlo, vhi));
            _mm256_storeu_ps(c1p + j + 8u, wubu_vclamp256(c11, vlo, vhi));
            _mm256_storeu_ps(c2p + j, wubu_vclamp256(c20, vlo, vhi));
            _mm256_storeu_ps(c2p + j + 8u, wubu_vclamp256(c21, vlo, vhi));
            _mm256_storeu_ps(c3p + j, wubu_vclamp256(c30, vlo, vhi));
            _mm256_storeu_ps(c3p + j + 8u, wubu_vclamp256(c31, vlo, vhi));
        }
        for (; j + 7u < bn; j += 8u) {
            __m256 c0 = _mm256_loadu_ps(c0p + j);
            __m256 c1 = _mm256_loadu_ps(c1p + j);
            __m256 c2 = _mm256_loadu_ps(c2p + j);
            __m256 c3 = _mm256_loadu_ps(c3p + j);
            for (size_t k = 0u; k < bk; k++) {
                __m256 bv = _mm256_loadu_ps(B + k * ldb + j);
                c0 = _mm256_fmadd_ps(_mm256_broadcast_ss(&a0[k]), bv, c0);
                c1 = _mm256_fmadd_ps(_mm256_broadcast_ss(&a1[k]), bv, c1);
                c2 = _mm256_fmadd_ps(_mm256_broadcast_ss(&a2[k]), bv, c2);
                c3 = _mm256_fmadd_ps(_mm256_broadcast_ss(&a3[k]), bv, c3);
            }
            _mm256_storeu_ps(c0p + j, wubu_vclamp256(c0, vlo, vhi));
            _mm256_storeu_ps(c1p + j, wubu_vclamp256(c1, vlo, vhi));
            _mm256_storeu_ps(c2p + j, wubu_vclamp256(c2, vlo, vhi));
            _mm256_storeu_ps(c3p + j, wubu_vclamp256(c3, vlo, vhi));
        }
        if (j < bn) {
            __m256i mask = wubu_tail_mask256(bn - j);
            __m256 c0 = _mm256_maskload_ps(c0p + j, mask);
            __m256 c1 = _mm256_maskload_ps(c1p + j, mask);
            __m256 c2 = _mm256_maskload_ps(c2p + j, mask);
            __m256 c3 = _mm256_maskload_ps(c3p + j, mask);
            for (size_t k = 0u; k < bk; k++) {
                __m256 bv = _mm256_maskload_ps(B + k * ldb + j, mask);
                c0 = _mm256_fmadd_ps(_mm256_broadcast_ss(&a0[k]), bv, c0);
                c1 = _mm256_fmadd_ps(_mm256_broadcast_ss(&a1[k]), bv, c1);
                c2 = _mm256_fmadd_ps(_mm256_broadcast_ss(&a2[k]), bv, c2);
                c3 = _mm256_fmadd_ps(_mm256_broadcast_ss(&a3[k]), bv, c3);
            }
            _mm256_maskstore_ps(c0p + j, mask, wubu_vclamp256(c0, vlo, vhi));
            _mm256_maskstore_ps(c1p + j, mask, wubu_vclamp256(c1, vlo, vhi));
            _mm256_maskstore_ps(c2p + j, mask, wubu_vclamp256(c2, vlo, vhi));
            _mm256_maskstore_ps(c3p + j, mask, wubu_vclamp256(c3, vlo, vhi));
        }
    }

    for (; i < bm; i++) {
        const float *restrict ai = A + i * lda;
        float *restrict ci = C + i * ldc;
        size_t j = 0u;
        for (; j + 7u < bn; j += 8u) {
            __m256 c = _mm256_loadu_ps(ci + j);
            for (size_t k = 0u; k < bk; k++) {
                c = _mm256_fmadd_ps(_mm256_broadcast_ss(&ai[k]),
                                    _mm256_loadu_ps(B + k * ldb + j), c);
            }
            _mm256_storeu_ps(ci + j, wubu_vclamp256(c, vlo, vhi));
        }
        if (j < bn) {
            __m256i mask = wubu_tail_mask256(bn - j);
            __m256 c = _mm256_maskload_ps(ci + j, mask);
            for (size_t k = 0u; k < bk; k++) {
                c = _mm256_fmadd_ps(_mm256_broadcast_ss(&ai[k]),
                                    _mm256_maskload_ps(B + k * ldb + j, mask), c);
            }
            _mm256_maskstore_ps(ci + j, mask, wubu_vclamp256(c, vlo, vhi));
        }
    }
    _mm256_zeroupper();
}
#endif

#if defined(__AVX512F__)
static inline __m512 wubu_vclamp512(__m512 v, __m512 vlo, __m512 vhi)
{
    v = _mm512_max_ps(v, vlo);
    v = _mm512_min_ps(v, vhi);
    return v;
}

static inline __mmask16 wubu_tail_mask512(size_t count)
{
    if (count >= 16u) return (__mmask16)0xFFFFu;
    return (count == 0u) ? (__mmask16)0u : (__mmask16)((1u << count) - 1u);
}

static void tile_kernel_avx512(size_t bm, size_t bn, size_t bk,
                               const float *restrict A, size_t lda,
                               const float *restrict B, size_t ldb,
                               float *restrict C, size_t ldc,
                               float bound)
{
    const __m512 vhi = _mm512_set1_ps(bound);
    const __m512 vlo = _mm512_set1_ps(-bound);
    const size_t pf = 64u / sizeof(float);
    size_t i = 0u;

    for (; i + 11u < bm; i += 12u) {
        const float *restrict a0 = A + (i + 0u) * lda;
        const float *restrict a1 = A + (i + 1u) * lda;
        const float *restrict a2 = A + (i + 2u) * lda;
        const float *restrict a3 = A + (i + 3u) * lda;
        const float *restrict a4 = A + (i + 4u) * lda;
        const float *restrict a5 = A + (i + 5u) * lda;
        const float *restrict a6 = A + (i + 6u) * lda;
        const float *restrict a7 = A + (i + 7u) * lda;
        const float *restrict a8 = A + (i + 8u) * lda;
        const float *restrict a9 = A + (i + 9u) * lda;
        const float *restrict a10 = A + (i + 10u) * lda;
        const float *restrict a11 = A + (i + 11u) * lda;
        float *restrict c0p = C + (i + 0u) * ldc;
        float *restrict c1p = C + (i + 1u) * ldc;
        float *restrict c2p = C + (i + 2u) * ldc;
        float *restrict c3p = C + (i + 3u) * ldc;
        float *restrict c4p = C + (i + 4u) * ldc;
        float *restrict c5p = C + (i + 5u) * ldc;
        float *restrict c6p = C + (i + 6u) * ldc;
        float *restrict c7p = C + (i + 7u) * ldc;
        float *restrict c8p = C + (i + 8u) * ldc;
        float *restrict c9p = C + (i + 9u) * ldc;
        float *restrict c10p = C + (i + 10u) * ldc;
        float *restrict c11p = C + (i + 11u) * ldc;
        size_t j = 0u;
        for (; j + 31u < bn; j += 32u) {
            __m512 c00 = _mm512_loadu_ps(c0p + j);
            __m512 c01 = _mm512_loadu_ps(c0p + j + 16u);
            __m512 c10 = _mm512_loadu_ps(c1p + j);
            __m512 c11 = _mm512_loadu_ps(c1p + j + 16u);
            __m512 c20 = _mm512_loadu_ps(c2p + j);
            __m512 c21 = _mm512_loadu_ps(c2p + j + 16u);
            __m512 c30 = _mm512_loadu_ps(c3p + j);
            __m512 c31 = _mm512_loadu_ps(c3p + j + 16u);
            __m512 c40 = _mm512_loadu_ps(c4p + j);
            __m512 c41 = _mm512_loadu_ps(c4p + j + 16u);
            __m512 c50 = _mm512_loadu_ps(c5p + j);
            __m512 c51 = _mm512_loadu_ps(c5p + j + 16u);
            __m512 c60 = _mm512_loadu_ps(c6p + j);
            __m512 c61 = _mm512_loadu_ps(c6p + j + 16u);
            __m512 c70 = _mm512_loadu_ps(c7p + j);
            __m512 c71 = _mm512_loadu_ps(c7p + j + 16u);
            __m512 c80 = _mm512_loadu_ps(c8p + j);
            __m512 c81 = _mm512_loadu_ps(c8p + j + 16u);
            __m512 c90 = _mm512_loadu_ps(c9p + j);
            __m512 c91 = _mm512_loadu_ps(c9p + j + 16u);
            __m512 c100 = _mm512_loadu_ps(c10p + j);
            __m512 c101 = _mm512_loadu_ps(c10p + j + 16u);
            __m512 c110 = _mm512_loadu_ps(c11p + j);
            __m512 c111 = _mm512_loadu_ps(c11p + j + 16u);

            #define WUBU_AVX512_12X32_STEP(KK) do { \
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
            size_t k = 0u;
            for (; k + 3u < bk; k += 4u) {
                if (k + pf < bk) {
                    _mm_prefetch((const char *)(B + (k + pf) * ldb + j), _MM_HINT_T0);
                    _mm_prefetch((const char *)(B + (k + pf) * ldb + j + 16u), _MM_HINT_T0);
                }
                WUBU_AVX512_12X32_STEP(k);
                WUBU_AVX512_12X32_STEP(k + 1u);
                WUBU_AVX512_12X32_STEP(k + 2u);
                WUBU_AVX512_12X32_STEP(k + 3u);
            }
            for (; k < bk; k++) WUBU_AVX512_12X32_STEP(k);
            #undef WUBU_AVX512_12X32_STEP
            _mm512_storeu_ps(c0p + j, wubu_vclamp512(c00, vlo, vhi));
            _mm512_storeu_ps(c0p + j + 16u, wubu_vclamp512(c01, vlo, vhi));
            _mm512_storeu_ps(c1p + j, wubu_vclamp512(c10, vlo, vhi));
            _mm512_storeu_ps(c1p + j + 16u, wubu_vclamp512(c11, vlo, vhi));
            _mm512_storeu_ps(c2p + j, wubu_vclamp512(c20, vlo, vhi));
            _mm512_storeu_ps(c2p + j + 16u, wubu_vclamp512(c21, vlo, vhi));
            _mm512_storeu_ps(c3p + j, wubu_vclamp512(c30, vlo, vhi));
            _mm512_storeu_ps(c3p + j + 16u, wubu_vclamp512(c31, vlo, vhi));
            _mm512_storeu_ps(c4p + j, wubu_vclamp512(c40, vlo, vhi));
            _mm512_storeu_ps(c4p + j + 16u, wubu_vclamp512(c41, vlo, vhi));
            _mm512_storeu_ps(c5p + j, wubu_vclamp512(c50, vlo, vhi));
            _mm512_storeu_ps(c5p + j + 16u, wubu_vclamp512(c51, vlo, vhi));
            _mm512_storeu_ps(c6p + j, wubu_vclamp512(c60, vlo, vhi));
            _mm512_storeu_ps(c6p + j + 16u, wubu_vclamp512(c61, vlo, vhi));
            _mm512_storeu_ps(c7p + j, wubu_vclamp512(c70, vlo, vhi));
            _mm512_storeu_ps(c7p + j + 16u, wubu_vclamp512(c71, vlo, vhi));
            _mm512_storeu_ps(c8p + j, wubu_vclamp512(c80, vlo, vhi));
            _mm512_storeu_ps(c8p + j + 16u, wubu_vclamp512(c81, vlo, vhi));
            _mm512_storeu_ps(c9p + j, wubu_vclamp512(c90, vlo, vhi));
            _mm512_storeu_ps(c9p + j + 16u, wubu_vclamp512(c91, vlo, vhi));
            _mm512_storeu_ps(c10p + j, wubu_vclamp512(c100, vlo, vhi));
            _mm512_storeu_ps(c10p + j + 16u, wubu_vclamp512(c101, vlo, vhi));
            _mm512_storeu_ps(c11p + j, wubu_vclamp512(c110, vlo, vhi));
            _mm512_storeu_ps(c11p + j + 16u, wubu_vclamp512(c111, vlo, vhi));
        }
        for (; j < bn; j += 16u) {
            __mmask16 mask = wubu_tail_mask512(bn - j);
            __m512 c0 = _mm512_maskz_loadu_ps(mask, c0p + j);
            __m512 c1 = _mm512_maskz_loadu_ps(mask, c1p + j);
            __m512 c2 = _mm512_maskz_loadu_ps(mask, c2p + j);
            __m512 c3 = _mm512_maskz_loadu_ps(mask, c3p + j);
            __m512 c4 = _mm512_maskz_loadu_ps(mask, c4p + j);
            __m512 c5 = _mm512_maskz_loadu_ps(mask, c5p + j);
            __m512 c6 = _mm512_maskz_loadu_ps(mask, c6p + j);
            __m512 c7 = _mm512_maskz_loadu_ps(mask, c7p + j);
            __m512 c8 = _mm512_maskz_loadu_ps(mask, c8p + j);
            __m512 c9 = _mm512_maskz_loadu_ps(mask, c9p + j);
            __m512 c10 = _mm512_maskz_loadu_ps(mask, c10p + j);
            __m512 c11 = _mm512_maskz_loadu_ps(mask, c11p + j);
            for (size_t k = 0u; k < bk; k++) {
                __m512 bv = _mm512_maskz_loadu_ps(mask, B + k * ldb + j);
                __m512 av;
                av = _mm512_set1_ps(a0[k]);  c0  = _mm512_fmadd_ps(av, bv, c0);
                av = _mm512_set1_ps(a1[k]);  c1  = _mm512_fmadd_ps(av, bv, c1);
                av = _mm512_set1_ps(a2[k]);  c2  = _mm512_fmadd_ps(av, bv, c2);
                av = _mm512_set1_ps(a3[k]);  c3  = _mm512_fmadd_ps(av, bv, c3);
                av = _mm512_set1_ps(a4[k]);  c4  = _mm512_fmadd_ps(av, bv, c4);
                av = _mm512_set1_ps(a5[k]);  c5  = _mm512_fmadd_ps(av, bv, c5);
                av = _mm512_set1_ps(a6[k]);  c6  = _mm512_fmadd_ps(av, bv, c6);
                av = _mm512_set1_ps(a7[k]);  c7  = _mm512_fmadd_ps(av, bv, c7);
                av = _mm512_set1_ps(a8[k]);  c8  = _mm512_fmadd_ps(av, bv, c8);
                av = _mm512_set1_ps(a9[k]);  c9  = _mm512_fmadd_ps(av, bv, c9);
                av = _mm512_set1_ps(a10[k]); c10 = _mm512_fmadd_ps(av, bv, c10);
                av = _mm512_set1_ps(a11[k]); c11 = _mm512_fmadd_ps(av, bv, c11);
            }
            _mm512_mask_storeu_ps(c0p + j, mask, wubu_vclamp512(c0, vlo, vhi));
            _mm512_mask_storeu_ps(c1p + j, mask, wubu_vclamp512(c1, vlo, vhi));
            _mm512_mask_storeu_ps(c2p + j, mask, wubu_vclamp512(c2, vlo, vhi));
            _mm512_mask_storeu_ps(c3p + j, mask, wubu_vclamp512(c3, vlo, vhi));
            _mm512_mask_storeu_ps(c4p + j, mask, wubu_vclamp512(c4, vlo, vhi));
            _mm512_mask_storeu_ps(c5p + j, mask, wubu_vclamp512(c5, vlo, vhi));
            _mm512_mask_storeu_ps(c6p + j, mask, wubu_vclamp512(c6, vlo, vhi));
            _mm512_mask_storeu_ps(c7p + j, mask, wubu_vclamp512(c7, vlo, vhi));
            _mm512_mask_storeu_ps(c8p + j, mask, wubu_vclamp512(c8, vlo, vhi));
            _mm512_mask_storeu_ps(c9p + j, mask, wubu_vclamp512(c9, vlo, vhi));
            _mm512_mask_storeu_ps(c10p + j, mask, wubu_vclamp512(c10, vlo, vhi));
            _mm512_mask_storeu_ps(c11p + j, mask, wubu_vclamp512(c11, vlo, vhi));
        }
    }

    for (; i + 7u < bm; i += 8u) {
        const float *restrict a0 = A + (i + 0u) * lda;
        const float *restrict a1 = A + (i + 1u) * lda;
        const float *restrict a2 = A + (i + 2u) * lda;
        const float *restrict a3 = A + (i + 3u) * lda;
        const float *restrict a4 = A + (i + 4u) * lda;
        const float *restrict a5 = A + (i + 5u) * lda;
        const float *restrict a6 = A + (i + 6u) * lda;
        const float *restrict a7 = A + (i + 7u) * lda;
        float *restrict c0p = C + (i + 0u) * ldc;
        float *restrict c1p = C + (i + 1u) * ldc;
        float *restrict c2p = C + (i + 2u) * ldc;
        float *restrict c3p = C + (i + 3u) * ldc;
        float *restrict c4p = C + (i + 4u) * ldc;
        float *restrict c5p = C + (i + 5u) * ldc;
        float *restrict c6p = C + (i + 6u) * ldc;
        float *restrict c7p = C + (i + 7u) * ldc;
        for (size_t j = 0u; j < bn; j += 16u) {
            __mmask16 mask = wubu_tail_mask512(bn - j);
            __m512 c0 = _mm512_maskz_loadu_ps(mask, c0p + j);
            __m512 c1 = _mm512_maskz_loadu_ps(mask, c1p + j);
            __m512 c2 = _mm512_maskz_loadu_ps(mask, c2p + j);
            __m512 c3 = _mm512_maskz_loadu_ps(mask, c3p + j);
            __m512 c4 = _mm512_maskz_loadu_ps(mask, c4p + j);
            __m512 c5 = _mm512_maskz_loadu_ps(mask, c5p + j);
            __m512 c6 = _mm512_maskz_loadu_ps(mask, c6p + j);
            __m512 c7 = _mm512_maskz_loadu_ps(mask, c7p + j);
            for (size_t k = 0u; k < bk; k++) {
                __m512 bv = _mm512_maskz_loadu_ps(mask, B + k * ldb + j);
                __m512 av;
                av = _mm512_set1_ps(a0[k]); c0 = _mm512_fmadd_ps(av, bv, c0);
                av = _mm512_set1_ps(a1[k]); c1 = _mm512_fmadd_ps(av, bv, c1);
                av = _mm512_set1_ps(a2[k]); c2 = _mm512_fmadd_ps(av, bv, c2);
                av = _mm512_set1_ps(a3[k]); c3 = _mm512_fmadd_ps(av, bv, c3);
                av = _mm512_set1_ps(a4[k]); c4 = _mm512_fmadd_ps(av, bv, c4);
                av = _mm512_set1_ps(a5[k]); c5 = _mm512_fmadd_ps(av, bv, c5);
                av = _mm512_set1_ps(a6[k]); c6 = _mm512_fmadd_ps(av, bv, c6);
                av = _mm512_set1_ps(a7[k]); c7 = _mm512_fmadd_ps(av, bv, c7);
            }
            _mm512_mask_storeu_ps(c0p + j, mask, wubu_vclamp512(c0, vlo, vhi));
            _mm512_mask_storeu_ps(c1p + j, mask, wubu_vclamp512(c1, vlo, vhi));
            _mm512_mask_storeu_ps(c2p + j, mask, wubu_vclamp512(c2, vlo, vhi));
            _mm512_mask_storeu_ps(c3p + j, mask, wubu_vclamp512(c3, vlo, vhi));
            _mm512_mask_storeu_ps(c4p + j, mask, wubu_vclamp512(c4, vlo, vhi));
            _mm512_mask_storeu_ps(c5p + j, mask, wubu_vclamp512(c5, vlo, vhi));
            _mm512_mask_storeu_ps(c6p + j, mask, wubu_vclamp512(c6, vlo, vhi));
            _mm512_mask_storeu_ps(c7p + j, mask, wubu_vclamp512(c7, vlo, vhi));
        }
    }

    for (; i + 3u < bm; i += 4u) {
        const float *restrict a0 = A + (i + 0u) * lda;
        const float *restrict a1 = A + (i + 1u) * lda;
        const float *restrict a2 = A + (i + 2u) * lda;
        const float *restrict a3 = A + (i + 3u) * lda;
        float *restrict c0p = C + (i + 0u) * ldc;
        float *restrict c1p = C + (i + 1u) * ldc;
        float *restrict c2p = C + (i + 2u) * ldc;
        float *restrict c3p = C + (i + 3u) * ldc;
        for (size_t j = 0u; j < bn; j += 16u) {
            __mmask16 mask = wubu_tail_mask512(bn - j);
            __m512 c0 = _mm512_maskz_loadu_ps(mask, c0p + j);
            __m512 c1 = _mm512_maskz_loadu_ps(mask, c1p + j);
            __m512 c2 = _mm512_maskz_loadu_ps(mask, c2p + j);
            __m512 c3 = _mm512_maskz_loadu_ps(mask, c3p + j);
            for (size_t k = 0u; k < bk; k++) {
                __m512 bv = _mm512_maskz_loadu_ps(mask, B + k * ldb + j);
                __m512 av;
                av = _mm512_set1_ps(a0[k]); c0 = _mm512_fmadd_ps(av, bv, c0);
                av = _mm512_set1_ps(a1[k]); c1 = _mm512_fmadd_ps(av, bv, c1);
                av = _mm512_set1_ps(a2[k]); c2 = _mm512_fmadd_ps(av, bv, c2);
                av = _mm512_set1_ps(a3[k]); c3 = _mm512_fmadd_ps(av, bv, c3);
            }
            _mm512_mask_storeu_ps(c0p + j, mask, wubu_vclamp512(c0, vlo, vhi));
            _mm512_mask_storeu_ps(c1p + j, mask, wubu_vclamp512(c1, vlo, vhi));
            _mm512_mask_storeu_ps(c2p + j, mask, wubu_vclamp512(c2, vlo, vhi));
            _mm512_mask_storeu_ps(c3p + j, mask, wubu_vclamp512(c3, vlo, vhi));
        }
    }

    for (; i < bm; i++) {
        const float *restrict ai = A + i * lda;
        float *restrict ci = C + i * ldc;
        for (size_t j = 0u; j < bn; j += 16u) {
            __mmask16 mask = wubu_tail_mask512(bn - j);
            __m512 c = _mm512_maskz_loadu_ps(mask, ci + j);
            for (size_t k = 0u; k < bk; k++) {
                __m512 bv = _mm512_maskz_loadu_ps(mask, B + k * ldb + j);
                c = _mm512_fmadd_ps(_mm512_set1_ps(ai[k]), bv, c);
            }
            _mm512_mask_storeu_ps(ci + j, mask, wubu_vclamp512(c, vlo, vhi));
        }
    }
}
#endif

typedef void (*WuBuTileKernelFn)(size_t bm, size_t bn, size_t bk,
                                 const float *A, size_t lda,
                                 const float *B, size_t ldb,
                                 float *C, size_t ldc,
                                 float bound);

static WuBuTileKernelFn wubu_select_tile_kernel(void)
{
#if defined(__GNUC__) && (defined(__AVX512F__) || (defined(__AVX2__) && defined(__FMA__)))
    WuBuSimdCaps caps = wubu_simd_detect();
#if defined(__AVX512F__)
    if (caps.has_avx512f && caps.xcr0_avx512 && __builtin_cpu_supports("avx512f")) {
        return tile_kernel_avx512;
    }
#endif
#if defined(__AVX2__) && defined(__FMA__)
    if (caps.has_avx2 && caps.has_fma && caps.xcr0_avx &&
        __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) {
        return tile_kernel_avx2;
    }
#endif
#endif
    return tile_kernel_scalar;
}
typedef struct {
    size_t M, N, K;
    size_t mt, nt, kt;
    const float *A;
    const float *B;
    const float *bias;
    float *C;
    bool trans_a;
    bool trans_b;
    bool use_reg_f16;
    float *A_tile;
    float *B_tile;
    float *C_tile;
    uint64_t *A_regs;
    uint64_t *B_regs;
    size_t lda_packed;
    size_t ldb_packed;
    size_t k_regs;
    float clamp_bound;
    WuBuTileKernelFn kernel;
    uint64_t tiles_visited;
} TileExecState;

/* Pack the A panel into a 64-byte-aligned row-major tile (lda_packed). */
static void tile_pack_a(const TileExecState *st, size_t i0, size_t k0,
                        size_t bm, size_t bk)
{
    const size_t lda = st->lda_packed;
    for (size_t i = 0u; i < bm; i++) {
        float *restrict dst = st->A_tile + i * lda;
        if (!st->trans_a) {
            memcpy(dst, &st->A[(i0 + i) * st->K + k0], bk * sizeof(float));
        } else {
            const float *src = &st->A[k0 * st->M + (i0 + i)];
            for (size_t k = 0u; k < bk; k++) dst[k] = src[k * st->M];
        }
    }
}

/* Pack the B panel. The SIMD path stores B as [bk x ldb_packed] (k-major);
 * the f16 register path stores the transposed [bn x ldb_packed] view. */
static void tile_pack_b(const TileExecState *st, size_t j0, size_t k0,
                        size_t bn, size_t bk)
{
    const size_t ldb = st->ldb_packed;
    if (st->use_reg_f16) {
        for (size_t j = 0u; j < bn; j++) {
            float *restrict dst = st->B_tile + j * ldb;
            for (size_t k = 0u; k < bk; k++) {
                dst[k] = st->trans_b ? st->B[(j0 + j) * st->K + (k0 + k)]
                                     : st->B[(k0 + k) * st->N + (j0 + j)];
            }
        }
    } else if (!st->trans_b) {
        for (size_t k = 0u; k < bk; k++) {
            float *restrict dst = st->B_tile + k * ldb;
            memcpy(dst, &st->B[(k0 + k) * st->N + j0], bn * sizeof(float));
        }
    } else {
        for (size_t k = 0u; k < bk; k++) {
            float *restrict dst = st->B_tile + k * ldb;
            for (size_t j = 0u; j < bn; j++) {
                dst[j] = st->B[(j0 + j) * st->K + (k0 + k)];
            }
        }
    }
}

static void execute_one_grid_cell(TileExecState *st, size_t ti, size_t tj)
{
    size_t i0 = ti * st->mt;
    size_t j0 = tj * st->nt;
    size_t bm = (i0 + st->mt <= st->M) ? st->mt : (st->M - i0);
    size_t bn = (j0 + st->nt <= st->N) ? st->nt : (st->N - j0);
    if (bm == 0u || bn == 0u) return;

    if (!st->use_reg_f16) {
        float *C_ptr = &st->C[i0 * st->N + j0];
        for (size_t k0 = 0u; k0 < st->K; k0 += st->kt) {
            size_t bk = (k0 + st->kt <= st->K) ? st->kt : (st->K - k0);
            tile_pack_a(st, i0, k0, bm, bk);
            tile_pack_b(st, j0, k0, bn, bk);
            st->kernel(bm, bn, bk, st->A_tile, st->lda_packed,
                       st->B_tile, st->ldb_packed, C_ptr, st->N, st->clamp_bound);
            st->tiles_visited++;
        }
        if (st->bias) {
            for (size_t i = 0u; i < bm; i++) {
                float *crow = &st->C[(i0 + i) * st->N + j0];
                for (size_t j = 0u; j < bn; j++) {
                    crow[j] = wubu_clamp_output(crow[j] + st->bias[j0 + j], st->clamp_bound);
                }
            }
        }
        return;
    }

    for (size_t i = 0u; i < bm; i++) {
        memcpy(&st->C_tile[i * bn], &st->C[(i0 + i) * st->N + j0], bn * sizeof(float));
    }
    for (size_t k0 = 0u; k0 < st->K; k0 += st->kt) {
        size_t bk = (k0 + st->kt <= st->K) ? st->kt : (st->K - k0);
        tile_pack_a(st, i0, k0, bm, bk);
        tile_pack_b(st, j0, k0, bn, bk);
        size_t k_regs = (bk + 3u) / 4u;
        for (size_t i = 0u; i < bm; i++) {
            wubu_reg_pack_array_f16(&st->A_tile[i * st->lda_packed], bk,
                                    &st->A_regs[i * k_regs]);
        }
        for (size_t j = 0u; j < bn; j++) {
            wubu_reg_pack_array_f16(&st->B_tile[j * st->ldb_packed], bk,
                                    &st->B_regs[j * k_regs]);
        }
        for (size_t i = 0u; i < bm; i++) {
            for (size_t j = 0u; j < bn; j++) {
                st->C_tile[i * bn + j] += wubu_reg_dot_f16(&st->A_regs[i * k_regs],
                                                           &st->B_regs[j * k_regs], bk);
            }
        }
        st->tiles_visited++;
    }
    for (size_t i = 0u; i < bm; i++) {
        float *crow = &st->C[(i0 + i) * st->N + j0];
        const float *src = &st->C_tile[i * bn];
        for (size_t j = 0u; j < bn; j++) {
            float v = src[j];
            if (st->bias) v += st->bias[j0 + j];
            crow[j] = wubu_clamp_output(v, st->clamp_bound);
        }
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

static int wubu_tiled_gemm_impl(size_t M, size_t N, size_t K,
                                const float *A, bool trans_a,
                                const float *B, bool trans_b,
                                const float *bias,
                                float *C, bool accumulate,
                                const WuBuTileConfig *cfg,
                                WuBuTileStats *stats_out)
{
    if (!A || !B || !C || M == 0u || N == 0u || K == 0u) return WUBU_TILING_ERR_ARGUMENT;

    size_t a_elems = 0u, b_elems = 0u, c_elems = 0u;
    if (!wubu_safe_mul(M, K, &a_elems) || !wubu_safe_mul(K, N, &b_elems) ||
        !wubu_safe_mul(M, N, &c_elems)) return WUBU_TILING_ERR_OVERFLOW;
    if (a_elems > SIZE_MAX / sizeof(float) || b_elems > SIZE_MAX / sizeof(float) ||
        c_elems > SIZE_MAX / sizeof(float)) return WUBU_TILING_ERR_OVERFLOW;

    if (bias && !wubu_scan_finite_maxabs(bias, N, NULL)) {
        return WUBU_TILING_ERR_NONFINITE;
    }
    /* Validate operator inputs exactly once (O(MK + KN)) instead of re-scanning
     * every packed panel for each k-block and grid cell. The packed panels are
     * bit-copies of these buffers, so an upfront scan rejects the same non-finite
     * inputs at a fraction of the memory traffic. When accumulating, C must also
     * be finite so NaN/Inf already resident in the accumulator is reported rather
     * than silently masked by the ISA-specific clamp epilogue. */
    if (!wubu_scan_finite_maxabs(A, a_elems, NULL) ||
        !wubu_scan_finite_maxabs(B, b_elems, NULL)) {
        return WUBU_TILING_ERR_NONFINITE;
    }
    if (accumulate && !wubu_scan_finite_maxabs(C, c_elems, NULL)) {
        return WUBU_TILING_ERR_NONFINITE;
    }

    /* Output saturation ceiling derived from FLT_MAX. Non-finite inputs were
     * rejected up front; this bound guarantees that finite inputs whose
     * intermediate products overflow still store finite outputs. */
    float clamp_bound = (float)((long double)FLT_MAX * 0.25L);

    size_t mt = 0u, nt = 0u, kt = 0u, scratch_bytes = 0u;
    wubu_tile_choose_shape(M, N, K, cfg, &mt, &nt, &kt, &scratch_bytes);
    if (mt == 0u || nt == 0u || kt == 0u) return WUBU_TILING_ERR_ARGUMENT;

    bool use_reg = cfg ? cfg->use_register_f16 : false;
    WuBuTileLayout layout;
    if (!wubu_tile_layout(mt, nt, kt, use_reg, &layout)) return WUBU_TILING_ERR_OVERFLOW;
    size_t budget = (cfg && cfg->max_scratch_bytes > 0u) ? cfg->max_scratch_bytes : (48u * 1024u);
    if (layout.working_total > budget) return WUBU_TILING_ERR_CAPACITY;

    WuBuTileOrder order = cfg ? cfg->order : WUBU_TILE_Z_ORDER;
    WuBuNamedBudget *bud = cfg ? cfg->budget : NULL;
    wubu_budget_charge(bud, scratch_bytes);

    static _Thread_local _Alignas(64) unsigned char tls_scratch[131072];
    unsigned char *heap_buf = NULL;
    unsigned char *base_buf = tls_scratch;
    if (layout.alloc_total > sizeof(tls_scratch)) {
        heap_buf = (unsigned char *)wubu_aligned_alloc(64u, layout.alloc_total);
        if (!heap_buf) {
            wubu_budget_release(bud, scratch_bytes);
            return WUBU_TILING_ERR_ALLOC;
        }
        base_buf = heap_buf;
    }

    float *A_tile = (float *)(base_buf);
    float *B_tile = (float *)(base_buf + layout.a_sz);
    float *C_tile = use_reg ? (float *)(base_buf + layout.a_sz + layout.b_sz) : NULL;
    uint64_t *A_regs = use_reg ? (uint64_t *)(base_buf + layout.a_sz + layout.b_sz + layout.c_sz) : NULL;
    uint64_t *B_regs = use_reg ? (uint64_t *)(base_buf + layout.a_sz + layout.b_sz + layout.c_sz + layout.ar_sz) : NULL;

    TileExecState st;
    memset(&st, 0, sizeof(st));
    st.M = M; st.N = N; st.K = K;
    st.mt = mt; st.nt = nt; st.kt = kt;
    st.A = A; st.B = B; st.bias = bias; st.C = C;
    st.trans_a = trans_a; st.trans_b = trans_b;
    st.use_reg_f16 = use_reg;
    st.A_tile = A_tile; st.B_tile = B_tile; st.C_tile = C_tile;
    st.A_regs = A_regs; st.B_regs = B_regs;
    st.lda_packed = layout.lda_packed;
    st.ldb_packed = layout.ldb_packed;
    st.k_regs = layout.k_regs;
    st.clamp_bound = clamp_bound;
    st.kernel = use_reg ? NULL : wubu_select_tile_kernel();

    if (!accumulate) memset(C, 0, c_elems * sizeof(float));

    size_t grid_r = (M - 1u) / mt + 1u;
    size_t grid_c = (N - 1u) / nt + 1u;
    if (order == WUBU_TILE_Z_ORDER) {
        walk_z_order(&st, 0u, grid_r, 0u, grid_c);
    } else {
        for (size_t ti = 0u; ti < grid_r; ti++) {
            for (size_t tj = 0u; tj < grid_c; tj++) {
                execute_one_grid_cell(&st, ti, tj);
            }
        }
    }

    if (stats_out) {
        stats_out->mt = mt; stats_out->nt = nt; stats_out->kt = kt;
        stats_out->scratch_bytes_used = scratch_bytes;
        size_t untiled_elems = 0u, untiled_bytes = 0u;
        if (wubu_safe_add(a_elems, b_elems, &untiled_elems) &&
            wubu_safe_add(untiled_elems, c_elems, &untiled_elems) &&
            wubu_safe_mul(untiled_elems, sizeof(float), &untiled_bytes)) {
            stats_out->untiled_working_bytes = untiled_bytes;
        } else {
            stats_out->untiled_working_bytes = 0u;
        }
        stats_out->tiles_visited = st.tiles_visited;
    }

    wubu_aligned_free(heap_buf);
    wubu_budget_release(bud, scratch_bytes);
    return WUBU_TILING_OK;
}

int wubu_tiled_gemm(size_t M, size_t N, size_t K,
                    const float *A, bool trans_a,
                    const float *B, bool trans_b,
                    float *C, bool accumulate,
                    const WuBuTileConfig *cfg,
                    WuBuTileStats *stats_out)
{
    return wubu_tiled_gemm_impl(M, N, K, A, trans_a, B, trans_b, NULL,
                                C, accumulate, cfg, stats_out);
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

/* W2500-1513: Dual accumulator trees to break FMA dependency chains */
float wubu_dot_dual_acc_f32(const float *a, const float *b, size_t n)
{
    if (!a || !b || n == 0u) return 0.0f;
#if defined(__AVX512F__)
    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    size_t k = 0u;
    for (; k + 32u <= n; k += 32u) {
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + k),       _mm512_loadu_ps(b + k),       acc0);
        acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + k + 16u), _mm512_loadu_ps(b + k + 16u), acc1);
    }
    for (; k + 16u <= n; k += 16u) {
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + k), _mm512_loadu_ps(b + k), acc0);
    }
    float sum = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
    for (; k < n; k++) sum += a[k] * b[k];
    return sum;
#elif defined(__AVX2__) && defined(__FMA__)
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

static bool wubu_gemv_prepare_x(const float *x, size_t cols,
                                float *y, size_t rows, bool accumulate)
{
    if (!wubu_scan_finite_maxabs(x, cols, NULL)) {
        if (!accumulate) memset(y, 0, rows * sizeof(float));
        wubu_gemv_set_error(WUBU_TILING_ERR_NONFINITE);
        return false;
    }
    wubu_gemv_set_error(WUBU_TILING_OK);
    return true;
}

/* W2500-1504: masked-tail GEMV, now sharing the cache-blocked row kernels. */
void wubu_gemv_masked_tail_f32(const float *W, const float *x, float *y,
                                size_t rows, size_t cols, bool accumulate)
{
    if (wubu_gemv_validate(W, x, y, rows, cols) != WUBU_TILING_OK) return;
    if (rows == 0u || cols == 0u) return;
    if (!wubu_gemv_prepare_x(x, cols, y, rows, accumulate)) return;
    const float bound = wubu_gemv_norm_bound(cols);
    const WuBuGemvPlan plan = wubu_gemv_plan(W, x, rows, cols);
    for (size_t r = 0u; r < rows; r++) {
        float s = 0.0f;
        wubu_gemv_block_accumulate(W + r * cols, x, &s, 1u, cols,
                                   plan.k_block, &plan);
        y[r] = wubu_gemv_finish(s, y[r], accumulate, bound);
    }
}

/* W2500-1502: 12-row FMA matvec kernel for d_model=128 */
void wubu_gemv_12row_f32(const float *W, const float *x, float *y,
                         size_t rows, size_t cols, bool accumulate)
{
    if (wubu_gemv_validate(W, x, y, rows, cols) != WUBU_TILING_OK) return;
    if (rows == 0u || cols == 0u) return;
    if (!wubu_gemv_prepare_x(x, cols, y, rows, accumulate)) return;
    const float bound = wubu_gemv_norm_bound(cols);
    const WuBuGemvPlan plan = wubu_gemv_plan(W, x, rows, cols);
    size_t r = 0u;
    for (; r + 11u < rows; r += 12u) {
        float s[12];
        for (size_t u = 0u; u < 12u; u++) s[u] = 0.0f;
        wubu_gemv_block_accumulate(W + r * cols, x, s, 12u, cols,
                                   plan.k_block, &plan);
        for (size_t u = 0u; u < 12u; u++)
            y[r + u] = wubu_gemv_finish(s[u], y[r + u], accumulate, bound);
    }
    if (r < rows)
        wubu_gemv_masked_tail_f32(W + r * cols, x, y + r, rows - r, cols,
                                  accumulate);
}

/* W2500-1503: 16-row matvec kernel for lm_head V=256 */
void wubu_gemv_16row_f32(const float *W, const float *x, float *y,
                         size_t rows, size_t cols, bool accumulate)
{
    if (wubu_gemv_validate(W, x, y, rows, cols) != WUBU_TILING_OK) return;
    if (rows == 0u || cols == 0u) return;
    if (!wubu_gemv_prepare_x(x, cols, y, rows, accumulate)) return;
    const float bound = wubu_gemv_norm_bound(cols);
    const WuBuGemvPlan plan = wubu_gemv_plan(W, x, rows, cols);
    size_t r = 0u;
    for (; r + 15u < rows; r += 16u) {
        float s[16];
        for (size_t u = 0u; u < 16u; u++) s[u] = 0.0f;
        wubu_gemv_block_accumulate(W + r * cols, x, s, 16u, cols,
                                   plan.k_block, &plan);
        for (size_t u = 0u; u < 16u; u++)
            y[r + u] = wubu_gemv_finish(s[u], y[r + u], accumulate, bound);
    }
    if (r < rows)
        wubu_gemv_masked_tail_f32(W + r * cols, x, y + r, rows - r, cols,
                                  accumulate);
}

/* W2500-1518: K-blocked matvec sharing the cache-blocked row kernels. */
void wubu_gemv_kblocked_f32(const float *W, const float *x, float *y,
                            size_t rows, size_t cols, size_t k_block, bool accumulate)
{
    if (wubu_gemv_validate(W, x, y, rows, cols) != WUBU_TILING_OK) return;
    if (rows == 0u || cols == 0u) return;
    if (!wubu_gemv_prepare_x(x, cols, y, rows, accumulate)) return;
    const float bound = wubu_gemv_norm_bound(cols);
    WuBuGemvPlan plan = wubu_gemv_plan(W, x, rows, cols);
    if (k_block >= 16u) plan.k_block = k_block;
    if (plan.k_block == 0u || plan.k_block > cols) plan.k_block = cols;
    size_t row_block = plan.row_block;
    if (plan.isa == 0 || row_block < 8u) row_block = (plan.isa == 0) ? 1u : 8u;
    if (plan.isa == 2 && row_block > 12u) row_block = 12u;
    if (plan.isa == 512 && row_block > 16u) row_block = 16u;
    if (!accumulate) memset(y, 0, rows * sizeof(float));
    size_t r = 0u;
    if (row_block >= 8u) {
        for (; r + row_block <= rows; r += row_block) {
            float s[16];
            for (size_t u = 0u; u < row_block; u++) s[u] = 0.0f;
            wubu_gemv_block_accumulate(W + r * cols, x, s, row_block, cols,
                                       plan.k_block, &plan);
            for (size_t u = 0u; u < row_block; u++)
                y[r + u] = wubu_gemv_finish(y[r + u] + s[u], 0.0f, false, bound);
        }
    }
    for (; r < rows; r++) {
        float s = 0.0f;
        for (size_t k0 = 0u; k0 < cols; k0 += plan.k_block) {
            size_t klen = (k0 + plan.k_block <= cols) ? plan.k_block : (cols - k0);
            s += wubu_dot_dual_acc_f32(W + r * cols + k0, x + k0, klen);
        }
        y[r] = wubu_gemv_finish(y[r] + s, 0.0f, false, bound);
    }
}

/* GAP-0063: brute-force differential oracle + boundary fuzz. Returns 0 on
 * success, non-zero if any function drifts outside the tolerance or produces
 * a non-finite output. */
static uint64_t wubu_gemv_rng_next(uint64_t *state)
{
    uint64_t x = *state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    return x * 2685821657736338717ULL;
}

static float wubu_gemv_rand_unit(uint64_t *state)
{
    return (float)((wubu_gemv_rng_next(state) >> 40) & 0xFFFFFFu) / (float)0x1000000u;
}

static double wubu_gemv_ref_dot_f64(const float *w, const float *x, size_t cols)
{
    double acc = 0.0;
    for (size_t k = 0u; k < cols; k++) acc += (double)w[k] * (double)x[k];
    return acc;
}

static int wubu_gemv_rows_within_tol(const float *y, const float *W,
                                     const float *x, size_t rows, size_t cols,
                                     double tol)
{
    for (size_t r = 0u; r < rows; r++) {
        double ref = wubu_gemv_ref_dot_f64(W + r * cols, x, cols);
        double got = (double)y[r];
        if (!isfinite(got)) return 1;
        if (fabs(got - ref) > tol * (1.0 + fabs(ref))) return 2;
    }
    return 0;
}

int wubu_gemv_self_test(uint64_t seed)
{
    enum { W09_MAXR = 96, W09_MAXC = 96 };
    float Wbuf[W09_MAXR * W09_MAXC];
    float xbuf[W09_MAXC];
    float y1[W09_MAXR], y2[W09_MAXR], y3[W09_MAXR], y4[W09_MAXR];
    const size_t boundary[] = { 0u, 1u, 2u, 3u, 7u, 8u, 9u, 12u, 15u, 16u,
                                17u, 23u, 24u, 31u, 32u, 33u, 63u, 64u, 65u,
                                95u, 96u };
    uint64_t st = seed ? seed : 1u;
    int failures = 0;

    /* 1. Multi-seed differential oracle against a double-precision reference. */
    for (int s = 0; s < 8; s++) {
        uint64_t rs = st ^ (0x9E3779B97F4A7C15ULL * (uint64_t)(s + 1));
        size_t rows = 1u + (size_t)(wubu_gemv_rng_next(&rs) % 19u);
        size_t cols = 1u + (size_t)(wubu_gemv_rng_next(&rs) % 67u);
        for (size_t i = 0u; i < rows * cols; i++)
            Wbuf[i] = (wubu_gemv_rand_unit(&rs) * 2.0f - 1.0f) * 1.5f;
        for (size_t k = 0u; k < cols; k++)
            xbuf[k] = (wubu_gemv_rand_unit(&rs) * 2.0f - 1.0f) * 1.5f;
        wubu_gemv_f32_simd(Wbuf, xbuf, y1, rows, cols, false);
        wubu_gemv_12row_f32(Wbuf, xbuf, y2, rows, cols, false);
        wubu_gemv_16row_f32(Wbuf, xbuf, y3, rows, cols, false);
        wubu_gemv_kblocked_f32(Wbuf, xbuf, y4, rows, cols, 16u, false);
        if (wubu_gemv_rows_within_tol(y1, Wbuf, xbuf, rows, cols, 1e-4)) failures++;
        if (wubu_gemv_rows_within_tol(y2, Wbuf, xbuf, rows, cols, 1e-4)) failures++;
        if (wubu_gemv_rows_within_tol(y3, Wbuf, xbuf, rows, cols, 1e-4)) failures++;
        if (wubu_gemv_rows_within_tol(y4, Wbuf, xbuf, rows, cols, 1e-4)) failures++;
    }

    /* 1b. Discrete exact-match path: small integers are exactly representable. */
    {
        size_t rows = 8u, cols = 32u;
        for (size_t i = 0u; i < rows * cols; i++)
            Wbuf[i] = (float)((int)(wubu_gemv_rng_next(&st) % 9u) - 4);
        for (size_t k = 0u; k < cols; k++)
            xbuf[k] = (float)((int)(wubu_gemv_rng_next(&st) % 9u) - 4);
        wubu_gemv_f32_simd(Wbuf, xbuf, y1, rows, cols, false);
        wubu_gemv_12row_f32(Wbuf, xbuf, y2, rows, cols, false);
        wubu_gemv_16row_f32(Wbuf, xbuf, y3, rows, cols, false);
        wubu_gemv_kblocked_f32(Wbuf, xbuf, y4, rows, cols, 16u, false);
        for (size_t r = 0u; r < rows; r++) {
            long ref = 0;
            for (size_t k = 0u; k < cols; k++)
                ref += (long)Wbuf[r * cols + k] * (long)xbuf[k];
            if (y1[r] != (float)ref || y2[r] != (float)ref ||
                y3[r] != (float)ref || y4[r] != (float)ref) failures++;
        }
    }

    /* 2. Boundary shapes: empty, singleton, unaligned, non-multiple width. */
    for (size_t bi = 0u; bi < sizeof(boundary) / sizeof(boundary[0]); bi++) {
        size_t rows = boundary[bi];
        size_t cols = boundary[(bi * 7u + 3u) % (sizeof(boundary) / sizeof(boundary[0]))];
        for (size_t i = 0u; i < rows * cols; i++)
            Wbuf[i] = (float)((int)(wubu_gemv_rng_next(&st) % 17u) - 8) * 0.125f;
        for (size_t k = 0u; k < cols; k++)
            xbuf[k] = (float)((int)(wubu_gemv_rng_next(&st) % 17u) - 8) * 0.125f;
        memset(y1, 0, sizeof(y1));
        memset(y2, 0, sizeof(y2));
        memset(y3, 0, sizeof(y3));
        memset(y4, 0, sizeof(y4));
        wubu_gemv_f32_simd(Wbuf, xbuf, y1, rows, cols, false);
        wubu_gemv_12row_f32(Wbuf, xbuf, y2, rows, cols, false);
        wubu_gemv_16row_f32(Wbuf, xbuf, y3, rows, cols, false);
        wubu_gemv_kblocked_f32(Wbuf, xbuf, y4, rows, cols, 16u, false);
        if (rows > 0u && cols > 0u) {
            if (wubu_gemv_rows_within_tol(y1, Wbuf, xbuf, rows, cols, 1e-4)) failures++;
            if (wubu_gemv_rows_within_tol(y2, Wbuf, xbuf, rows, cols, 1e-4)) failures++;
            if (wubu_gemv_rows_within_tol(y3, Wbuf, xbuf, rows, cols, 1e-4)) failures++;
            if (wubu_gemv_rows_within_tol(y4, Wbuf, xbuf, rows, cols, 1e-4)) failures++;
        }
    }

    /* 3. 1,000 deterministic fuzz lengths: zero faults, 100% finite. */
    for (size_t i = 0u; i < 1000u; i++) {
        size_t rows = 1u + (i % 15u);
        size_t cols = i % 97u;
        for (size_t j = 0u; j < rows * cols; j++)
            Wbuf[j] = (wubu_gemv_rand_unit(&st) * 2.0f - 1.0f);
        for (size_t k = 0u; k < cols; k++)
            xbuf[k] = (wubu_gemv_rand_unit(&st) * 2.0f - 1.0f);
        memset(y1, 0, sizeof(y1));
        if ((i % 4u) == 0u) wubu_gemv_f32_simd(Wbuf, xbuf, y1, rows, cols, false);
        else if ((i % 4u) == 1u) wubu_gemv_12row_f32(Wbuf, xbuf, y1, rows, cols, false);
        else if ((i % 4u) == 2u) wubu_gemv_16row_f32(Wbuf, xbuf, y1, rows, cols, false);
        else wubu_gemv_kblocked_f32(Wbuf, xbuf, y1, rows, cols, 16u, false);
        for (size_t r = 0u; r < rows; r++)
            if (!isfinite(y1[r])) failures++;
        if (cols > 0u && wubu_gemv_rows_within_tol(y1, Wbuf, xbuf, rows, cols, 1e-4))
            failures++;
    }

    /* 4. Null/overflow rejection and non-finite input zeroing. */
    float dummyw[8] = {0.0f}, dummyx[8] = {0.0f}, dummyy[8] = {0.0f};
    wubu_gemv_f32_simd(NULL, dummyx, dummyy, 8u, 8u, false);
    if (wubu_gemv_last_error_code() != WUBU_TILING_ERR_ARGUMENT) failures++;
    wubu_gemv_f32_simd(dummyw, dummyx, dummyy, SIZE_MAX / 2u, 8u, false);
    if (wubu_gemv_last_error_code() != WUBU_TILING_ERR_OVERFLOW) failures++;
    dummyx[0] = NAN;
    wubu_gemv_f32_simd(dummyw, dummyx, dummyy, 8u, 8u, false);
    if (wubu_gemv_last_error_code() != WUBU_TILING_ERR_NONFINITE) failures++;
    for (size_t r = 0u; r < 8u; r++)
        if (!isfinite(dummyy[r])) failures++;

    /* 5. 10,000 extreme-scale inputs: every output finite. */
    for (size_t i = 0u; i < 10000u; i++) {
        size_t rows = 1u + ((i / 7u) % 5u);
        size_t cols = 1u + (i % 7u);
        int e = (int)(i % 121u) - 60;
        float scale = ldexpf(1.0f, e);
        for (size_t j = 0u; j < rows * cols; j++)
            Wbuf[j] = (wubu_gemv_rng_next(&st) & 1u) ? scale : -scale;
        for (size_t k = 0u; k < cols; k++)
            xbuf[k] = (wubu_gemv_rng_next(&st) & 1u) ? scale : -scale;
        memset(y1, 0, sizeof(y1));
        if ((i % 4u) == 0u) wubu_gemv_f32_simd(Wbuf, xbuf, y1, rows, cols, false);
        else if ((i % 4u) == 1u) wubu_gemv_12row_f32(Wbuf, xbuf, y1, rows, cols, false);
        else if ((i % 4u) == 2u) wubu_gemv_16row_f32(Wbuf, xbuf, y1, rows, cols, false);
        else wubu_gemv_kblocked_f32(Wbuf, xbuf, y1, rows, cols, 16u, false);
        for (size_t r = 0u; r < rows; r++)
            if (!isfinite(y1[r])) failures++;
    }
    return failures == 0 ? 0 : 1;
}


/* W2500-1508 & W2500-1509: fused bias epilogue inside the tile pass */
int wubu_tiled_gemm_bias(size_t M, size_t N, size_t K,
                         const float *A, bool trans_a,
                         const float *B, bool trans_b,
                         const float *bias,
                         float *C, bool accumulate,
                         const WuBuTileConfig *cfg,
                         WuBuTileStats *stats_out)
{
    return wubu_tiled_gemm_impl(M, N, K, A, trans_a, B, trans_b, bias,
                                C, accumulate, cfg, stats_out);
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
