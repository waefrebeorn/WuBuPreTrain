/*
 * wubu_fastgemm.c -- Hardware-aware fused BitBall GEMM + block-tiled
 * Flash-Hyperbolic attention (WuBu Phase 6 Lane 2, Gate AB).
 *
 * The fused GEMM reads the packed ternary representation of a WuBuBitBallMatrix
 * directly, decodes trits to int8 (never float32), quantizes the fp32
 * activations to int4/int8 per BitBall group, and folds the per-group weight
 * and activation scales per the integer-exact microscaling rule. Scalar, AVX2
 * and AVX-512 paths accumulate the identical int32 dot product, so their float
 * outputs match bit-for-bit.
 *
 * Every threshold/tile lives in WuBuFastGemmCfg or the call-site config.
 */
#include "wubu_fastgemm.h"
#include "wubu_kernels.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif

#if defined(__x86_64__) || defined(__i386__)
#if defined(__AVX2__) && defined(__FMA__)
#define FASTGEMM_HAVE_AVX2 1
#endif
#if defined(__AVX512F__)
#define FASTGEMM_HAVE_AVX512F 1
#endif
#if defined(__AVX512F__) && defined(__AVX512VNNI__)
#define FASTGEMM_HAVE_AVX512VNNI 1
#endif
#endif

/* ------------------------------------------------------------------------- */
/* Runtime ISA state                                                         */
/* ------------------------------------------------------------------------- */

static WuBuFastGemmIsa g_forced_isa = WUBU_FASTGEMM_ISA_AUTO;
static uint32_t       g_isa_mask = 0u;
static size_t         g_traffic_bytes = 0u;

const char *wubu_fastgemm_isa_name(WuBuFastGemmIsa isa)
{
    switch (isa) {
    case WUBU_FASTGEMM_ISA_AUTO:        return "auto";
    case WUBU_FASTGEMM_ISA_SCALAR:      return "scalar";
    case WUBU_FASTGEMM_ISA_AVX2:        return "avx2";
    case WUBU_FASTGEMM_ISA_AVX512:      return "avx512";
    case WUBU_FASTGEMM_ISA_AVX512_VNNI: return "avx512_vnni";
    default:                            return "unknown";
    }
}

static bool fastgemm_isa_compiled(WuBuFastGemmIsa isa)
{
    switch (isa) {
    case WUBU_FASTGEMM_ISA_SCALAR:
        return true;
#ifdef FASTGEMM_HAVE_AVX2
    case WUBU_FASTGEMM_ISA_AVX2:
        return true;
#endif
#ifdef FASTGEMM_HAVE_AVX512F
    case WUBU_FASTGEMM_ISA_AVX512:
        return true;
#endif
#ifdef FASTGEMM_HAVE_AVX512VNNI
    case WUBU_FASTGEMM_ISA_AVX512_VNNI:
        return true;
#endif
    default:
        return false;
    }
}

static bool fastgemm_isa_hardware(WuBuFastGemmIsa isa)
{
    WuBuKernelCaps caps = wubu_kernel_detect_caps();
    switch (isa) {
    case WUBU_FASTGEMM_ISA_SCALAR:
        return true;
    case WUBU_FASTGEMM_ISA_AVX2:
        return caps.os_avx && caps.avx2 && caps.fma;
    case WUBU_FASTGEMM_ISA_AVX512:
        return caps.os_avx512 && caps.avx512f;
    case WUBU_FASTGEMM_ISA_AVX512_VNNI:
        return caps.os_avx512 && caps.avx512f && caps.avx512_vnni;
    default:
        return false;
    }
}

static bool fastgemm_isa_supported(WuBuFastGemmIsa isa)
{
    if (isa == WUBU_FASTGEMM_ISA_SCALAR) return true;
    if (!fastgemm_isa_compiled(isa)) return false;
    if (!fastgemm_isa_hardware(isa)) return false;
    if (g_isa_mask != 0u && (g_isa_mask & (1u << (unsigned)isa)) == 0u) {
        return false;
    }
    return true;
}

WuBuFastGemmIsa wubu_fastgemm_detect_isa(void)
{
    static const WuBuFastGemmIsa order[4] = {
        WUBU_FASTGEMM_ISA_AVX512_VNNI,
        WUBU_FASTGEMM_ISA_AVX512,
        WUBU_FASTGEMM_ISA_AVX2,
        WUBU_FASTGEMM_ISA_SCALAR
    };
    for (int i = 0; i < 4; i++) {
        if (fastgemm_isa_supported(order[i])) return order[i];
    }
    return WUBU_FASTGEMM_ISA_SCALAR;
}

WuBuFastGemmIsa wubu_fastgemm_forced_isa(void)
{
    return g_forced_isa;
}

WuBuFastGemmIsa wubu_fastgemm_active_isa(void)
{
    if (g_forced_isa != WUBU_FASTGEMM_ISA_AUTO &&
        fastgemm_isa_supported(g_forced_isa)) {
        return g_forced_isa;
    }
    return wubu_fastgemm_detect_isa();
}

int wubu_fastgemm_force_isa(WuBuFastGemmIsa isa)
{
    if (isa == WUBU_FASTGEMM_ISA_AUTO) {
        g_forced_isa = WUBU_FASTGEMM_ISA_AUTO;
        return 0;
    }
    if (isa < WUBU_FASTGEMM_ISA_SCALAR ||
        isa > WUBU_FASTGEMM_ISA_AVX512_VNNI) {
        return -1;
    }
    if (!fastgemm_isa_supported(isa)) return -1;
    g_forced_isa = isa;
    return 0;
}

void wubu_fastgemm_reset_isa(void)
{
    g_forced_isa = WUBU_FASTGEMM_ISA_AUTO;
}

void wubu_fastgemm_test_isa_mask(uint32_t mask)
{
    g_isa_mask = mask;
}

uint32_t wubu_fastgemm_isa_mask(void)
{
    return g_isa_mask;
}

void wubu_fastgemm_traffic_reset(void)
{
    g_traffic_bytes = 0u;
}

size_t wubu_fastgemm_traffic_bytes(void)
{
    return g_traffic_bytes;
}

/* ------------------------------------------------------------------------- */
/* Configuration                                                             */
/* ------------------------------------------------------------------------- */

void wubu_fastgemm_default_cfg(WuBuFastGemmCfg *cfg)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->block_k = 64;
    cfg->block_n = 16;
    cfg->act_bits = 8;
    cfg->clamp_min = -1.0e30f;
    cfg->clamp_max = 1.0e30f;
    cfg->scale_min = 0.0f;
    cfg->scale_max = 1.0e30f;
    cfg->scale_step = 0.0f;
    cfg->act_scale_min = 1.0e-8f;
    cfg->act_scale_max = 1.0e30f;
    cfg->act_scale_step = 0.0f;
}

int wubu_fastgemm_cfg_validate(const WuBuFastGemmCfg *cfg,
                               const WuBuBitBallMatrix *weights)
{
    if (!cfg || !weights) return -1;
    if (!weights->packed || !weights->scales) return -1;
    if (weights->rows == 0u || weights->cols == 0u) return -1;
    if (weights->group_size == 0u || weights->groups == 0u) return -1;
    if (cfg->act_bits != 4u && cfg->act_bits != 8u) return -1;
    if (cfg->block_k == 0u || cfg->block_n == 0u) return -1;
    if (!isfinite(cfg->clamp_min) || !isfinite(cfg->clamp_max)) return -1;
    if (!isfinite(cfg->scale_min) || !isfinite(cfg->scale_max)) return -1;
    if (!isfinite(cfg->act_scale_min) || !isfinite(cfg->act_scale_max)) return -1;
    if (!isfinite(cfg->scale_step) || !isfinite(cfg->act_scale_step)) return -1;
    if (cfg->clamp_min > cfg->clamp_max) return -1;
    if (cfg->scale_min < 0.0f || cfg->scale_min > cfg->scale_max) return -1;
    if (cfg->act_scale_min <= 0.0f ||
        cfg->act_scale_min > cfg->act_scale_max) return -1;
    if (cfg->scale_step < 0.0f || cfg->act_scale_step < 0.0f) return -1;
    return 0;
}

/* ------------------------------------------------------------------------- */
/* Numeric helpers                                                           */
/* ------------------------------------------------------------------------- */

static bool fastgemm_mul_ok(size_t a, size_t b, size_t elem)
{
    if (a != 0u && b > SIZE_MAX / a) return false;
    size_t product = a * b;
    if (elem != 0u && product > SIZE_MAX / elem) return false;
    return true;
}

static size_t fastgemm_round_up(size_t value, size_t alignment)
{
    if (alignment == 0u) return value;
    size_t rem = value % alignment;
    if (rem == 0u) return value;
    if (value > SIZE_MAX - (alignment - rem)) return 0u;
    return value + (alignment - rem);
}

static uint8_t fastgemm_trit_code(uint8_t code)
{
    if (code == 0u) return 0u;   /* -1 */
    if (code == 1u) return 1u;   /*  0 */
    return 2u;                   /* +1 (code 3 is never emitted) */
}

static int32_t fastgemm_round_nearest(float v)
{
    if (!isfinite(v)) return 0;
    return (int32_t)(v >= 0.0f ? (v + 0.5f) : (v - 0.5f));
}

static double fastgemm_snap_scale(double value, float lo, float hi, float step)
{
    if (!isfinite(value)) value = (double)lo;
    double min_v = (double)lo;
    double max_v = (double)hi;
    if (max_v < min_v) max_v = min_v;
    if (value < min_v) value = min_v;
    if (value > max_v) value = max_v;
    if (step > 0.0f) {
        double s = (double)step;
        value = floor(value / s + 0.5) * s;
        if (value < min_v) value = min_v;
        if (value > max_v) value = max_v;
    }
    return value;
}

/* ------------------------------------------------------------------------- */
/* Weight decode: packed trits -> int8 {-1, 0, +1}                            */
/* ------------------------------------------------------------------------- */

static size_t fastgemm_decode_weights(const WuBuBitBallMatrix *W,
                                      int8_t *wdec, size_t group_stride,
                                      size_t Kpad)
{
    const size_t rows = (size_t)W->rows;
    const size_t cols = (size_t)W->cols;
    const size_t row_bytes = (size_t)W->packed_row_bytes;
    static const uint32_t powers[5] = { 1u, 3u, 9u, 27u, 81u };

    for (size_t row = 0; row < rows; row++) {
        int8_t *dst = wdec + row * Kpad;
        for (size_t byte_col = 0; byte_col < row_bytes; byte_col++) {
            uint8_t byte = W->packed[byte_col * rows + row];
            if (W->encoding == WUBU_BITBALL_PACK_TWO_BIT) {
                for (size_t t = 0; t < 4u; t++) {
                    size_t col = byte_col * 4u + t;
                    if (col >= cols) break;
                    uint8_t code = (uint8_t)((byte >> (2u * t)) & 3u);
                    dst[(col / (size_t)W->group_size) * group_stride +
                        (col % (size_t)W->group_size)] = (int8_t)((int)fastgemm_trit_code(code) - 1);
                }
            } else {
                for (size_t t = 0; t < 5u; t++) {
                    size_t col = byte_col * 5u + t;
                    if (col >= cols) break;
                    uint32_t digit = ((uint32_t)byte / powers[t]) % 3u;
                    dst[(col / (size_t)W->group_size) * group_stride +
                        (col % (size_t)W->group_size)] = (int8_t)((int)digit - 1);
                }
            }
        }
    }

    size_t bytes = rows * row_bytes +
                   rows * (size_t)W->groups * sizeof(double);
    return bytes;
}

/* ------------------------------------------------------------------------- */
/* Activation quantization: fp32 -> int4/int8 per group (deterministic)      */
/* ------------------------------------------------------------------------- */

static void fastgemm_quantize_activations(const float *A, size_t M, size_t K,
                                          size_t groups, size_t group_size,
                                          size_t group_stride, size_t Kpad,
                                          const WuBuFastGemmCfg *cfg,
                                          int8_t *qact, double *ascale,
                                          int32_t *asum)
{
    const float qmax = (cfg->act_bits == 4u) ? 7.0f : 127.0f;

    for (size_t m = 0; m < M; m++) {
        const float *src = A + m * K;
        int8_t *row = qact + m * Kpad;
        double *sc = ascale + m * groups;
        int32_t *sm = asum + m * groups;
        memset(row, 0, Kpad * sizeof(int8_t));

        for (size_t g = 0; g < groups; g++) {
            size_t base = g * group_size;
            size_t len = (base + group_size <= K) ? group_size : (K - base);
            float max_abs = 0.0f;
            for (size_t k = 0; k < len; k++) {
                float v = src[base + k];
                if (!isfinite(v)) v = 0.0f;
                if (v < cfg->clamp_min) v = cfg->clamp_min;
                if (v > cfg->clamp_max) v = cfg->clamp_max;
                float av = fabsf(v);
                if (av > max_abs) max_abs = av;
            }
            double scale = (double)max_abs / (double)qmax;
            scale = fastgemm_snap_scale(scale, cfg->act_scale_min,
                                        cfg->act_scale_max,
                                        cfg->act_scale_step);
            if (scale == 0.0) scale = 0.0; /* zero group stays zero */
            float inv = (scale > 0.0) ? (float)(1.0 / scale) : 0.0f;
            int32_t sum = 0;
            int8_t *dst = row + g * group_stride;
            for (size_t k = 0; k < len; k++) {
                float v = src[base + k];
                if (!isfinite(v)) v = 0.0f;
                if (v < cfg->clamp_min) v = cfg->clamp_min;
                if (v > cfg->clamp_max) v = cfg->clamp_max;
                float qf = v * inv;
                if (qf > qmax) qf = qmax;
                if (qf < -qmax) qf = -qmax;
                int32_t q = fastgemm_round_nearest(qf);
                if (q > (int32_t)qmax) q = (int32_t)qmax;
                if (q < -(int32_t)qmax) q = -(int32_t)qmax;
                dst[k] = (int8_t)q;
                sum += q;
            }
            sc[g] = scale;
            sm[g] = sum;
        }
    }
}

static void fastgemm_weight_scales(const WuBuBitBallMatrix *W,
                                   const WuBuFastGemmCfg *cfg,
                                   double *weff)
{
    size_t rows = (size_t)W->rows;
    size_t groups = (size_t)W->groups;
    for (size_t row = 0; row < rows; row++) {
        for (size_t g = 0; g < groups; g++) {
            double v = W->scales[row * groups + g];
            weff[row * groups + g] = fastgemm_snap_scale(
                v, cfg->scale_min, cfg->scale_max, cfg->scale_step);
        }
    }
}

/* Keep the portable scalar fallback a genuine scalar baseline so the measured
 * speedup reflects ISA dispatch rather than compiler auto-vectorization. */
#if defined(__GNUC__) && !defined(__clang__)
#define FASTGEMM_SCALAR_ATTR \
    __attribute__((noinline, optimize("O2", "no-tree-vectorize")))
#else
#define FASTGEMM_SCALAR_ATTR
#endif

/* ------------------------------------------------------------------------- */
/* Scalar fused kernel                                                       */
/* ------------------------------------------------------------------------- */

FASTGEMM_SCALAR_ATTR static void fastgemm_rows_scalar(const int8_t *qact, const int8_t *wdec,
                                 const double *ascale, const double *weff,
                                 size_t M, size_t N, size_t K, size_t groups,
                                 size_t group_size, size_t group_stride,
                                 size_t Kpad, float *C)
{
    for (size_t m = 0; m < M; m++) {
        const int8_t *qa_row = qact + m * Kpad;
        for (size_t n = 0; n < N; n++) {
            const int8_t *wd_row = wdec + n * Kpad;
            double acc = 0.0;
            for (size_t g = 0; g < groups; g++) {
                size_t base = g * group_size;
                size_t len = (base + group_size <= K) ? group_size : (K - base);
                const int8_t *qa = qa_row + g * group_stride;
                const int8_t *wd = wd_row + g * group_stride;
                int32_t idot = 0;
                for (size_t k = 0; k < len; k++) {
                    idot += (int32_t)wd[k] * (int32_t)qa[k];
                }
                acc += (double)idot * (weff[n * groups + g] *
                                       ascale[m * groups + g]);
            }
            C[m * N + n] = (float)acc;
        }
    }
}

/* ------------------------------------------------------------------------- */
/* AVX2 + FMA fused kernel                                                   */
/* ------------------------------------------------------------------------- */

#ifdef FASTGEMM_HAVE_AVX2
static int32_t fastgemm_hsum256(__m256i v)
{
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
    return _mm_cvtsi128_si32(s);
}

static int32_t fastgemm_group_dot_avx2(const int8_t *w, const int8_t *a,
                                       size_t stride)
{
    __m256i acc = _mm256_setzero_si256();
    for (size_t k = 0; k < stride; k += 32u) {
        __m256i w8 = _mm256_loadu_si256(
            (const __m256i *)(const void *)(w + k));
        __m256i a8 = _mm256_loadu_si256(
            (const __m256i *)(const void *)(a + k));
        __m256i wlo = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(w8));
        __m256i whi = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(w8, 1));
        __m256i alo = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(a8));
        __m256i ahi = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(a8, 1));
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(wlo, alo));
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(whi, ahi));
    }
    return fastgemm_hsum256(acc);
}

static void fastgemm_rows_avx2(const int8_t *qact, const int8_t *wdec,
                               const double *ascale, const double *weff,
                               size_t M, size_t N, size_t groups,
                               size_t group_stride, size_t Kpad,
                               size_t block_n, float *C)
{
    for (size_t nb = 0; nb < N; nb += block_n) {
        size_t n_end = nb + block_n;
        if (n_end > N) n_end = N;
        for (size_t m = 0; m < M; m++) {
            const int8_t *qa_row = qact + m * Kpad;
            const double *as_row = ascale + m * groups;
            for (size_t n = nb; n < n_end; n++) {
                const int8_t *wd_row = wdec + n * Kpad;
                const double *ws_row = weff + n * groups;
                double acc = 0.0;
                for (size_t g = 0; g < groups; g++) {
                    int32_t idot = fastgemm_group_dot_avx2(
                        wd_row + g * group_stride,
                        qa_row + g * group_stride, group_stride);
                    acc += (double)idot * (ws_row[g] * as_row[g]);
                }
                C[m * N + n] = (float)acc;
            }
        }
    }
}
#endif /* FASTGEMM_HAVE_AVX2 */

/* ------------------------------------------------------------------------- */
/* AVX-512F fused kernel                                                     */
/* ------------------------------------------------------------------------- */

#ifdef FASTGEMM_HAVE_AVX512F
static int32_t fastgemm_hsum512(__m512i v)
{
    return _mm512_reduce_add_epi32(v);
}

static int32_t fastgemm_group_dot_avx512f(const int8_t *w, const int8_t *a,
                                          size_t stride)
{
    __m512i acc = _mm512_setzero_si512();
    for (size_t k = 0; k < stride; k += 32u) {
        __m256i w8 = _mm256_loadu_si256(
            (const __m256i *)(const void *)(w + k));
        __m256i a8 = _mm256_loadu_si256(
            (const __m256i *)(const void *)(a + k));
        __m512i w16 = _mm512_cvtepi8_epi16(w8);
        __m512i a16 = _mm512_cvtepi8_epi16(a8);
        acc = _mm512_add_epi32(acc, _mm512_madd_epi16(w16, a16));
    }
    return fastgemm_hsum512(acc);
}

static void fastgemm_rows_avx512f(const int8_t *qact, const int8_t *wdec,
                                  const double *ascale, const double *weff,
                                  size_t M, size_t N, size_t groups,
                                  size_t group_stride, size_t Kpad,
                                  size_t block_n, float *C)
{
    for (size_t nb = 0; nb < N; nb += block_n) {
        size_t n_end = nb + block_n;
        if (n_end > N) n_end = N;
        for (size_t m = 0; m < M; m++) {
            const int8_t *qa_row = qact + m * Kpad;
            const double *as_row = ascale + m * groups;
            for (size_t n = nb; n < n_end; n++) {
                const int8_t *wd_row = wdec + n * Kpad;
                const double *ws_row = weff + n * groups;
                double acc = 0.0;
                for (size_t g = 0; g < groups; g++) {
                    int32_t idot = fastgemm_group_dot_avx512f(
                        wd_row + g * group_stride,
                        qa_row + g * group_stride, group_stride);
                    acc += (double)idot * (ws_row[g] * as_row[g]);
                }
                C[m * N + n] = (float)acc;
            }
        }
    }
}
#endif /* FASTGEMM_HAVE_AVX512F */

/* ------------------------------------------------------------------------- */
/* AVX-512 VNNI fused kernel                                                 */
/* ------------------------------------------------------------------------- */

#ifdef FASTGEMM_HAVE_AVX512VNNI
static int32_t fastgemm_group_dot_vnni(const int8_t *w, const int8_t *a,
                                       size_t stride, int32_t asum)
{
    __m512i acc = _mm512_setzero_si512();
    const __m512i ones = _mm512_set1_epi8(1);
    for (size_t k = 0; k < stride; k += 64u) {
        __m512i w8 = _mm512_loadu_si512((const void *)(w + k));
        __m512i a8 = _mm512_loadu_si512((const void *)(a + k));
        __m512i u8 = _mm512_add_epi8(w8, ones);
        acc = _mm512_dpbusd_epi32(acc, u8, a8);
    }
    return fastgemm_hsum512(acc) - asum;
}

static void fastgemm_rows_vnni(const int8_t *qact, const int8_t *wdec,
                               const double *ascale, const double *weff,
                               const int32_t *asum, size_t M, size_t N,
                               size_t groups, size_t group_stride, size_t Kpad,
                               size_t block_n, float *C)
{
    for (size_t nb = 0; nb < N; nb += block_n) {
        size_t n_end = nb + block_n;
        if (n_end > N) n_end = N;
        for (size_t m = 0; m < M; m++) {
            const int8_t *qa_row = qact + m * Kpad;
            const double *as_row = ascale + m * groups;
            const int32_t *sm_row = asum + m * groups;
            for (size_t n = nb; n < n_end; n++) {
                const int8_t *wd_row = wdec + n * Kpad;
                const double *ws_row = weff + n * groups;
                double acc = 0.0;
                for (size_t g = 0; g < groups; g++) {
                    int32_t idot = fastgemm_group_dot_vnni(
                        wd_row + g * group_stride,
                        qa_row + g * group_stride, group_stride, sm_row[g]);
                    acc += (double)idot * (ws_row[g] * as_row[g]);
                }
                C[m * N + n] = (float)acc;
            }
        }
    }
}
#endif /* FASTGEMM_HAVE_AVX512VNNI */

/* ------------------------------------------------------------------------- */
/* Fused GEMM entry points                                                   */
/* ------------------------------------------------------------------------- */

int wubu_fastgemm_bitball_isa(WuBuFastGemmIsa isa,
                              const float *A, size_t M,
                              const WuBuBitBallMatrix *W,
                              float *C, const WuBuFastGemmCfg *cfg)
{
    if (!A || !W || !C || !cfg) return -1;
    if (wubu_fastgemm_cfg_validate(cfg, W) != 0) return -1;
    if (isa == WUBU_FASTGEMM_ISA_AUTO) isa = wubu_fastgemm_active_isa();
    if (!fastgemm_isa_supported(isa)) return -1;

    size_t N = (size_t)W->rows;
    size_t K = (size_t)W->cols;
    size_t group_size = (size_t)W->group_size;
    size_t groups = (size_t)W->groups;

    size_t group_stride = fastgemm_round_up(group_size, 64u);
    if (group_stride == 0u) return -1;
    if (!fastgemm_mul_ok(groups, group_stride, 1u)) return -1;
    size_t Kpad = groups * group_stride;
    if (Kpad == 0u) return -1;

    if (!fastgemm_mul_ok(M, Kpad, sizeof(int8_t))) return -1;
    if (!fastgemm_mul_ok(N, Kpad, sizeof(int8_t))) return -1;
    if (!fastgemm_mul_ok(M, groups, sizeof(double))) return -1;
    if (!fastgemm_mul_ok(N, groups, sizeof(double))) return -1;
    if (!fastgemm_mul_ok(M, groups, sizeof(int32_t))) return -1;

    int8_t *qact = (int8_t *)malloc(M * Kpad * sizeof(int8_t));
    int8_t *wdec = (int8_t *)malloc(N * Kpad * sizeof(int8_t));
    double *ascale = (double *)malloc(M * groups * sizeof(double));
    double *weff = (double *)malloc(N * groups * sizeof(double));
    int32_t *asum = (int32_t *)malloc(M * groups * sizeof(int32_t));
    if (!qact || !wdec || !ascale || !weff || !asum) {
        free(qact); free(wdec); free(ascale); free(weff); free(asum);
        return -1;
    }

    memset(wdec, 0, N * Kpad * sizeof(int8_t));
    fastgemm_quantize_activations(A, M, K, groups, group_size,
                                  group_stride, Kpad, cfg,
                                  qact, ascale, asum);
    g_traffic_bytes = fastgemm_decode_weights(W, wdec, group_stride, Kpad);
    fastgemm_weight_scales(W, cfg, weff);

    switch (isa) {
    case WUBU_FASTGEMM_ISA_SCALAR:
        fastgemm_rows_scalar(qact, wdec, ascale, weff, M, N, K, groups,
                             group_size, group_stride, Kpad, C);
        break;
#ifdef FASTGEMM_HAVE_AVX2
    case WUBU_FASTGEMM_ISA_AVX2:
        fastgemm_rows_avx2(qact, wdec, ascale, weff, M, N, groups,
                           group_stride, Kpad, cfg->block_n, C);
        break;
#endif
#ifdef FASTGEMM_HAVE_AVX512F
    case WUBU_FASTGEMM_ISA_AVX512:
        fastgemm_rows_avx512f(qact, wdec, ascale, weff, M, N, groups,
                              group_stride, Kpad, cfg->block_n, C);
        break;
#endif
#ifdef FASTGEMM_HAVE_AVX512VNNI
    case WUBU_FASTGEMM_ISA_AVX512_VNNI:
        fastgemm_rows_vnni(qact, wdec, ascale, weff, asum, M, N, groups,
                           group_stride, Kpad, cfg->block_n, C);
        break;
#endif
    default:
        free(qact); free(wdec); free(ascale); free(weff); free(asum);
        return -1;
    }

    free(qact);
    free(wdec);
    free(ascale);
    free(weff);
    free(asum);
    return 0;
}

int wubu_fastgemm_bitball(const float *A, size_t M,
                          const WuBuBitBallMatrix *W,
                          float *C, const WuBuFastGemmCfg *cfg)
{
    return wubu_fastgemm_bitball_isa(wubu_fastgemm_active_isa(), A, M, W, C,
                                     cfg);
}

/* ------------------------------------------------------------------------- */
/* Flash-Hyperbolic attention                                                */
/* ------------------------------------------------------------------------- */

static bool fastgemm_hyper_cfg_valid(const WuBuFastHyperAttnCfg *cfg)
{
    if (!cfg) return false;
    if (!isfinite(cfg->curvature) || cfg->curvature <= 0.0f) return false;
    if (cfg->q_block == 0u || cfg->k_block == 0u) return false;
    if (!isfinite(cfg->temperature) || cfg->temperature < 0.0f) return false;
    if (!isfinite(cfg->eps) || cfg->eps <= 0.0f || cfg->eps >= 1.0f)
        return false;
    return true;
}

static void fastgemm_hyper_project(const float *X, size_t rows, size_t dim,
                                   float c, float *out)
{
    for (size_t i = 0; i < rows; i++) {
        wubu_klog_map_zero_f32(c, X + i * dim, out + i * dim, dim);
    }
}

static float fastgemm_hyper_score(float c, float temperature, float eps,
                                  const float *qt, const float *kt, size_t dim,
                                  float *scratch)
{
    for (size_t d = 0; d < dim; d++) scratch[d] = -qt[d];
    float n2 = wubu_kmobius_add_norm2_f32(c, scratch, kt, scratch, dim);
    if (!isfinite(n2) || n2 < 0.0f) n2 = 0.0f;
    float arg = sqrtf(c) * sqrtf(n2);
    float cap = 1.0f - eps;
    if (!isfinite(arg) || arg > cap) arg = cap;
    if (arg < 0.0f) arg = 0.0f;
    float d = 2.0f * wubu_kfast_atanh_f32(arg) / sqrtf(c);
    if (!isfinite(d)) d = 0.0f;
    return -temperature * d * d;
}

int wubu_fast_hyper_scores(const float *Q, const float *K, size_t seq_len,
                           size_t dim, const WuBuFastHyperAttnCfg *cfg,
                           float *scores)
{
    if (!Q || !K || !scores || dim == 0u || seq_len == 0u ||
        !fastgemm_hyper_cfg_valid(cfg)) return -1;
    if (!fastgemm_mul_ok(seq_len, dim, sizeof(float))) return -1;
    if (!fastgemm_mul_ok(seq_len, seq_len, sizeof(float))) return -1;

    float *qt = (float *)malloc(seq_len * dim * sizeof(float));
    float *kt = (float *)malloc(seq_len * dim * sizeof(float));
    float *scratch = (float *)malloc(dim * sizeof(float));
    if (!qt || !kt || !scratch) {
        free(qt); free(kt); free(scratch);
        return -1;
    }
    fastgemm_hyper_project(Q, seq_len, dim, cfg->curvature, qt);
    fastgemm_hyper_project(K, seq_len, dim, cfg->curvature, kt);

    for (size_t qb = 0; qb < seq_len; qb += cfg->q_block) {
        size_t q_end = qb + cfg->q_block;
        if (q_end > seq_len) q_end = seq_len;
        for (size_t kb = 0; kb < seq_len; kb += cfg->k_block) {
            size_t k_end = kb + cfg->k_block;
            if (k_end > seq_len) k_end = seq_len;
            for (size_t i = qb; i < q_end; i++) {
                for (size_t j = kb; j < k_end; j++) {
                    scores[i * seq_len + j] = fastgemm_hyper_score(
                        cfg->curvature, cfg->temperature, cfg->eps,
                        qt + i * dim, kt + j * dim, dim, scratch);
                }
            }
        }
    }

    free(qt);
    free(kt);
    free(scratch);
    return 0;
}

int wubu_fast_hyper_scores_ref(const float *Q, const float *K, size_t seq_len,
                               size_t dim, const WuBuFastHyperAttnCfg *cfg,
                               float *scores)
{
    if (!Q || !K || !scores || dim == 0u || seq_len == 0u ||
        !fastgemm_hyper_cfg_valid(cfg)) return -1;

    float *qt = (float *)malloc(seq_len * dim * sizeof(float));
    float *kt = (float *)malloc(seq_len * dim * sizeof(float));
    float *scratch = (float *)malloc(dim * sizeof(float));
    if (!qt || !kt || !scratch) {
        free(qt); free(kt); free(scratch);
        return -1;
    }
    fastgemm_hyper_project(Q, seq_len, dim, cfg->curvature, qt);
    fastgemm_hyper_project(K, seq_len, dim, cfg->curvature, kt);

    for (size_t i = 0; i < seq_len; i++) {
        for (size_t j = 0; j < seq_len; j++) {
            scores[i * seq_len + j] = fastgemm_hyper_score(
                cfg->curvature, cfg->temperature, cfg->eps,
                qt + i * dim, kt + j * dim, dim, scratch);
        }
    }

    free(qt);
    free(kt);
    free(scratch);
    return 0;
}

int wubu_fast_hyper_attn(const float *Q, const float *K, const float *V,
                         size_t seq_len, size_t dim,
                         const WuBuFastHyperAttnCfg *cfg, float *out)
{
    if (!Q || !K || !V || !out || dim == 0u || seq_len == 0u ||
        !fastgemm_hyper_cfg_valid(cfg)) return -1;

    float *qt = (float *)malloc(seq_len * dim * sizeof(float));
    float *kt = (float *)malloc(seq_len * dim * sizeof(float));
    float *block_scores = (float *)malloc(cfg->k_block * sizeof(float));
    float *block_exp = (float *)malloc(cfg->k_block * sizeof(float));
    float *scratch = (float *)malloc(dim * sizeof(float));
    float *acc = (float *)malloc(dim * sizeof(float));
    if (!qt || !kt || !block_scores || !block_exp || !scratch || !acc) {
        free(qt); free(kt); free(block_scores); free(block_exp);
        free(scratch); free(acc);
        return -1;
    }
    fastgemm_hyper_project(Q, seq_len, dim, cfg->curvature, qt);
    fastgemm_hyper_project(K, seq_len, dim, cfg->curvature, kt);

    for (size_t qb = 0; qb < seq_len; qb += cfg->q_block) {
        size_t q_end = qb + cfg->q_block;
        if (q_end > seq_len) q_end = seq_len;
        for (size_t i = qb; i < q_end; i++) {
            float row_max = -INFINITY;
            double row_sum = 0.0;
            for (size_t d = 0; d < dim; d++) acc[d] = 0.0f;

            for (size_t kb = 0; kb < seq_len; kb += cfg->k_block) {
                size_t k_end = kb + cfg->k_block;
                if (k_end > seq_len) k_end = seq_len;
                size_t len = k_end - kb;

                float block_max = -INFINITY;
                for (size_t j = 0; j < len; j++) {
                    float s = fastgemm_hyper_score(
                        cfg->curvature, cfg->temperature, cfg->eps,
                        qt + i * dim, kt + (kb + j) * dim, dim, scratch);
                    block_scores[j] = s;
                    if (s > block_max) block_max = s;
                }
                float new_max = (row_max > block_max) ? row_max : block_max;
                double rescale = 0.0;
                if (row_sum > 0.0) {
                    rescale = (double)expf(row_max - new_max);
                }
                for (size_t j = 0; j < len; j++) {
                    block_exp[j] = block_scores[j] - new_max;
                }
                double block_sum = 0.0;
                /* block_exp is already shifted by the running max, so exp is
                 * safe in place without another per-block renormalization. */
                block_sum = wubu_kexp_sum_f32(block_exp, block_exp, len);
                if (row_sum > 0.0) {
                    row_sum = row_sum * rescale + block_sum;
                    for (size_t d = 0; d < dim; d++) {
                        acc[d] = (float)((double)acc[d] * rescale);
                    }
                } else {
                    row_sum = block_sum;
                }
                for (size_t j = 0; j < len; j++) {
                    float w = block_exp[j];
                    const float *v = V + (kb + j) * dim;
                    for (size_t d = 0; d < dim; d++) {
                        acc[d] += w * v[d];
                    }
                }
                row_max = new_max;
            }

            if (row_sum > 0.0) {
                for (size_t d = 0; d < dim; d++) {
                    acc[d] = (float)((double)acc[d] / row_sum);
                }
            }
            wubu_kexp_map_zero_f32(cfg->curvature, acc, out + i * dim, dim);
        }
    }

    free(qt);
    free(kt);
    free(block_scores);
    free(block_exp);
    free(scratch);
    free(acc);
    return 0;
}

int wubu_fast_hyper_attn_ref(const float *Q, const float *K, const float *V,
                             size_t seq_len, size_t dim,
                             const WuBuFastHyperAttnCfg *cfg, float *out)
{
    if (!Q || !K || !V || !out || dim == 0u || seq_len == 0u ||
        !fastgemm_hyper_cfg_valid(cfg)) return -1;

    float *qt = (float *)malloc(seq_len * dim * sizeof(float));
    float *kt = (float *)malloc(seq_len * dim * sizeof(float));
    float *scores = (float *)malloc(seq_len * sizeof(float));
    float *probs = (float *)malloc(seq_len * sizeof(float));
    float *scratch = (float *)malloc(dim * sizeof(float));
    float *acc = (float *)malloc(dim * sizeof(float));
    if (!qt || !kt || !scores || !probs || !scratch || !acc) {
        free(qt); free(kt); free(scores); free(probs); free(scratch); free(acc);
        return -1;
    }
    fastgemm_hyper_project(Q, seq_len, dim, cfg->curvature, qt);
    fastgemm_hyper_project(K, seq_len, dim, cfg->curvature, kt);

    for (size_t i = 0; i < seq_len; i++) {
        for (size_t j = 0; j < seq_len; j++) {
            scores[j] = fastgemm_hyper_score(
                cfg->curvature, cfg->temperature, cfg->eps,
                qt + i * dim, kt + j * dim, dim, scratch);
        }
        (void)wubu_kfused_softmax_f32(scores, probs, seq_len);
        for (size_t d = 0; d < dim; d++) acc[d] = 0.0f;
        for (size_t j = 0; j < seq_len; j++) {
            float w = probs[j];
            const float *v = V + j * dim;
            for (size_t d = 0; d < dim; d++) acc[d] += w * v[d];
        }
        wubu_kexp_map_zero_f32(cfg->curvature, acc, out + i * dim, dim);
    }

    free(qt);
    free(kt);
    free(scores);
    free(probs);
    free(scratch);
    free(acc);
    return 0;
}
