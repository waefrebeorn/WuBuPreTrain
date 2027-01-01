#include "wubu_ball_ssm.h"
#include "wubu_plato_key.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#define WUBU_BALL_SSM_X86 1
#else
#define WUBU_BALL_SSM_X86 0
#endif

/* Deterministic status codes shared by the ball-SSM entry points.  The
 * historic invalid-argument contract (-1) is preserved so existing callers
 * and suites keep their exact expectations, while new overflow, non-finite
 * and divergence guards report distinct, stable codes. */
enum {
    SSM_STATUS_OK = 0,
    SSM_ERR_INVALID = -1,
    SSM_ERR_NONFINITE = -2,
    SSM_ERR_OVERFLOW = -3,
    SSM_ERR_DIVERGED = -4
};

/* Runtime-selected SIMD kernel family.  The scalar path remains the oracle
 * and the fallback for architectures without AVX2/AVX-512. */
typedef enum {
    SSM_ISA_SCALAR = 0,
    SSM_ISA_AVX2 = 1,
    SSM_ISA_AVX512 = 2
} SsmIsa;

/* 64-byte rows keep every padded token tile cache-line aligned.  The width
 * is derived from the 64-byte tile geometry rather than a model constant. */
#define SSM_TILE_BYTES 64u
#define SSM_TILE_DOUBLES (SSM_TILE_BYTES / sizeof(double))

static int ssm_isa_select(void)
{
#if WUBU_BALL_SSM_X86 && (defined(__GNUC__) || defined(__clang__))
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx512f") &&
        __builtin_cpu_supports("avx512vl") &&
        __builtin_cpu_supports("fma")) {
        return SSM_ISA_AVX512;
    }
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) {
        return SSM_ISA_AVX2;
    }
#endif
    return SSM_ISA_SCALAR;
}

static const char *ssm_isa_name(SsmIsa isa)
{
    switch (isa) {
#if WUBU_BALL_SSM_X86 && (defined(__GNUC__) || defined(__clang__))
    case SSM_ISA_AVX2: return "avx2";
    case SSM_ISA_AVX512: return "avx512";
#endif
    default: return "scalar";
    }
}

const char *wubu_ball_ssm_isa_name(void)
{
    return ssm_isa_name((SsmIsa)ssm_isa_select());
}

static size_t ssm_padded_dim(size_t dim)
{
    return (dim + (SSM_TILE_DOUBLES - 1u)) & ~(SSM_TILE_DOUBLES - 1u);
}

static int ssm_aligned_alloc_doubles(size_t count, double **out)
{
    if (!out || count == 0u) return SSM_ERR_INVALID;
    if (count > SIZE_MAX / sizeof(double)) return SSM_ERR_OVERFLOW;
    size_t bytes = count * sizeof(double);
    size_t alignment = SSM_TILE_BYTES;
    if (bytes > SIZE_MAX - (alignment - 1u)) return SSM_ERR_OVERFLOW;
    bytes = (bytes + alignment - 1u) & ~(alignment - 1u);
    void *memory = aligned_alloc(alignment, bytes);
    if (!memory) return SSM_ERR_OVERFLOW;
    *out = (double *)memory;
    return SSM_STATUS_OK;
}

static double ssm_pi(void)
{
    return atan2(0.0, -1.0);
}

static double ssm_sigmoid(double value)
{
    if (value >= 0.0) {
        double e = exp(-value);
        return 1.0 / (1.0 + e);
    }
    double e = exp(value);
    return e / (1.0 + e);
}

static double ssm_smoothstep(double low, double high, double value)
{
    if (!(high > low)) return value >= high ? 1.0 : 0.0;
    double t = (value - low) / (high - low);
    if (t <= 0.0) return 0.0;
    if (t >= 1.0) return 1.0;
    return t * t * (3.0 - 2.0 * t);
}

static int ssm_finite_array(const double *values, size_t count)
{
    if (!values) return 0;
    for (size_t index = 0; index < count; index++) {
        if (!isfinite(values[index])) return 0;
    }
    return 1;
}

static double ssm_norm(const double *values, size_t count)
{
    double sum = 0.0;
    for (size_t index = 0; index < count; index++) {
        sum += values[index] * values[index];
    }
    return sqrt(sum);
}

/* Overflow-checked element count for a [tokens, dim] tensor. */
static int ssm_checked_span(size_t tokens, size_t dim, size_t *count)
{
    if (dim == 0u || tokens > SIZE_MAX / dim) return SSM_ERR_OVERFLOW;
    if (count) *count = tokens * dim;
    return SSM_STATUS_OK;
}

static double ssm_max_abs_difference(const double *left, const double *right,
                                     size_t count)
{
    double maximum = 0.0;
    for (size_t index = 0; index < count; index++) {
        double difference = fabs(left[index] - right[index]);
        if (difference > maximum) maximum = difference;
    }
    return maximum;
}

static double ssm_vec_dot_scalar(const double *left, const double *right,
                                 size_t count)
{
    double sum = 0.0;
    for (size_t index = 0; index < count; index++) {
        sum += left[index] * right[index];
    }
    return sum;
}

static void ssm_vec_axpy_scalar(double *destination, const double *source,
                                double weight, size_t count)
{
    for (size_t index = 0; index < count; index++) {
        destination[index] += weight * source[index];
    }
}

#if WUBU_BALL_SSM_X86 && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx2,fma")))
static double ssm_vec_dot_avx2(const double *left, const double *right,
                               size_t count)
{
    __m256d acc0 = _mm256_setzero_pd();
    __m256d acc1 = _mm256_setzero_pd();
    size_t index = 0u;
    for (; index + 8u <= count; index += 8u) {
        acc0 = _mm256_fmadd_pd(_mm256_loadu_pd(left + index),
                               _mm256_loadu_pd(right + index), acc0);
        acc1 = _mm256_fmadd_pd(_mm256_loadu_pd(left + index + 4u),
                               _mm256_loadu_pd(right + index + 4u), acc1);
    }
    for (; index + 4u <= count; index += 4u) {
        acc0 = _mm256_fmadd_pd(_mm256_loadu_pd(left + index),
                               _mm256_loadu_pd(right + index), acc0);
    }
    double lanes[4];
    _mm256_storeu_pd(lanes, _mm256_add_pd(acc0, acc1));
    double sum = lanes[0] + lanes[1] + lanes[2] + lanes[3];
    for (; index < count; index++) sum += left[index] * right[index];
    return sum;
}

__attribute__((target("avx512f,fma")))
static double ssm_vec_dot_avx512(const double *left, const double *right,
                                 size_t count)
{
    __m512d acc = _mm512_setzero_pd();
    size_t index = 0u;
    for (; index + 8u <= count; index += 8u) {
        acc = _mm512_fmadd_pd(_mm512_loadu_pd(left + index),
                              _mm512_loadu_pd(right + index), acc);
    }
    if (index + 4u <= count) {
        __m512d tail_left = _mm512_maskz_loadu_pd((__mmask8)0x0Fu,
                                                  left + index);
        __m512d tail_right = _mm512_maskz_loadu_pd((__mmask8)0x0Fu,
                                                   right + index);
        acc = _mm512_fmadd_pd(tail_left, tail_right, acc);
        index += 4u;
    }
    double lanes[8];
    _mm512_storeu_pd(lanes, acc);
    double sum = 0.0;
    for (size_t lane = 0; lane < 8u; lane++) sum += lanes[lane];
    for (; index < count; index++) sum += left[index] * right[index];
    return sum;
}

__attribute__((target("avx2,fma")))
static void ssm_vec_axpy_avx2(double *destination, const double *source,
                              double weight, size_t count)
{
    __m256d broadcast = _mm256_set1_pd(weight);
    size_t index = 0u;
    for (; index + 4u <= count; index += 4u) {
        __m256d dst = _mm256_loadu_pd(destination + index);
        __m256d src = _mm256_loadu_pd(source + index);
        _mm256_storeu_pd(destination + index,
                         _mm256_fmadd_pd(broadcast, src, dst));
    }
    for (; index < count; index++) destination[index] += weight * source[index];
}

__attribute__((target("avx512f,fma")))
static void ssm_vec_axpy_avx512(double *destination, const double *source,
                                double weight, size_t count)
{
    __m512d broadcast = _mm512_set1_pd(weight);
    size_t index = 0u;
    for (; index + 8u <= count; index += 8u) {
        __m512d dst = _mm512_loadu_pd(destination + index);
        __m512d src = _mm512_loadu_pd(source + index);
        _mm512_storeu_pd(destination + index,
                         _mm512_fmadd_pd(broadcast, src, dst));
    }
    for (; index < count; index++) destination[index] += weight * source[index];
}
#endif

static double ssm_vec_dot(SsmIsa isa, const double *left, const double *right,
                          size_t count)
{
#if WUBU_BALL_SSM_X86 && (defined(__GNUC__) || defined(__clang__))
    if (isa == SSM_ISA_AVX512 && count >= 8u) {
        return ssm_vec_dot_avx512(left, right, count);
    }
    if (isa == SSM_ISA_AVX2 && count >= 4u) {
        return ssm_vec_dot_avx2(left, right, count);
    }
#else
    (void)isa;
#endif
    return ssm_vec_dot_scalar(left, right, count);
}

static void ssm_vec_axpy(SsmIsa isa, double *destination, const double *source,
                         double weight, size_t count)
{
#if WUBU_BALL_SSM_X86 && (defined(__GNUC__) || defined(__clang__))
    if (isa == SSM_ISA_AVX512 && count >= 8u) {
        ssm_vec_axpy_avx512(destination, source, weight, count);
        return;
    }
    if (isa == SSM_ISA_AVX2 && count >= 4u) {
        ssm_vec_axpy_avx2(destination, source, weight, count);
        return;
    }
#else
    (void)isa;
#endif
    ssm_vec_axpy_scalar(destination, source, weight, count);
}

/* In-place Hillis-Steele associative composition for a packed token block.
 * Each row is an affine transform (a, u): s' = a*s + u.  Descending token
 * order allows the tree to update in place without the previous-level copy
 * used by the scalar baseline. */
static void ssm_scan_block_packed_scalar(double *scan_a, double *scan_u,
                                         size_t block, size_t stride)
{
    for (size_t step = 1u; step < block; step <<= 1u) {
        for (size_t token = block; token > step; token--) {
            size_t current = (token - 1u) * stride;
            size_t prior = (token - 1u - step) * stride;
            for (size_t index = 0u; index < stride; index++) {
                double coefficient = scan_a[current + index];
                scan_u[current + index] = scan_u[current + index] +
                    coefficient * scan_u[prior + index];
                scan_a[current + index] =
                    coefficient * scan_a[prior + index];
            }
        }
    }
}

#if WUBU_BALL_SSM_X86 && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx2,fma")))
static void ssm_scan_block_packed_avx2(double *scan_a, double *scan_u,
                                       size_t block, size_t stride)
{
    for (size_t step = 1u; step < block; step <<= 1u) {
        for (size_t token = block; token > step; token--) {
            size_t current = (token - 1u) * stride;
            size_t prior = (token - 1u - step) * stride;
            size_t index = 0u;
            for (; index + 4u <= stride; index += 4u) {
                __m256d coefficient =
                    _mm256_loadu_pd(scan_a + current + index);
                __m256d prior_a = _mm256_loadu_pd(scan_a + prior + index);
                __m256d value = _mm256_loadu_pd(scan_u + current + index);
                __m256d prior_u = _mm256_loadu_pd(scan_u + prior + index);
                _mm256_storeu_pd(scan_u + current + index,
                                 _mm256_fmadd_pd(coefficient, prior_u,
                                                 value));
                _mm256_storeu_pd(scan_a + current + index,
                                 _mm256_mul_pd(coefficient, prior_a));
            }
            for (; index < stride; index++) {
                double coefficient = scan_a[current + index];
                scan_u[current + index] = scan_u[current + index] +
                    coefficient * scan_u[prior + index];
                scan_a[current + index] =
                    coefficient * scan_a[prior + index];
            }
        }
    }
}

__attribute__((target("avx512f,fma")))
static void ssm_scan_block_packed_avx512(double *scan_a, double *scan_u,
                                         size_t block, size_t stride)
{
    for (size_t step = 1u; step < block; step <<= 1u) {
        for (size_t token = block; token > step; token--) {
            size_t current = (token - 1u) * stride;
            size_t prior = (token - 1u - step) * stride;
            for (size_t index = 0u; index < stride; index += 8u) {
                __m512d coefficient =
                    _mm512_loadu_pd(scan_a + current + index);
                __m512d prior_a = _mm512_loadu_pd(scan_a + prior + index);
                __m512d value = _mm512_loadu_pd(scan_u + current + index);
                __m512d prior_u = _mm512_loadu_pd(scan_u + prior + index);
                _mm512_storeu_pd(scan_u + current + index,
                                 _mm512_fmadd_pd(coefficient, prior_u,
                                                 value));
                _mm512_storeu_pd(scan_a + current + index,
                                 _mm512_mul_pd(coefficient, prior_a));
            }
        }
    }
}
#endif

static void ssm_scan_block_associative(SsmIsa isa, double *scan_a,
                                       double *scan_u, size_t block,
                                       size_t stride)
{
#if WUBU_BALL_SSM_X86 && (defined(__GNUC__) || defined(__clang__))
    if (block > 1u && isa == SSM_ISA_AVX512) {
        ssm_scan_block_packed_avx512(scan_a, scan_u, block, stride);
        return;
    }
    if (block > 1u && isa == SSM_ISA_AVX2) {
        ssm_scan_block_packed_avx2(scan_a, scan_u, block, stride);
        return;
    }
#else
    (void)isa;
#endif
    ssm_scan_block_packed_scalar(scan_a, scan_u, block, stride);
}

/* Packed chunk-prefix recurrence with an explicit carry vector.  This is the
 * semigroup product of each chunk's affine transform with the incoming
 * carry; its memory traffic is linear in chunk_size instead of the
 * O(chunk_size * log(chunk_size)) tree used by the associative oracle. */
static void ssm_scan_block_sequential_scalar(double *scan_a, double *scan_u,
                                             double *carry, size_t block,
                                             size_t stride)
{
    for (size_t token = 0; token < block; token++) {
        size_t offset = token * stride;
        for (size_t index = 0u; index < stride; index++) {
            double next = scan_a[offset + index] * carry[index] +
                          scan_u[offset + index];
            carry[index] = next;
            scan_u[offset + index] = next;
        }
    }
}

#if WUBU_BALL_SSM_X86 && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx2,fma")))
static void ssm_scan_block_sequential_avx2(double *scan_a, double *scan_u,
                                           double *carry, size_t block,
                                           size_t stride)
{
    for (size_t token = 0; token < block; token++) {
        size_t offset = token * stride;
        size_t index = 0u;
        for (; index + 4u <= stride; index += 4u) {
            __m256d a = _mm256_loadu_pd(scan_a + offset + index);
            __m256d u = _mm256_loadu_pd(scan_u + offset + index);
            __m256d previous = _mm256_loadu_pd(carry + index);
            __m256d next = _mm256_fmadd_pd(a, previous, u);
            _mm256_storeu_pd(carry + index, next);
            _mm256_storeu_pd(scan_u + offset + index, next);
        }
        for (; index < stride; index++) {
            double next = scan_a[offset + index] * carry[index] +
                          scan_u[offset + index];
            carry[index] = next;
            scan_u[offset + index] = next;
        }
    }
}

__attribute__((target("avx512f,fma")))
static void ssm_scan_block_sequential_avx512(double *scan_a, double *scan_u,
                                             double *carry, size_t block,
                                             size_t stride)
{
    for (size_t token = 0; token < block; token++) {
        size_t offset = token * stride;
        for (size_t index = 0u; index < stride; index += 8u) {
            __m512d a = _mm512_loadu_pd(scan_a + offset + index);
            __m512d u = _mm512_loadu_pd(scan_u + offset + index);
            __m512d previous = _mm512_loadu_pd(carry + index);
            __m512d next = _mm512_fmadd_pd(a, previous, u);
            _mm512_storeu_pd(carry + index, next);
            _mm512_storeu_pd(scan_u + offset + index, next);
        }
    }
}
#endif

static void ssm_scan_block_sequential(SsmIsa isa, double *scan_a,
                                      double *scan_u, double *carry,
                                      size_t block, size_t stride)
{
#if WUBU_BALL_SSM_X86 && (defined(__GNUC__) || defined(__clang__))
    if (isa == SSM_ISA_AVX512) {
        ssm_scan_block_sequential_avx512(scan_a, scan_u, carry, block,
                                         stride);
        return;
    }
    if (isa == SSM_ISA_AVX2) {
        ssm_scan_block_sequential_avx2(scan_a, scan_u, carry, block, stride);
        return;
    }
#else
    (void)isa;
#endif
    ssm_scan_block_sequential_scalar(scan_a, scan_u, carry, block, stride);
}

/* Per-token norm clip applied inside the chunked scan so the parallel forward
 * path reproduces the recurrent path exactly once cfg->state_clip fires.  A
 * per-step divisive normalization is not associative, so it has to be
 * replicated at every token instead of only once per chunk. */
static void ssm_scan_block_sequential_clipped(SsmIsa isa,
                                              const WuBuBallSsmCfg *cfg,
                                              double *scan_a, double *scan_u,
                                              double *carry, size_t block,
                                              size_t stride)
{
    for (size_t token = 0; token < block; token++) {
        double *a_row = scan_a + token * stride;
        double *u_row = scan_u + token * stride;
        ssm_scan_block_sequential(isa, a_row, u_row, carry, 1u, stride);
        double norm2 = 0.0;
        for (uint32_t index = 0; index < cfg->dim; index++) {
            norm2 += carry[index] * carry[index];
        }
        double norm = sqrt(norm2);
        if (norm > cfg->state_clip && norm > cfg->eps) {
            double scale = cfg->state_clip / norm;
            for (uint32_t index = 0; index < cfg->dim; index++) {
                carry[index] *= scale;
                u_row[index] *= scale;
            }
        }
    }
}

static void ssm_scan_apply_carry(double *a_row, double *u_row,
                                 const double *carry, size_t stride)
{
    for (size_t index = 0u; index < stride; index++) {
        u_row[index] = u_row[index] + a_row[index] * carry[index];
    }
}

static void ssm_scan_pack_row(double *destination, const double *source,
                              size_t dim, size_t stride)
{
    memcpy(destination, source, dim * sizeof(double));
    for (size_t index = dim; index < stride; index++) destination[index] = 0.0;
}

static size_t ssm_scan_chunk_for(const WuBuBallSsmCfg *cfg, size_t tokens)
{
    size_t chunk = cfg->chunk_size ? (size_t)cfg->chunk_size : tokens;
    if (chunk > tokens) chunk = tokens;
    if (chunk == 0u) chunk = 1u;
    return chunk;
}

static int ssm_scan_scratch_layout(const WuBuBallSsmCfg *cfg, size_t tokens,
                                   size_t *chunk_out, size_t *stride_out,
                                   size_t *doubles_out)
{
    if (!cfg || tokens == 0u) return SSM_ERR_INVALID;
    size_t stride = ssm_padded_dim((size_t)cfg->dim);
    size_t chunk = ssm_scan_chunk_for(cfg, tokens);
    if (stride == 0u) return SSM_ERR_INVALID;
    size_t max_chunk = SIZE_MAX / stride;
    if (max_chunk <= 1u) return SSM_ERR_OVERFLOW;
    max_chunk = (max_chunk - 1u) / 2u;
    if (chunk > max_chunk) return SSM_ERR_OVERFLOW;
    size_t doubles = (2u * chunk + 1u) * stride;
    if (chunk_out) *chunk_out = chunk;
    if (stride_out) *stride_out = stride;
    if (doubles_out) *doubles_out = doubles;
    return SSM_STATUS_OK;
}

/* Config-derived capacity guard.  max_context is the longest sequence the
 * configured model admits; anything longer is a deterministic capacity
 * error rather than a silent truncation or allocation storm. */
static int ssm_capacity_ok(const WuBuBallSsmCfg *cfg, size_t tokens)
{
    if (!cfg || !(cfg->max_context > 0.0)) return 0;
    return (double)tokens <= cfg->max_context;
}

static int ssm_span_within_capacity(const WuBuBallSsmCfg *cfg, size_t tokens,
                                    size_t *count)
{
    if (ssm_checked_span(tokens, (size_t)cfg->dim, count) != 0) return 0;
    return ssm_capacity_ok(cfg, tokens);
}

/* Config-derived tangent norm clamp with a finite guard.  Returns the norm
 * after clamping; a non-finite vector returns -1.0 and is zeroed so callers
 * never propagate NaN/Inf through the recurrence. */
static double ssm_clamp_tangent_norm(const WuBuBallSsmCfg *cfg,
                                     double *tangent, double *zeroed)
{
    double sum = 0.0;
    for (uint32_t index = 0; index < cfg->dim; index++) {
        if (!isfinite(tangent[index])) {
            memset(tangent, 0, (size_t)cfg->dim * sizeof(double));
            if (zeroed) *zeroed = 1.0;
            return -1.0;
        }
        sum += tangent[index] * tangent[index];
    }
    double norm = sqrt(sum);
    if (!isfinite(norm)) {
        memset(tangent, 0, (size_t)cfg->dim * sizeof(double));
        if (zeroed) *zeroed = 1.0;
        return -1.0;
    }
    if (norm > cfg->state_clip && norm > cfg->eps) {
        double scale = cfg->state_clip / norm;
        for (uint32_t index = 0; index < cfg->dim; index++) {
            tangent[index] *= scale;
        }
        norm = cfg->state_clip;
    }
    if (zeroed) *zeroed = 0.0;
    return norm;
}

static uint64_t ssm_random_next(uint64_t *state)
{
    uint64_t value = *state;
    value ^= value >> 12;
    value ^= value << 25;
    value ^= value >> 27;
    *state = value;
    return value * 2685821657736338717ULL;
}

static double ssm_random_signed(uint64_t *state)
{
    uint64_t bits = ssm_random_next(state) >> 11;
    double unit = (double)bits * (1.0 / 9007199254740992.0);
    return unit * 2.0 - 1.0;
}

static int ssm_params_valid(const WuBuBallSsmParams *params)
{
    return params &&
           params->contraction_w && params->contraction_b &&
           params->decay_w && params->decay_b &&
           params->gate_w && params->gate_b &&
           params->in_w && params->in_b;
}

static int ssm_params_finite(const WuBuBallSsmParams *params, uint32_t dim)
{
    return ssm_params_valid(params) &&
           ssm_finite_array(params->contraction_w, dim) &&
           ssm_finite_array(params->contraction_b, dim) &&
           ssm_finite_array(params->decay_w, dim) &&
           ssm_finite_array(params->decay_b, dim) &&
           ssm_finite_array(params->gate_w, dim) &&
           ssm_finite_array(params->gate_b, dim) &&
           ssm_finite_array(params->in_w, dim) &&
           ssm_finite_array(params->in_b, dim);
}

void wubu_ball_ssm_default_cfg(WuBuBallSsmCfg *cfg, uint32_t dim)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->dim = dim;
    cfg->chunk_size = 32u;
    cfg->curvature = 1.0;
    cfg->curvature_min = 0.25;
    cfg->curvature_max = 2.0;
    cfg->max_norm_ratio = 0.85;
    cfg->eps = 1e-12;
    cfg->contraction_min = 0.25;
    cfg->contraction_max = 0.98;
    cfg->decay_min = 0.25;
    cfg->decay_max = 0.99;
    cfg->state_clip = 16.0;
    cfg->output_gain = 1.0;
    cfg->tangent_scale = 1.0;
    cfg->param_init_scale = 0.1;
    cfg->param_init_bias = 0.0;
    cfg->delta_rate = 0.5;
    cfg->householder_gate = 2.0;
    cfg->attention_window = 8u;
    cfg->attention_mix = 0.25;
    cfg->attention_temperature = 1.0;
    cfg->attention_sink = 0.1;
    cfg->rope_base = 10000.0;
    cfg->ntk_scale = 1.0;
    cfg->yarn_extrapolation = 1.0;
    cfg->yarn_beta_fast = 32.0;
    cfg->yarn_beta_slow = 1.0;
    cfg->train_context = 4096.0;
    cfg->max_context = 1048576.0;
}

int wubu_ball_ssm_cfg_validate(const WuBuBallSsmCfg *cfg)
{
    if (!cfg || cfg->dim == 0u) return -1;
    if (!(cfg->curvature > 0.0) || !(cfg->curvature_min > 0.0) ||
        !(cfg->curvature_max > 0.0)) return -1;
    if (!(cfg->curvature_min <= cfg->curvature_max)) return -1;
    if (!(cfg->max_norm_ratio > 0.0 && cfg->max_norm_ratio < 1.0)) return -1;
    if (!(cfg->eps > 0.0) || !(cfg->state_clip > 0.0)) return -1;
    if (!(cfg->contraction_min >= 0.0 && cfg->contraction_max <= 1.0) ||
        !(cfg->contraction_min <= cfg->contraction_max)) return -1;
    if (!(cfg->decay_min >= 0.0 && cfg->decay_max <= 1.0) ||
        !(cfg->decay_min <= cfg->decay_max)) return -1;
    if (!(cfg->output_gain > 0.0) || !(cfg->tangent_scale > 0.0)) return -1;
    if (!(cfg->param_init_scale >= 0.0) ||
        !isfinite(cfg->param_init_bias)) return -1;
    if (!(cfg->delta_rate >= 0.0 && cfg->delta_rate <= 1.0)) return -1;
    if (!(cfg->householder_gate >= 0.0 && cfg->householder_gate <= 2.0)) {
        return -1;
    }
    if (!(cfg->attention_window > 0u)) return -1;
    if (!(cfg->attention_mix >= 0.0 && cfg->attention_mix <= 1.0)) return -1;
    if (!(cfg->attention_temperature > 0.0) ||
        !(cfg->attention_sink >= 0.0)) return -1;
    if (!(cfg->rope_base > 1.0) || !(cfg->ntk_scale > 0.0)) return -1;
    if (!(cfg->yarn_extrapolation >= 0.0 &&
          cfg->yarn_extrapolation <= 1.0)) return -1;
    if (!(cfg->yarn_beta_slow >= 0.0 &&
          cfg->yarn_beta_fast >= cfg->yarn_beta_slow)) return -1;
    if (!(cfg->train_context > 0.0) ||
        !(cfg->max_context >= cfg->train_context)) return -1;
    return 0;
}

int wubu_ball_ssm_params_init(const WuBuBallSsmCfg *cfg,
                              WuBuBallSsmParamSet *set, uint64_t seed)
{
    if (!cfg || !set || wubu_ball_ssm_cfg_validate(cfg) != 0) return -1;
    memset(set, 0, sizeof(*set));
    size_t count = (size_t)cfg->dim;
    double **targets[8] = {
        &set->contraction_w, &set->contraction_b,
        &set->decay_w, &set->decay_b,
        &set->gate_w, &set->gate_b,
        &set->in_w, &set->in_b
    };
    for (size_t item = 0; item < 8u; item++) {
        *targets[item] = (double *)calloc(count, sizeof(double));
        if (!*targets[item]) {
            wubu_ball_ssm_params_free(set);
            return -1;
        }
    }

    uint64_t state = seed ? seed : 1u;
    for (size_t item = 0; item < 8u; item++) {
        for (size_t index = 0; index < count; index++) {
            double value = ssm_random_signed(&state) * cfg->param_init_scale;
            if ((item & 1u) != 0u) value += cfg->param_init_bias;
            (*targets[item])[index] = value;
        }
    }
    return 0;
}

void wubu_ball_ssm_params_free(WuBuBallSsmParamSet *set)
{
    if (!set) return;
    free(set->contraction_w);
    free(set->contraction_b);
    free(set->decay_w);
    free(set->decay_b);
    free(set->gate_w);
    free(set->gate_b);
    free(set->in_w);
    free(set->in_b);
    memset(set, 0, sizeof(*set));
}

WuBuBallSsmParams wubu_ball_ssm_params_view(const WuBuBallSsmParamSet *set)
{
    WuBuBallSsmParams view;
    memset(&view, 0, sizeof(view));
    if (!set) return view;
    view.contraction_w = set->contraction_w;
    view.contraction_b = set->contraction_b;
    view.decay_w = set->decay_w;
    view.decay_b = set->decay_b;
    view.gate_w = set->gate_w;
    view.gate_b = set->gate_b;
    view.in_w = set->in_w;
    view.in_b = set->in_b;
    return view;
}

double wubu_ball_ssm_curvature_phase(const WuBuBallSsmCfg *cfg, double phase)
{
    if (!cfg || wubu_ball_ssm_cfg_validate(cfg) != 0) return 0.0;
    double smooth = ssm_smoothstep(0.0, 1.0, phase);
    return cfg->curvature_min +
           (cfg->curvature_max - cfg->curvature_min) * smooth;
}

int wubu_ball_ssm_exp0(const WuBuBallSsmCfg *cfg,
                       const double *tangent, double *ball)
{
    if (!cfg || !tangent || !ball ||
        wubu_ball_ssm_cfg_validate(cfg) != 0 ||
        !ssm_finite_array(tangent, cfg->dim)) return -1;
    double root = sqrt(cfg->curvature);
    double norm = ssm_norm(tangent, cfg->dim);
    if (norm <= cfg->eps) {
        for (uint32_t index = 0; index < cfg->dim; index++) ball[index] = 0.0;
        return 0;
    }
    double factor = tanh(0.5 * root * norm) / (root * norm);
    for (uint32_t index = 0; index < cfg->dim; index++) {
        ball[index] = tangent[index] * factor;
    }
    return wubu_ball_ssm_clamp(cfg, ball);
}

int wubu_ball_ssm_log0(const WuBuBallSsmCfg *cfg,
                       const double *ball, double *tangent)
{
    if (!cfg || !ball || !tangent ||
        wubu_ball_ssm_cfg_validate(cfg) != 0 ||
        !ssm_finite_array(ball, cfg->dim)) return -1;
    double root = sqrt(cfg->curvature);
    double norm = ssm_norm(ball, cfg->dim);
    if (norm <= cfg->eps) {
        for (uint32_t index = 0; index < cfg->dim; index++) tangent[index] = 0.0;
        return 0;
    }
    double scaled = root * norm;
    if (scaled >= 1.0) return -1;
    double factor = 2.0 * atanh(scaled) / (root * norm);
    for (uint32_t index = 0; index < cfg->dim; index++) {
        tangent[index] = ball[index] * factor;
    }
    return 0;
}

int wubu_ball_ssm_clamp(const WuBuBallSsmCfg *cfg, double *ball)
{
    if (!cfg || !ball ||
        wubu_ball_ssm_cfg_validate(cfg) != 0 ||
        !ssm_finite_array(ball, cfg->dim)) return -1;
    double root = sqrt(cfg->curvature);
    double norm = ssm_norm(ball, cfg->dim);
    if (!(norm > cfg->eps)) return 0;
    double allowed = cfg->max_norm_ratio / root;
    if (norm <= allowed) return 0;
    double scale = allowed / norm;
    for (uint32_t index = 0; index < cfg->dim; index++) ball[index] *= scale;
    return 0;
}

double wubu_ball_ssm_distance(const WuBuBallSsmCfg *cfg,
                              const double *left, const double *right)
{
    if (!cfg || !left || !right ||
        wubu_ball_ssm_cfg_validate(cfg) != 0 ||
        !ssm_finite_array(left, cfg->dim) ||
        !ssm_finite_array(right, cfg->dim)) return -1.0;
    double difference = 0.0;
    double left_norm = 0.0;
    double right_norm = 0.0;
    for (uint32_t index = 0; index < cfg->dim; index++) {
        double delta = left[index] - right[index];
        difference += delta * delta;
        left_norm += left[index] * left[index];
        right_norm += right[index] * right[index];
    }
    double left_inside = 1.0 - cfg->curvature * left_norm;
    double right_inside = 1.0 - cfg->curvature * right_norm;
    if (!(left_inside > cfg->eps) || !(right_inside > cfg->eps)) return -1.0;
    double argument = 1.0 +
        2.0 * cfg->curvature * difference / (left_inside * right_inside);
    if (argument < 1.0) argument = 1.0;
    return acosh(argument) / sqrt(cfg->curvature);
}

int wubu_ball_ssm_mobius_add(const WuBuBallSsmCfg *cfg,
                             const double *left, const double *right,
                             double *out)
{
    if (!cfg || !left || !right || !out ||
        wubu_ball_ssm_cfg_validate(cfg) != 0 ||
        !ssm_finite_array(left, cfg->dim) ||
        !ssm_finite_array(right, cfg->dim)) return -1;
    double *temporary = (double *)calloc((size_t)cfg->dim, sizeof(double));
    if (!temporary) return -1;
    double dot = 0.0;
    double left_norm = 0.0;
    double right_norm = 0.0;
    for (uint32_t index = 0; index < cfg->dim; index++) {
        dot += left[index] * right[index];
        left_norm += left[index] * left[index];
        right_norm += right[index] * right[index];
    }
    double denominator = 1.0 + 2.0 * cfg->curvature * dot +
                         cfg->curvature * cfg->curvature *
                         left_norm * right_norm;
    if (!(denominator > cfg->eps)) {
        free(temporary);
        return -1;
    }
    double left_scale = 1.0 + 2.0 * cfg->curvature * dot +
                        cfg->curvature * right_norm;
    double right_scale = 1.0 - cfg->curvature * left_norm;
    for (uint32_t index = 0; index < cfg->dim; index++) {
        temporary[index] = (left_scale * left[index] +
                            right_scale * right[index]) / denominator;
    }
    int status = wubu_ball_ssm_clamp(cfg, temporary);
    if (status == 0) memcpy(out, temporary, (size_t)cfg->dim * sizeof(double));
    free(temporary);
    return status;
}

double wubu_ball_ssm_clip_tangent(const WuBuBallSsmCfg *cfg, double *tangent)
{
    if (!cfg || !tangent ||
        wubu_ball_ssm_cfg_validate(cfg) != 0 ||
        !ssm_finite_array(tangent, cfg->dim)) return -1.0;
    double norm = ssm_norm(tangent, cfg->dim);
    if (norm <= cfg->state_clip || norm <= cfg->eps) return norm;
    double scale = cfg->state_clip / norm;
    for (uint32_t index = 0; index < cfg->dim; index++) tangent[index] *= scale;
    return cfg->state_clip;
}

/* Assumes cfg, params and x have already passed validation.  Hoisting the
 * O(dim) validation pass out of token loops removes 8*dim redundant checks
 * per token in the recurrent and parallel forward paths. */
static int ssm_affine_core(const WuBuBallSsmCfg *cfg,
                           const WuBuBallSsmParams *params,
                           const double *x, double *a, double *u,
                           double *contraction, double *decay, double *gate)
{
    double contraction_range = cfg->contraction_max - cfg->contraction_min;
    double decay_range = cfg->decay_max - cfg->decay_min;
    for (uint32_t index = 0; index < cfg->dim; index++) {
        double c_pre = params->contraction_w[index] * x[index] +
                       params->contraction_b[index];
        double d_pre = params->decay_w[index] * x[index] +
                       params->decay_b[index];
        double g_pre = params->gate_w[index] * x[index] +
                       params->gate_b[index];
        double drive = params->in_w[index] * x[index] + params->in_b[index];
        if (!isfinite(c_pre) || !isfinite(d_pre) ||
            !isfinite(g_pre) || !isfinite(drive)) return SSM_ERR_NONFINITE;
        double c_value = cfg->contraction_min +
                         contraction_range * ssm_sigmoid(c_pre);
        double d_value = cfg->decay_min +
                         decay_range * ssm_sigmoid(d_pre);
        double g_value = ssm_sigmoid(g_pre);
        double a_value = c_value * d_value;
        double u_value = drive * g_value;
        if (!isfinite(a_value) || !isfinite(u_value)) return SSM_ERR_NONFINITE;
        a[index] = a_value;
        u[index] = u_value;
        if (contraction) contraction[index] = c_value;
        if (decay) decay[index] = d_value;
        if (gate) gate[index] = g_value;
    }
    return SSM_STATUS_OK;
}

int wubu_ball_ssm_affine_coefficients(const WuBuBallSsmCfg *cfg,
                                      const WuBuBallSsmParams *params,
                                      const double *x,
                                      double *a, double *u,
                                      double *contraction, double *decay,
                                      double *gate)
{
    if (!cfg || !a || !u ||
        wubu_ball_ssm_cfg_validate(cfg) != 0 ||
        !ssm_params_finite(params, cfg->dim) ||
        !ssm_finite_array(x, cfg->dim)) return -1;
    return ssm_affine_core(cfg, params, x, a, u, contraction, decay, gate);
}

int wubu_ball_ssm_state_init(WuBuBallSsmState *state,
                             const WuBuBallSsmCfg *cfg)
{
    if (!state || !cfg || wubu_ball_ssm_cfg_validate(cfg) != 0) return -1;
    memset(state, 0, sizeof(*state));
    state->tangent = (double *)calloc((size_t)cfg->dim, sizeof(double));
    if (!state->tangent) return -1;
    state->dim = cfg->dim;
    return 0;
}

void wubu_ball_ssm_state_reset(WuBuBallSsmState *state,
                               const WuBuBallSsmCfg *cfg)
{
    if (!state || !cfg || !state->tangent) return;
    if (state->dim != cfg->dim) return;
    memset(state->tangent, 0, (size_t)cfg->dim * sizeof(double));
    state->norm = 0.0;
    state->steps = 0u;
    state->position = 0u;
}

void wubu_ball_ssm_state_free(WuBuBallSsmState *state)
{
    if (!state) return;
    free(state->tangent);
    memset(state, 0, sizeof(*state));
}

size_t wubu_ball_ssm_state_bytes(const WuBuBallSsmCfg *cfg)
{
    if (!cfg || wubu_ball_ssm_cfg_validate(cfg) != 0) return 0u;
    size_t dim = (size_t)cfg->dim;
    size_t bytes = dim * sizeof(double);
    if (dim != 0u && bytes / sizeof(double) != dim) return 0u;
    if (bytes > SIZE_MAX - sizeof(WuBuBallSsmState)) return 0u;
    return sizeof(WuBuBallSsmState) + bytes;
}

/* ---- Compact state encodings for edge deployment ----------------------- */

static uint16_t ssm_f64_to_f16(double value)
{
    if (isnan(value)) return 0x7e00u;
    uint16_t sign = signbit(value) ? 0x8000u : 0u;
    double magnitude = fabs(value);
    if (isinf(magnitude)) return (uint16_t)(sign | 0x7c00u);
    if (magnitude == 0.0) return sign;
    if (magnitude > 65504.0) return (uint16_t)(sign | 0x7c00u);
    if (magnitude < 5.9604644775390625e-8) return sign;
    if (magnitude < 6.103515625e-5) {
        long quantized = lrint(magnitude * 16777216.0);
        if (quantized <= 0) return sign;
        if (quantized >= 1024) return (uint16_t)(sign | 0x0400u);
        return (uint16_t)(sign | (uint16_t)quantized);
    }
    int exponent = 0;
    double mantissa = frexp(magnitude, &exponent);
    mantissa *= 2.0;
    exponent -= 1;
    long quantized = lrint((mantissa - 1.0) * 1024.0);
    if (quantized >= 1024) {
        quantized = 0;
        exponent += 1;
    }
    if (exponent > 15) return (uint16_t)(sign | 0x7c00u);
    return (uint16_t)(sign | (uint16_t)((exponent + 15) << 10) |
                      (uint16_t)quantized);
}

static double ssm_f16_to_f64(uint16_t bits)
{
    uint16_t sign = (uint16_t)((bits >> 15) & 1u);
    uint16_t exponent = (uint16_t)((bits >> 10) & 0x1fu);
    uint16_t mantissa = (uint16_t)(bits & 0x3ffu);
    if (exponent == 0x1fu) {
        return mantissa ? NAN : (sign ? -INFINITY : INFINITY);
    }
    double value;
    if (exponent == 0u) {
        value = ldexp((double)mantissa, -24);
    } else {
        value = ldexp((double)(1024u + mantissa), (int)exponent - 25);
    }
    return sign ? -value : value;
}

size_t wubu_ball_ssm_state_bytes_fp16(const WuBuBallSsmCfg *cfg)
{
    if (!cfg || wubu_ball_ssm_cfg_validate(cfg) != 0) return 0u;
    size_t dim = (size_t)cfg->dim;
    if (dim > (SIZE_MAX - sizeof(WuBuBallSsmState)) / sizeof(uint16_t)) {
        return 0u;
    }
    return sizeof(WuBuBallSsmState) + dim * sizeof(uint16_t);
}

int wubu_ball_ssm_state_encode_fp16(const WuBuBallSsmCfg *cfg,
                                    const double *state, uint16_t *out)
{
    if (!cfg || !state || !out ||
        wubu_ball_ssm_cfg_validate(cfg) != 0 ||
        !ssm_finite_array(state, cfg->dim)) return SSM_ERR_INVALID;
    for (uint32_t index = 0; index < cfg->dim; index++) {
        out[index] = ssm_f64_to_f16(state[index]);
    }
    return SSM_STATUS_OK;
}

int wubu_ball_ssm_state_decode_fp16(const WuBuBallSsmCfg *cfg,
                                    const uint16_t *in, double *state)
{
    if (!cfg || !in || !state ||
        wubu_ball_ssm_cfg_validate(cfg) != 0) return SSM_ERR_INVALID;
    for (uint32_t index = 0; index < cfg->dim; index++) {
        state[index] = ssm_f16_to_f64(in[index]);
    }
    return SSM_STATUS_OK;
}

size_t wubu_ball_ssm_tensor_int8_bytes(size_t rows, size_t cols)
{
    if (rows == 0u || cols == 0u) return 0u;
    if (rows > SIZE_MAX / cols) return 0u;
    size_t count = rows * cols;
    if (rows > SIZE_MAX - count) return 0u;
    if (count > SIZE_MAX - rows * sizeof(double)) return 0u;
    return rows * sizeof(double) + count;
}

int wubu_ball_ssm_tensor_int8_encode(const double *values, size_t rows,
                                     size_t cols, int8_t *out,
                                     double *scales)
{
    if (!values || !out || !scales || rows == 0u || cols == 0u) {
        return SSM_ERR_INVALID;
    }
    if (rows > SIZE_MAX / cols) return SSM_ERR_OVERFLOW;
    for (size_t row = 0; row < rows; row++) {
        const double *source = values + row * cols;
        double maximum = 0.0;
        for (size_t col = 0; col < cols; col++) {
            if (!isfinite(source[col])) return SSM_ERR_NONFINITE;
            double magnitude = fabs(source[col]);
            if (magnitude > maximum) maximum = magnitude;
        }
        double scale = maximum > 0.0 ? maximum / 127.0 : 1.0;
        scales[row] = scale;
        for (size_t col = 0; col < cols; col++) {
            long quantized = lrint(source[col] / scale);
            if (quantized > 127) quantized = 127;
            if (quantized < -127) quantized = -127;
            out[row * cols + col] = (int8_t)quantized;
        }
    }
    return SSM_STATUS_OK;
}

int wubu_ball_ssm_tensor_int8_decode(const int8_t *in, size_t rows,
                                     size_t cols, const double *scales,
                                     double *out)
{
    if (!in || !scales || !out || rows == 0u || cols == 0u) {
        return SSM_ERR_INVALID;
    }
    if (rows > SIZE_MAX / cols) return SSM_ERR_OVERFLOW;
    for (size_t row = 0; row < rows; row++) {
        double scale = scales[row];
        if (!isfinite(scale) || !(scale > 0.0)) return SSM_ERR_NONFINITE;
        for (size_t col = 0; col < cols; col++) {
            out[row * cols + col] = (double)in[row * cols + col] * scale;
        }
    }
    return SSM_STATUS_OK;
}

static int ssm_exp0_scaled_at_curv(const WuBuBallSsmCfg *cfg,
                                   const double *tangent, double tangent_norm,
                                   double scale, double curvature, double *ball)
{
    double root = sqrt(curvature);
    double scaled_norm = tangent_norm * fabs(scale);
    if (scaled_norm <= cfg->eps) {
        for (uint32_t index = 0; index < cfg->dim; index++) ball[index] = 0.0;
        return SSM_STATUS_OK;
    }
    double factor = scale * tanh(0.5 * root * scaled_norm) /
                    (root * scaled_norm);
    double ball_norm2 = 0.0;
    for (uint32_t index = 0; index < cfg->dim; index++) {
        double value = tangent[index] * factor;
        ball[index] = value;
        ball_norm2 += value * value;
    }
    double ball_norm = sqrt(ball_norm2);
    double allowed = cfg->max_norm_ratio / root;
    if (ball_norm > cfg->eps && ball_norm > allowed) {
        double rescale = allowed / ball_norm;
        for (uint32_t index = 0; index < cfg->dim; index++) {
            ball[index] *= rescale;
        }
    }
    if (!ssm_finite_array(ball, cfg->dim)) return SSM_ERR_NONFINITE;
    return SSM_STATUS_OK;
}

static int ssm_exp0_scaled_core(const WuBuBallSsmCfg *cfg,
                                const double *tangent, double tangent_norm,
                                double scale, double *ball)
{
    return ssm_exp0_scaled_at_curv(cfg, tangent, tangent_norm, scale,
                                   cfg->curvature, ball);
}

/* Assumes cfg, params, state and x have already passed validation. */
static int ssm_step_core(const WuBuBallSsmCfg *cfg,
                         const WuBuBallSsmParams *params,
                         WuBuBallSsmState *state,
                         const double *x, double *out_ball)
{
    double contraction_range = cfg->contraction_max - cfg->contraction_min;
    double decay_range = cfg->decay_max - cfg->decay_min;
    double norm_sum = 0.0;
    for (uint32_t index = 0; index < cfg->dim; index++) {
        double c_pre = params->contraction_w[index] * x[index] +
                       params->contraction_b[index];
        double d_pre = params->decay_w[index] * x[index] +
                       params->decay_b[index];
        double g_pre = params->gate_w[index] * x[index] +
                       params->gate_b[index];
        double drive = params->in_w[index] * x[index] + params->in_b[index];
        if (!isfinite(c_pre) || !isfinite(d_pre) ||
            !isfinite(g_pre) || !isfinite(drive)) {
            memset(state->tangent, 0, (size_t)cfg->dim * sizeof(double));
            state->norm = 0.0;
            return SSM_ERR_NONFINITE;
        }
        double contraction = cfg->contraction_min +
                             contraction_range * ssm_sigmoid(c_pre);
        double decay = cfg->decay_min +
                       decay_range * ssm_sigmoid(d_pre);
        double gate = ssm_sigmoid(g_pre);
        double previous = state->tangent[index];
        double next = contraction * decay * previous + drive * gate;
        if (!isfinite(next)) {
            memset(state->tangent, 0, (size_t)cfg->dim * sizeof(double));
            state->norm = 0.0;
            return SSM_ERR_NONFINITE;
        }
        state->tangent[index] = next;
        norm_sum += next * next;
    }
    double norm = sqrt(norm_sum);
    if (!isfinite(norm)) {
        memset(state->tangent, 0, (size_t)cfg->dim * sizeof(double));
        state->norm = 0.0;
        return SSM_ERR_NONFINITE;
    }
    if (norm > cfg->state_clip && norm > cfg->eps) {
        double scale = cfg->state_clip / norm;
        for (uint32_t index = 0; index < cfg->dim; index++) {
            state->tangent[index] *= scale;
        }
        norm = cfg->state_clip;
    }
    state->norm = norm;
    state->steps++;
    state->position++;
    if (out_ball) {
        int status = ssm_exp0_scaled_core(cfg, state->tangent, norm,
                                          cfg->tangent_scale, out_ball);
        if (status == 0) {
            for (uint32_t index = 0; index < cfg->dim; index++) {
                out_ball[index] *= cfg->output_gain;
            }
            if (!ssm_finite_array(out_ball, cfg->dim)) {
                return SSM_ERR_NONFINITE;
            }
        }
        return status;
    }
    return SSM_STATUS_OK;
}

int wubu_ball_ssm_step(const WuBuBallSsmCfg *cfg,
                       const WuBuBallSsmParams *params,
                       WuBuBallSsmState *state,
                       const double *x, double *out_ball)
{
    if (!cfg || !state || !state->tangent || !x ||
        state->dim != cfg->dim ||
        wubu_ball_ssm_cfg_validate(cfg) != 0 ||
        !ssm_params_finite(params, cfg->dim) ||
        !ssm_finite_array(x, cfg->dim)) return SSM_ERR_INVALID;
    return ssm_step_core(cfg, params, state, x, out_ball);
}

int wubu_ball_ssm_forward_recurrent(const WuBuBallSsmCfg *cfg,
                                    const WuBuBallSsmParams *params,
                                    const double *x, size_t tokens,
                                    WuBuBallSsmState *state,
                                    double *out)
{
    if (!cfg || !params || !x || !out || !state ||
        tokens == 0u || !state->tangent ||
        state->dim != cfg->dim ||
        wubu_ball_ssm_cfg_validate(cfg) != 0) return SSM_ERR_INVALID;
    size_t span = 0u;
    if (!ssm_span_within_capacity(cfg, tokens, &span)) {
        return SSM_ERR_OVERFLOW;
    }
    if (!ssm_params_finite(params, cfg->dim) ||
        !ssm_finite_array(x, span)) return SSM_ERR_INVALID;
    size_t dim = (size_t)cfg->dim;
    for (size_t token = 0; token < tokens; token++) {
        int status = ssm_step_core(cfg, params, state, x + token * dim,
                                   out + token * dim);
        if (status != 0) return status;
    }
    return SSM_STATUS_OK;
}

/* Exact sequential recurrence used as an independent oracle in the
 * in-file differential self-tests. */
static int ssm_scan_block(const WuBuBallSsmCfg *cfg,
                          const double *a, const double *u,
                          size_t tokens, const double *initial_tangent,
                          double *sequence_tangent, double *final_tangent)
{
    if (!cfg || !a || !u || tokens == 0u) return SSM_ERR_INVALID;
    size_t dim = (size_t)cfg->dim;
    double *carry = (double *)calloc(dim, sizeof(double));
    if (!carry) return SSM_ERR_OVERFLOW;
    if (initial_tangent) memcpy(carry, initial_tangent, dim * sizeof(double));
    for (size_t token = 0; token < tokens; token++) {
        for (size_t index = 0; index < dim; index++) {
            size_t offset = token * dim + index;
            double next = a[offset] * carry[index] + u[offset];
            if (!isfinite(next)) {
                free(carry);
                return SSM_ERR_NONFINITE;
            }
            carry[index] = next;
            if (sequence_tangent) sequence_tangent[offset] = next;
        }
    }
    if (final_tangent) memcpy(final_tangent, carry, dim * sizeof(double));
    free(carry);
    return SSM_STATUS_OK;
}

size_t wubu_ball_ssm_scan_scratch_bytes(const WuBuBallSsmCfg *cfg,
                                        size_t tokens)
{
    if (!cfg || wubu_ball_ssm_cfg_validate(cfg) != 0) return 0u;
    if (!ssm_capacity_ok(cfg, tokens)) return 0u;
    size_t required = 0u;
    if (ssm_scan_scratch_layout(cfg, tokens, NULL, NULL, &required) != 0) {
        return 0u;
    }
    if (required > SIZE_MAX / sizeof(double)) return 0u;
    size_t bytes = required * sizeof(double);
    size_t alignment = SSM_TILE_BYTES;
    if (bytes > SIZE_MAX - (alignment - 1u)) return 0u;
    return (bytes + alignment - 1u) & ~(alignment - 1u);
}

static int ssm_scan_run_impl(SsmIsa isa, const WuBuBallSsmCfg *cfg,
                             const double *a, const double *u, size_t tokens,
                             const double *initial_tangent,
                             double *sequence_tangent, double *final_tangent,
                             double *workspace, size_t workspace_doubles,
                             int associative)
{
    size_t dim = (size_t)cfg->dim;
    size_t chunk = 0u;
    size_t stride = 0u;
    size_t required = 0u;
    int layout = ssm_scan_scratch_layout(cfg, tokens, &chunk, &stride,
                                          &required);
    if (layout != 0) return layout;
    if (!workspace || workspace_doubles < required) return SSM_ERR_OVERFLOW;
    double *scan_a = workspace;
    double *scan_u = scan_a + chunk * stride;
    double *carry = scan_u + chunk * stride;
    memset(carry, 0, stride * sizeof(double));
    if (initial_tangent) memcpy(carry, initial_tangent, dim * sizeof(double));
    for (size_t start = 0; start < tokens; start += chunk) {
        size_t block = tokens - start;
        if (block > chunk) block = chunk;
        for (size_t token = 0; token < block; token++) {
            ssm_scan_pack_row(scan_a + token * stride,
                              a + (start + token) * dim, dim, stride);
            ssm_scan_pack_row(scan_u + token * stride,
                              u + (start + token) * dim, dim, stride);
        }
        if (associative) {
            ssm_scan_apply_carry(scan_a, scan_u, carry, stride);
            ssm_scan_block_associative(isa, scan_a, scan_u, block, stride);
            memcpy(carry, scan_u + (block - 1u) * stride,
                   stride * sizeof(double));
        } else {
            ssm_scan_block_sequential(isa, scan_a, scan_u, carry, block,
                                      stride);
        }
        if (sequence_tangent) {
            for (size_t token = 0; token < block; token++) {
                memcpy(sequence_tangent + (start + token) * dim,
                       scan_u + token * stride, dim * sizeof(double));
            }
        }
    }
    if (final_tangent) memcpy(final_tangent, carry, dim * sizeof(double));
    return SSM_STATUS_OK;
}

static int ssm_scan_run(SsmIsa isa, const WuBuBallSsmCfg *cfg,
                        const double *a, const double *u, size_t tokens,
                        const double *initial_tangent,
                        double *sequence_tangent, double *final_tangent,
                        double *workspace, size_t workspace_doubles)
{
    return ssm_scan_run_impl(isa, cfg, a, u, tokens, initial_tangent,
                             sequence_tangent, final_tangent, workspace,
                             workspace_doubles, 0);
}

/* Caller-owned scratch variant.  Passing a NULL scratch makes the function
 * allocate and release one bounded 64-byte-aligned arena internally. */
int wubu_ball_ssm_parallel_scan_scratch(const WuBuBallSsmCfg *cfg,
                                        const double *a, const double *u,
                                        size_t tokens,
                                        const double *initial_tangent,
                                        double *sequence_tangent,
                                        double *final_tangent,
                                        double *scratch,
                                        size_t scratch_doubles)
{
    if (!cfg || !a || !u || tokens == 0u ||
        wubu_ball_ssm_cfg_validate(cfg) != 0) return SSM_ERR_INVALID;
    size_t span = 0u;
    if (!ssm_span_within_capacity(cfg, tokens, &span)) {
        return SSM_ERR_OVERFLOW;
    }
    if (!ssm_finite_array(a, span) || !ssm_finite_array(u, span)) {
        return SSM_ERR_INVALID;
    }
    if (initial_tangent &&
        !ssm_finite_array(initial_tangent, cfg->dim)) return SSM_ERR_INVALID;
    size_t chunk = 0u;
    size_t stride = 0u;
    size_t required = 0u;
    int layout = ssm_scan_scratch_layout(cfg, tokens, &chunk, &stride,
                                          &required);
    if (layout != 0) return layout;
    (void)chunk;
    (void)stride;
    if (scratch) {
        if (scratch_doubles < required) return SSM_ERR_OVERFLOW;
        SsmIsa isa = (SsmIsa)ssm_isa_select();
        return ssm_scan_run(isa, cfg, a, u, tokens, initial_tangent,
                            sequence_tangent, final_tangent, scratch,
                            scratch_doubles);
    }
    double *arena = NULL;
    int status = ssm_aligned_alloc_doubles(required, &arena);
    if (status != 0) return status;
    SsmIsa isa = (SsmIsa)ssm_isa_select();
    status = ssm_scan_run(isa, cfg, a, u, tokens, initial_tangent,
                          sequence_tangent, final_tangent, arena, required);
    free(arena);
    return status;
}

int wubu_ball_ssm_parallel_scan(const WuBuBallSsmCfg *cfg,
                                const double *a, const double *u,
                                size_t tokens, const double *initial_tangent,
                                double *sequence_tangent,
                                double *final_tangent)
{
    return wubu_ball_ssm_parallel_scan_scratch(
        cfg, a, u, tokens, initial_tangent, sequence_tangent, final_tangent,
        NULL, 0u);
}

int wubu_ball_ssm_forward_parallel(const WuBuBallSsmCfg *cfg,
                                   const WuBuBallSsmParams *params,
                                   const double *x, size_t tokens,
                                   const double *initial_tangent,
                                   double *out,
                                   double *final_tangent)
{
    if (!cfg || !params || !x || tokens == 0u ||
        wubu_ball_ssm_cfg_validate(cfg) != 0) return SSM_ERR_INVALID;
    size_t span = 0u;
    if (!ssm_span_within_capacity(cfg, tokens, &span)) {
        return SSM_ERR_OVERFLOW;
    }
    if (!ssm_params_finite(params, cfg->dim) ||
        !ssm_finite_array(x, span)) return SSM_ERR_INVALID;
    if (initial_tangent &&
        !ssm_finite_array(initial_tangent, cfg->dim)) return SSM_ERR_INVALID;
    size_t dim = (size_t)cfg->dim;
    size_t chunk = 0u;
    size_t stride = 0u;
    size_t scan_doubles = 0u;
    int layout = ssm_scan_scratch_layout(cfg, tokens, &chunk, &stride,
                                          &scan_doubles);
    if (layout != 0) return layout;
    if (scan_doubles > SIZE_MAX - stride) return SSM_ERR_OVERFLOW;
    double *arena = NULL;
    int status = ssm_aligned_alloc_doubles(scan_doubles + stride, &arena);
    if (status != 0) return status;
    double *scan_a = arena;
    double *scan_u = scan_a + chunk * stride;
    double *carry = scan_u + chunk * stride;
    double *ball = carry + stride;
    memset(carry, 0, stride * sizeof(double));
    if (initial_tangent) memcpy(carry, initial_tangent, dim * sizeof(double));
    SsmIsa isa = (SsmIsa)ssm_isa_select();

    for (size_t start = 0; start < tokens && status == 0; start += chunk) {
        size_t block = tokens - start;
        if (block > chunk) block = chunk;
        for (size_t token = 0; token < block; token++) {
            double *a_row = scan_a + token * stride;
            double *u_row = scan_u + token * stride;
            status = ssm_affine_core(cfg, params, x + (start + token) * dim,
                                     a_row, u_row, NULL, NULL, NULL);
            if (status != 0) break;
            for (size_t index = dim; index < stride; index++) {
                a_row[index] = 0.0;
                u_row[index] = 0.0;
            }
        }
        if (status == 0) {
            ssm_scan_block_sequential_clipped(isa, cfg, scan_a, scan_u,
                                              carry, block, stride);
        }
        if (status == 0 && out) {
            for (size_t token = 0; token < block && status == 0; token++) {
                const double *row = scan_u + token * stride;
                double row_norm = ssm_vec_dot(isa, row, row, dim);
                status = ssm_exp0_scaled_core(cfg, row, sqrt(row_norm),
                                              cfg->tangent_scale, ball);
                if (status == 0) {
                    for (size_t index = 0; index < dim; index++) {
                        ball[index] *= cfg->output_gain;
                    }
                    if (!ssm_finite_array(ball, dim)) {
                        status = SSM_ERR_NONFINITE;
                        break;
                    }
                    memcpy(out + (start + token) * dim, ball,
                           dim * sizeof(double));
                }
            }
        }
    }
    if (status == 0 && final_tangent) {
        if (!ssm_finite_array(carry, dim)) {
            status = SSM_ERR_NONFINITE;
        } else {
            memcpy(final_tangent, carry, dim * sizeof(double));
        }
    }
    free(arena);
    return status;
}

static void ssm_exp0_vjp(const WuBuBallSsmCfg *cfg, const double *tangent,
                         const double *grad_out, double *grad_tangent)
{
    double root = sqrt(cfg->curvature);
    double norm = ssm_norm(tangent, cfg->dim);
    if (norm <= cfg->eps) {
        for (uint32_t index = 0; index < cfg->dim; index++) {
            grad_tangent[index] = 0.5 * grad_out[index];
        }
        return;
    }
    double tangent_scale = 0.5 * root * norm;
    double tanh_value = tanh(tangent_scale);
    double radial = tanh_value / (root * norm);
    double radial_derivative =
        (0.5 * root * (1.0 - tanh_value * tanh_value) * norm - tanh_value) /
        (root * norm * norm);
    double dot = 0.0;
    for (uint32_t index = 0; index < cfg->dim; index++) {
        dot += tangent[index] * grad_out[index];
    }
    double radial_term = radial_derivative * dot / norm;
    for (uint32_t index = 0; index < cfg->dim; index++) {
        grad_tangent[index] = radial * grad_out[index] +
                              radial_term * tangent[index];
    }
}

int wubu_ball_ssm_backward_full(const WuBuBallSsmCfg *cfg,
                                const WuBuBallSsmParams *params,
                                const double *x, size_t tokens,
                                const double *initial_tangent,
                                const double *target, double *grad_x,
                                double *grad_initial_tangent, double *loss_out,
                                WuBuBallSsmGrad *grad_params)
{
    if (!cfg || !params || !x || !target || !grad_x || tokens == 0u ||
        wubu_ball_ssm_cfg_validate(cfg) != 0 ||
        !ssm_params_finite(params, cfg->dim) ||
        !ssm_finite_array(x, tokens * (size_t)cfg->dim) ||
        !ssm_finite_array(target, tokens * (size_t)cfg->dim)) return -1;
    if (initial_tangent &&
        !ssm_finite_array(initial_tangent, cfg->dim)) return -1;
    size_t dim = (size_t)cfg->dim;
    double *history = (double *)calloc((tokens + 1u) * dim, sizeof(double));
    double *grad_h = (double *)calloc(dim, sizeof(double));
    double *grad_previous = (double *)calloc(dim, sizeof(double));
    double *a = (double *)calloc(dim, sizeof(double));
    double *u = (double *)calloc(dim, sizeof(double));
    double *contraction = (double *)calloc(dim, sizeof(double));
    double *decay = (double *)calloc(dim, sizeof(double));
    double *gate = (double *)calloc(dim, sizeof(double));
    double *scaled = (double *)calloc(dim, sizeof(double));
    double *ball = (double *)calloc(dim, sizeof(double));
    double *grad_scaled = (double *)calloc(dim, sizeof(double));
    double *clip_scale = (double *)malloc(tokens * sizeof(double));
    if (!history || !grad_h || !grad_previous || !a || !u ||
        !contraction || !decay || !gate || !scaled || !ball ||
        !grad_scaled || !clip_scale) {
        free(history); free(grad_h); free(grad_previous);
        free(a); free(u); free(contraction); free(decay); free(gate);
        free(scaled); free(ball); free(grad_scaled); free(clip_scale);
        return -1;
    }
    for (size_t token = 0; token < tokens; token++) clip_scale[token] = 1.0;
    if (initial_tangent) memcpy(history, initial_tangent, dim * sizeof(double));

    int status = 0;
    for (size_t token = 0; token < tokens && status == 0; token++) {
        status = wubu_ball_ssm_affine_coefficients(
            cfg, params, x + token * dim, a, u,
            contraction, decay, gate);
        if (status != 0) break;
        double norm2 = 0.0;
        for (size_t index = 0; index < dim; index++) {
            double next = a[index] * history[token * dim + index] + u[index];
            if (!isfinite(next)) {
                status = SSM_ERR_NONFINITE;
                break;
            }
            history[(token + 1u) * dim + index] = next;
            norm2 += next * next;
        }
        if (status != 0) break;
        double norm = sqrt(norm2);
        if (norm > cfg->state_clip && norm > cfg->eps) {
            double scale = cfg->state_clip / norm;
            for (size_t index = 0; index < dim; index++) {
                history[(token + 1u) * dim + index] *= scale;
            }
            clip_scale[token] = scale;
        }
    }

    double loss = 0.0;
    for (size_t token = tokens; status == 0 && token-- > 0u;) {
        for (size_t index = 0; index < dim; index++) {
            scaled[index] = cfg->tangent_scale *
                            history[(token + 1u) * dim + index];
        }
        status = wubu_ball_ssm_exp0(cfg, scaled, ball);
        if (status != 0) break;
        for (size_t index = 0; index < dim; index++) {
            double prediction = ball[index] * cfg->output_gain;
            double difference = prediction - target[token * dim + index];
            loss += 0.5 * difference * difference;
            grad_scaled[index] = difference * cfg->output_gain;
        }
        for (size_t index = 0; index < dim; index++) {
            grad_scaled[index] *= cfg->tangent_scale;
        }
        ssm_exp0_vjp(cfg, scaled, grad_scaled, grad_scaled);
        for (size_t index = 0; index < dim; index++) {
            grad_h[index] += grad_scaled[index];
        }
        if (clip_scale[token] < 1.0) {
            /* Reverse the radial clip h <- (clip/|h|) h applied by the
             * forward step; its VJP is s * (g - (h.g)/|h|^2 * h). */
            const double *clipped = history + (token + 1u) * dim;
            double dot_product = 0.0;
            double squared = 0.0;
            for (size_t index = 0; index < dim; index++) {
                dot_product += clipped[index] * grad_h[index];
                squared += clipped[index] * clipped[index];
            }
            if (squared > 0.0) {
                double projection = dot_product / squared;
                for (size_t index = 0; index < dim; index++) {
                    grad_h[index] = clip_scale[token] *
                        (grad_h[index] - projection * clipped[index]);
                }
            }
        }
        status = wubu_ball_ssm_affine_coefficients(
            cfg, params, x + token * dim, a, u,
            contraction, decay, gate);
        if (status != 0) break;
        double contraction_range = cfg->contraction_max - cfg->contraction_min;
        double decay_range = cfg->decay_max - cfg->decay_min;
        for (size_t index = 0; index < dim; index++) {
            double downstream = grad_h[index];
            double previous = history[token * dim + index];
            double grad_a = downstream * previous;
            double grad_contract = grad_a * decay[index];
            double grad_decay = grad_a * contraction[index];
            double c_pre = params->contraction_w[index] *
                           x[token * dim + index] +
                           params->contraction_b[index];
            double d_pre = params->decay_w[index] *
                           x[token * dim + index] +
                           params->decay_b[index];
            double g_pre = params->gate_w[index] *
                           x[token * dim + index] +
                           params->gate_b[index];
            double c_sigmoid = ssm_sigmoid(c_pre);
            double d_sigmoid = ssm_sigmoid(d_pre);
            double gate_sigmoid = ssm_sigmoid(g_pre);
            double grad_c_pre = grad_contract * contraction_range *
                                c_sigmoid * (1.0 - c_sigmoid);
            double grad_d_pre = grad_decay * decay_range *
                                d_sigmoid * (1.0 - d_sigmoid);
            double grad_drive = downstream * gate[index];
            double grad_gate = downstream *
                               (params->in_w[index] *
                                x[token * dim + index] +
                                params->in_b[index]);
            double grad_g_pre = grad_gate * gate_sigmoid *
                                (1.0 - gate_sigmoid);
            grad_x[token * dim + index] =
                grad_c_pre * params->contraction_w[index] +
                grad_d_pre * params->decay_w[index] +
                grad_g_pre * params->gate_w[index] +
                grad_drive * params->in_w[index];
            if (grad_params) {
                double x_value = x[token * dim + index];
                if (grad_params->contraction_w) grad_params->contraction_w[index] += grad_c_pre * x_value;
                if (grad_params->contraction_b) grad_params->contraction_b[index] += grad_c_pre;
                if (grad_params->decay_w) grad_params->decay_w[index] += grad_d_pre * x_value;
                if (grad_params->decay_b) grad_params->decay_b[index] += grad_d_pre;
                if (grad_params->gate_w) grad_params->gate_w[index] += grad_g_pre * x_value;
                if (grad_params->gate_b) grad_params->gate_b[index] += grad_g_pre;
                if (grad_params->in_w) grad_params->in_w[index] += grad_drive * x_value;
                if (grad_params->in_b) grad_params->in_b[index] += grad_drive;
            }
            grad_previous[index] = a[index] * downstream;
        }
        memcpy(grad_h, grad_previous, dim * sizeof(double));
    }
    if (status == 0) {
        if (grad_initial_tangent) {
            memcpy(grad_initial_tangent, grad_h, dim * sizeof(double));
        }
        if (loss_out) *loss_out = loss;
    }
    free(history); free(grad_h); free(grad_previous);
    free(a); free(u); free(contraction); free(decay); free(gate);
    free(scaled); free(ball); free(grad_scaled); free(clip_scale);
    return status;
}

int wubu_ball_ssm_backward(const WuBuBallSsmCfg *cfg,
                           const WuBuBallSsmParams *params,
                           const double *x, size_t tokens,
                           const double *initial_tangent,
                           const double *target, double *grad_x,
                           double *grad_initial_tangent, double *loss_out)
{
    return wubu_ball_ssm_backward_full(cfg, params, x, tokens, initial_tangent,
                                       target, grad_x, grad_initial_tangent,
                                       loss_out, NULL);
}

/* ---------------- Nested multi-ball Poincare recurrence ---------------- */

int wubu_ball_ssm_golden_invariant_check(const double *curvature,
                                         const double *scale, uint32_t balls)
{
    if (!curvature || !scale || balls == 0u ||
        balls > WUBU_BALL_SSM_MAX_NESTED) {
        return SSM_ERR_INVALID;
    }
    for (uint32_t ball = 0; ball < balls; ball++) {
        if (!(curvature[ball] > 0.0) || !isfinite(curvature[ball]) ||
            !isfinite(scale[ball])) return SSM_ERR_INVALID;
        double err = fabs(curvature[ball] * scale[ball] * scale[ball] - 1.0);
        if (!isfinite(err) || err > 1e-12) return SSM_ERR_INVALID;
    }
    return SSM_STATUS_OK;
}

int wubu_ball_ssm_golden_chain(double base_curvature, uint32_t balls,
                               double *curvature, double *scale)
{
    if (!curvature || balls == 0u || balls > WUBU_BALL_SSM_MAX_NESTED ||
        !(base_curvature > 0.0) || !isfinite(base_curvature)) {
        return SSM_ERR_INVALID;
    }
    double center = 0.5 * (double)(balls - 1u);
    for (uint32_t ball = 0; ball < balls; ball++) {
        double ratio = (balls == 1u)
            ? 1.0 : pow(WUBU_PHI, (double)ball - center);
        double c = base_curvature * ratio;
        if (!(c > 0.0) || !isfinite(c)) return SSM_ERR_INVALID;
        double s = 1.0 / sqrt(c);
        curvature[ball] = c;
        if (scale) scale[ball] = s;
    }
    if (!scale) return SSM_STATUS_OK;
    if (wubu_ball_ssm_golden_invariant_check(curvature, scale, balls) != 0) {
        return SSM_ERR_INVALID;
    }
    return SSM_STATUS_OK;
}

static void ssm_softmax_weights(const double *logits, uint32_t balls,
                                double *weights)
{
    double best = logits[0];
    for (uint32_t ball = 1u; ball < balls; ball++) {
        if (logits[ball] > best) best = logits[ball];
    }
    double total = 0.0;
    for (uint32_t ball = 0; ball < balls; ball++) {
        double value = exp(logits[ball] - best);
        if (!isfinite(value)) value = 0.0;
        weights[ball] = value;
        total += value;
    }
    if (!(total > 0.0) || !isfinite(total)) {
        for (uint32_t ball = 0; ball < balls; ball++) {
            weights[ball] = 1.0 / (double)balls;
        }
        return;
    }
    for (uint32_t ball = 0; ball < balls; ball++) {
        weights[ball] /= total;
    }
}

static int ssm_nested_valid(const WuBuBallSsmCfg *cfg,
                            const WuBuBallSsmNested *nested)
{
    if (!cfg || !nested) return 0;
    if (nested->balls == 0u || nested->balls > WUBU_BALL_SSM_MAX_NESTED) {
        return 0;
    }
    if (!nested->curvature || !nested->gate_logits) return 0;
    for (uint32_t ball = 0; ball < nested->balls; ball++) {
        if (!(nested->curvature[ball] > 0.0) ||
            !isfinite(nested->curvature[ball]) ||
            !isfinite(nested->gate_logits[ball])) {
            return 0;
        }
    }
    return 1;
}

/* d/dc of the Poincare exponential map scale
 * f(c) = tanh(0.5*sqrt(c)*n) / (sqrt(c)*n), with n = |tangent|. */
static double ssm_exp0_curvature_derivative(double curvature, double norm,
                                            double eps)
{
    if (!(norm > eps) || !(curvature > 0.0)) return 0.0;
    double q = sqrt(curvature);
    double s = 0.5 * q * norm;
    double t = tanh(s);
    double sech2 = 1.0 - t * t;
    double denom = q * q * norm * norm;
    if (!(denom > 0.0)) return 0.0;
    double df_dq = (0.5 * q * norm * norm * sech2 - t * norm) / denom;
    return df_dq / (2.0 * q);
}

int wubu_ball_ssm_nested_forward(const WuBuBallSsmCfg *cfg,
                                 const WuBuBallSsmParams *params,
                                 const WuBuBallSsmNested *nested,
                                 const double *x, size_t tokens,
                                 double *out)
{
    if (!cfg || !params || !nested || !x || !out || tokens == 0u ||
        wubu_ball_ssm_cfg_validate(cfg) != 0 ||
        !ssm_nested_valid(cfg, nested)) return SSM_ERR_INVALID;
    size_t span = 0u;
    if (!ssm_span_within_capacity(cfg, tokens, &span)) {
        return SSM_ERR_OVERFLOW;
    }
    if (!ssm_params_finite(params, cfg->dim) ||
        !ssm_finite_array(x, span)) return SSM_ERR_INVALID;
    uint32_t balls = nested->balls;
    if (balls == 1u) {
        WuBuBallSsmCfg single = *cfg;
        single.curvature = nested->curvature[0];
        WuBuBallSsmState state;
        if (wubu_ball_ssm_state_init(&state, &single) != 0) {
            return SSM_ERR_OVERFLOW;
        }
        int status = wubu_ball_ssm_forward_recurrent(&single, params, x, tokens,
                                                     &state, out);
        wubu_ball_ssm_state_free(&state);
        return status;
    }
    size_t dim = (size_t)cfg->dim;
    double weights[WUBU_BALL_SSM_MAX_NESTED];
    ssm_softmax_weights(nested->gate_logits, balls, weights);
    double *tangent = (double *)calloc(dim, sizeof(double));
    double *a = (double *)calloc(dim, sizeof(double));
    double *u = (double *)calloc(dim, sizeof(double));
    double *contraction = (double *)calloc(dim, sizeof(double));
    double *decay = (double *)calloc(dim, sizeof(double));
    double *gate = (double *)calloc(dim, sizeof(double));
    double *ball = (double *)calloc(dim, sizeof(double));
    if (!tangent || !a || !u || !contraction || !decay || !gate || !ball) {
        free(tangent); free(a); free(u); free(contraction);
        free(decay); free(gate); free(ball);
        return SSM_ERR_OVERFLOW;
    }
    int status = SSM_STATUS_OK;
    for (size_t token = 0; token < tokens && status == 0; token++) {
        status = wubu_ball_ssm_affine_coefficients(cfg, params,
                                                   x + token * dim, a, u,
                                                   contraction, decay, gate);
        if (status != 0) break;
        double norm2 = 0.0;
        for (size_t index = 0; index < dim; index++) {
            double next = a[index] * tangent[index] + u[index];
            if (!isfinite(next)) { status = SSM_ERR_NONFINITE; break; }
            tangent[index] = next;
            norm2 += next * next;
        }
        if (status != 0) break;
        double norm = sqrt(norm2);
        if (norm > cfg->state_clip && norm > cfg->eps) {
            double alpha = cfg->state_clip / norm;
            for (size_t index = 0; index < dim; index++) tangent[index] *= alpha;
            norm = cfg->state_clip;
        }
        double *row = out + token * dim;
        for (size_t index = 0; index < dim; index++) row[index] = 0.0;
        for (uint32_t k = 0; k < balls && status == 0; k++) {
            status = ssm_exp0_scaled_at_curv(cfg, tangent, norm,
                                             cfg->tangent_scale,
                                             nested->curvature[k], ball);
            if (status != 0) break;
            for (size_t index = 0; index < dim; index++) {
                row[index] += weights[k] * cfg->output_gain * ball[index];
            }
        }
        if (status == 0 && !ssm_finite_array(row, dim)) {
            status = SSM_ERR_NONFINITE;
        }
    }
    free(tangent); free(a); free(u); free(contraction);
    free(decay); free(gate); free(ball);
    return status;
}

int wubu_ball_ssm_nested_step(const WuBuBallSsmCfg *cfg,
                              const WuBuBallSsmParams *params,
                              const WuBuBallSsmNested *nested,
                              double *tangent,
                              const double *x, double *out_ball)
{
    if (!cfg || !params || !nested || !tangent || !x || !out_ball ||
        wubu_ball_ssm_cfg_validate(cfg) != 0 ||
        !ssm_nested_valid(cfg, nested)) return SSM_ERR_INVALID;
    if (!ssm_params_finite(params, cfg->dim) ||
        !ssm_finite_array(x, cfg->dim)) return SSM_ERR_INVALID;
    uint32_t balls = nested->balls;
    if (balls == 1u) {
        WuBuBallSsmCfg single = *cfg;
        single.curvature = nested->curvature[0];
        WuBuBallSsmState state;
        memset(&state, 0, sizeof(state));
        state.dim = cfg->dim;
        state.tangent = tangent;
        return wubu_ball_ssm_step(&single, params, &state, x, out_ball);
    }
    size_t dim = (size_t)cfg->dim;
    double weights[WUBU_BALL_SSM_MAX_NESTED];
    ssm_softmax_weights(nested->gate_logits, balls, weights);
    double *a = (double *)calloc(dim, sizeof(double));
    double *u = (double *)calloc(dim, sizeof(double));
    double *contraction = (double *)calloc(dim, sizeof(double));
    double *decay = (double *)calloc(dim, sizeof(double));
    double *gate = (double *)calloc(dim, sizeof(double));
    double *ball = (double *)calloc(dim, sizeof(double));
    if (!a || !u || !contraction || !decay || !gate || !ball) {
        free(a); free(u); free(contraction);
        free(decay); free(gate); free(ball);
        return SSM_ERR_OVERFLOW;
    }
    int status = wubu_ball_ssm_affine_coefficients(cfg, params, x,
                                                   a, u, contraction, decay, gate);
    if (status == 0) {
        double norm2 = 0.0;
        for (size_t index = 0; index < dim; index++) {
            double next = a[index] * tangent[index] + u[index];
            if (!isfinite(next)) { status = SSM_ERR_NONFINITE; break; }
            tangent[index] = next;
            norm2 += next * next;
        }
        if (status == 0) {
            double norm = sqrt(norm2);
            if (norm > cfg->state_clip && norm > cfg->eps) {
                double alpha = cfg->state_clip / norm;
                for (size_t index = 0; index < dim; index++) tangent[index] *= alpha;
                norm = cfg->state_clip;
            }
            for (size_t index = 0; index < dim; index++) out_ball[index] = 0.0;
            for (uint32_t k = 0; k < balls && status == 0; k++) {
                status = ssm_exp0_scaled_at_curv(cfg, tangent, norm,
                                                 cfg->tangent_scale,
                                                 nested->curvature[k], ball);
                if (status != 0) break;
                for (size_t index = 0; index < dim; index++)
                    out_ball[index] += weights[k] * cfg->output_gain * ball[index];
            }
            if (status == 0 && !ssm_finite_array(out_ball, dim)) status = SSM_ERR_NONFINITE;
        }
    }
    free(a); free(u); free(contraction);
    free(decay); free(gate); free(ball);
    return status;
}

int wubu_ball_ssm_nested_backward_full(const WuBuBallSsmCfg *cfg,
                                       const WuBuBallSsmParams *params,
                                       const WuBuBallSsmNested *nested,
                                       const double *x, size_t tokens,
                                       const double *target, double *grad_x,
                                       double *grad_curvature,
                                       double *grad_gate_logits,
                                       double *loss_out,
                                       WuBuBallSsmGrad *grad_params)
{
    if (!cfg || !params || !nested || !x || !target || !grad_x ||
        tokens == 0u || wubu_ball_ssm_cfg_validate(cfg) != 0 ||
        !ssm_nested_valid(cfg, nested)) return SSM_ERR_INVALID;
    size_t span = tokens * (size_t)cfg->dim;
    if (!ssm_params_finite(params, cfg->dim) ||
        !ssm_finite_array(x, span) ||
        !ssm_finite_array(target, span)) return SSM_ERR_INVALID;
    size_t dim = (size_t)cfg->dim;
    uint32_t balls = nested->balls;
    double weights[WUBU_BALL_SSM_MAX_NESTED];
    ssm_softmax_weights(nested->gate_logits, balls, weights);
    double *history = (double *)calloc((tokens + 1u) * dim, sizeof(double));
    double *grad_h = (double *)calloc(dim, sizeof(double));
    double *grad_previous = (double *)calloc(dim, sizeof(double));
    double *a = (double *)calloc(dim, sizeof(double));
    double *u = (double *)calloc(dim, sizeof(double));
    double *contraction = (double *)calloc(dim, sizeof(double));
    double *decay = (double *)calloc(dim, sizeof(double));
    double *gate = (double *)calloc(dim, sizeof(double));
    double *scaled = (double *)calloc(dim, sizeof(double));
    double *ball = (double *)calloc(dim, sizeof(double));
    double *grad_scaled = (double *)calloc(dim, sizeof(double));
    double *grad_ball = (double *)calloc(dim, sizeof(double));
    double *dout = (double *)calloc(dim, sizeof(double));
    double *clip_scale = (double *)malloc(tokens * sizeof(double));
    double *gate_raw_grad = (double *)calloc(balls, sizeof(double));
    if (!history || !grad_h || !grad_previous || !a || !u ||
        !contraction || !decay || !gate || !scaled || !ball ||
        !grad_scaled || !grad_ball || !dout || !clip_scale ||
        !gate_raw_grad) {
        free(history); free(grad_h); free(grad_previous);
        free(a); free(u); free(contraction); free(decay); free(gate);
        free(scaled); free(ball); free(grad_scaled); free(grad_ball);
        free(dout); free(clip_scale); free(gate_raw_grad);
        return SSM_ERR_OVERFLOW;
    }
    for (size_t token = 0; token < tokens; token++) clip_scale[token] = 1.0;

    int status = 0;
    for (size_t token = 0; token < tokens && status == 0; token++) {
        status = wubu_ball_ssm_affine_coefficients(
            cfg, params, x + token * dim, a, u,
            contraction, decay, gate);
        if (status != 0) break;
        double norm2 = 0.0;
        for (size_t index = 0; index < dim; index++) {
            double next = a[index] * history[token * dim + index] + u[index];
            if (!isfinite(next)) { status = SSM_ERR_NONFINITE; break; }
            history[(token + 1u) * dim + index] = next;
            norm2 += next * next;
        }
        if (status != 0) break;
        double norm = sqrt(norm2);
        if (norm > cfg->state_clip && norm > cfg->eps) {
            double alpha = cfg->state_clip / norm;
            for (size_t index = 0; index < dim; index++) {
                history[(token + 1u) * dim + index] *= alpha;
            }
            clip_scale[token] = alpha;
        }
    }

    double loss = 0.0;
    for (size_t token = tokens; status == 0 && token-- > 0u;) {
        const double *ht = history + (token + 1u) * dim;
        double norm = ssm_norm(ht, cfg->dim);
        double scaled_norm = cfg->tangent_scale * norm;
        for (size_t index = 0; index < dim; index++) {
            scaled[index] = cfg->tangent_scale * ht[index];
            dout[index] = 0.0;
        }
        /* Rebuild the mixed output for this token and the per-ball penalty. */
        for (uint32_t k = 0; k < balls && status == 0; k++) {
            status = ssm_exp0_scaled_at_curv(cfg, scaled, scaled_norm, 1.0,
                                             nested->curvature[k], ball);
            if (status != 0) break;
            for (size_t index = 0; index < dim; index++) {
                dout[index] += weights[k] * cfg->output_gain * ball[index];
            }
        }
        if (status != 0) break;
        for (size_t index = 0; index < dim; index++) {
            dout[index] -= target[token * dim + index];
            loss += 0.5 * dout[index] * dout[index];
        }
        double curvature_terms[WUBU_BALL_SSM_MAX_NESTED];
        for (uint32_t k = 0; k < balls; k++) curvature_terms[k] = 0.0;
        for (uint32_t k = 0; k < balls && status == 0; k++) {
            status = ssm_exp0_scaled_at_curv(cfg, scaled, scaled_norm, 1.0,
                                             nested->curvature[k], ball);
            if (status != 0) break;
            double dw = 0.0;
            for (size_t index = 0; index < dim; index++) {
                dw += dout[index] * cfg->output_gain * ball[index];
                grad_ball[index] = weights[k] * dout[index] * cfg->output_gain;
            }
            gate_raw_grad[k] += dw;
            double df_dc = ssm_exp0_curvature_derivative(
                nested->curvature[k], scaled_norm, cfg->eps);
            double dcurv = 0.0;
            for (size_t index = 0; index < dim; index++) {
                dcurv += grad_ball[index] * scaled[index] * df_dc;
            }
            curvature_terms[k] += dcurv;
            WuBuBallSsmCfg ck = *cfg;
            ck.curvature = nested->curvature[k];
            for (size_t index = 0; index < dim; index++) {
                grad_scaled[index] = grad_ball[index] * cfg->tangent_scale;
            }
            ssm_exp0_vjp(&ck, scaled, grad_scaled, grad_scaled);
            for (size_t index = 0; index < dim; index++) {
                grad_h[index] += grad_scaled[index];
            }
        }
        if (status != 0) break;
        if (grad_curvature) {
            for (uint32_t k = 0; k < balls; k++) {
                grad_curvature[k] += curvature_terms[k];
            }
        }
        if (clip_scale[token] < 1.0) {
            const double *clipped = history + (token + 1u) * dim;
            double dot_product = 0.0;
            double squared = 0.0;
            for (size_t index = 0; index < dim; index++) {
                dot_product += clipped[index] * grad_h[index];
                squared += clipped[index] * clipped[index];
            }
            if (squared > 0.0) {
                double projection = dot_product / squared;
                for (size_t index = 0; index < dim; index++) {
                    grad_h[index] = clip_scale[token] *
                        (grad_h[index] - projection * clipped[index]);
                }
            }
        }
        status = wubu_ball_ssm_affine_coefficients(
            cfg, params, x + token * dim, a, u,
            contraction, decay, gate);
        if (status != 0) break;
        double contraction_range = cfg->contraction_max - cfg->contraction_min;
        double decay_range = cfg->decay_max - cfg->decay_min;
        for (size_t index = 0; index < dim; index++) {
            double downstream = grad_h[index];
            double previous = history[token * dim + index];
            double grad_a = downstream * previous;
            double grad_contract = grad_a * decay[index];
            double grad_decay = grad_a * contraction[index];
            double c_pre = params->contraction_w[index] *
                           x[token * dim + index] +
                           params->contraction_b[index];
            double d_pre = params->decay_w[index] *
                           x[token * dim + index] +
                           params->decay_b[index];
            double g_pre = params->gate_w[index] *
                           x[token * dim + index] +
                           params->gate_b[index];
            double c_sigmoid = ssm_sigmoid(c_pre);
            double d_sigmoid = ssm_sigmoid(d_pre);
            double gate_sigmoid = ssm_sigmoid(g_pre);
            double grad_c_pre = grad_contract * contraction_range *
                                c_sigmoid * (1.0 - c_sigmoid);
            double grad_d_pre = grad_decay * decay_range *
                                d_sigmoid * (1.0 - d_sigmoid);
            double grad_drive = downstream * gate[index];
            double grad_gate = downstream *
                               (params->in_w[index] *
                                x[token * dim + index] +
                                params->in_b[index]);
            double grad_g_pre = grad_gate * gate_sigmoid *
                                (1.0 - gate_sigmoid);
            grad_x[token * dim + index] =
                grad_c_pre * params->contraction_w[index] +
                grad_d_pre * params->decay_w[index] +
                grad_g_pre * params->gate_w[index] +
                grad_drive * params->in_w[index];
            if (grad_params) {
                double x_value = x[token * dim + index];
                if (grad_params->contraction_w)
                    grad_params->contraction_w[index] += grad_c_pre * x_value;
                if (grad_params->contraction_b)
                    grad_params->contraction_b[index] += grad_c_pre;
                if (grad_params->decay_w)
                    grad_params->decay_w[index] += grad_d_pre * x_value;
                if (grad_params->decay_b)
                    grad_params->decay_b[index] += grad_d_pre;
                if (grad_params->gate_w)
                    grad_params->gate_w[index] += grad_g_pre * x_value;
                if (grad_params->gate_b)
                    grad_params->gate_b[index] += grad_g_pre;
                if (grad_params->in_w)
                    grad_params->in_w[index] += grad_drive * x_value;
                if (grad_params->in_b)
                    grad_params->in_b[index] += grad_drive;
            }
            grad_previous[index] = a[index] * downstream;
        }
        memcpy(grad_h, grad_previous, dim * sizeof(double));
    }
    if (status == 0 && grad_gate_logits) {
        double total = 0.0;
        for (uint32_t k = 0; k < balls; k++) {
            total += weights[k] * gate_raw_grad[k];
        }
        for (uint32_t k = 0; k < balls; k++) {
            grad_gate_logits[k] += weights[k] * (gate_raw_grad[k] - total);
        }
    }
    if (status == 0 && loss_out) *loss_out = loss;
    free(history); free(grad_h); free(grad_previous);
    free(a); free(u); free(contraction); free(decay); free(gate);
    free(scaled); free(ball); free(grad_scaled); free(grad_ball);
    free(dout); free(clip_scale); free(gate_raw_grad);
    return status;
}

static int ssm_objective(const WuBuBallSsmCfg *cfg,
                         const WuBuBallSsmParams *params,
                         const double *x, size_t tokens,
                         const double *initial_tangent,
                         const double *target, double *loss_out)
{
    size_t dim = (size_t)cfg->dim;
    double *out = (double *)malloc(tokens * dim * sizeof(double));
    WuBuBallSsmState state;
    if (!out || wubu_ball_ssm_state_init(&state, cfg) != 0) {
        free(out);
        return -1;
    }
    if (initial_tangent) {
        memcpy(state.tangent, initial_tangent, dim * sizeof(double));
    }
    int status = wubu_ball_ssm_forward_recurrent(cfg, params, x, tokens,
                                                 &state, out);
    double loss = 0.0;
    if (status == 0) {
        for (size_t index = 0; index < tokens * dim; index++) {
            double difference = out[index] - target[index];
            loss += 0.5 * difference * difference;
        }
        *loss_out = loss;
    }
    wubu_ball_ssm_state_free(&state);
    free(out);
    return status;
}

int wubu_ball_ssm_central_fd_grad(const WuBuBallSsmCfg *cfg,
                                  const WuBuBallSsmParams *params,
                                  const double *x, size_t tokens,
                                  const double *initial_tangent,
                                  const double *target, double fd_eps,
                                  double *grad_x, double *loss_out)
{
    if (!cfg || !params || !x || !target || !grad_x ||
        tokens == 0u || !(fd_eps > 0.0) ||
        wubu_ball_ssm_cfg_validate(cfg) != 0 ||
        !ssm_params_finite(params, cfg->dim) ||
        !ssm_finite_array(x, tokens * (size_t)cfg->dim) ||
        !ssm_finite_array(target, tokens * (size_t)cfg->dim)) return -1;
    size_t count = tokens * (size_t)cfg->dim;
    double *work = (double *)calloc(count, sizeof(double));
    if (!work) return -1;
    for (size_t index = 0; index < count; index++) work[index] = x[index];
    double base_loss = 0.0;
    int status = ssm_objective(cfg, params, work, tokens, initial_tangent,
                               target, &base_loss);
    for (size_t index = 0; index < count && status == 0; index++) {
        double original = work[index];
        double plus_loss = 0.0;
        double minus_loss = 0.0;
        work[index] = original + fd_eps;
        status = ssm_objective(cfg, params, work, tokens, initial_tangent,
                               target, &plus_loss);
        work[index] = original - fd_eps;
        if (status == 0) {
            status = ssm_objective(cfg, params, work, tokens, initial_tangent,
                                   target, &minus_loss);
        }
        work[index] = original;
        if (status == 0) {
            grad_x[index] = (plus_loss - minus_loss) / (2.0 * fd_eps);
        }
    }
    if (status == 0 && loss_out) *loss_out = base_loss;
    free(work);
    return status;
}

static int ssm_ball_log_factor(const WuBuBallSsmCfg *cfg,
                               const double *ball, SsmIsa isa,
                               double *norm_out, double *factor_out)
{
    double norm2 = ssm_vec_dot(isa, ball, ball, cfg->dim);
    if (!isfinite(norm2)) return SSM_ERR_NONFINITE;
    double norm = sqrt(norm2);
    if (norm_out) *norm_out = norm;
    if (norm <= cfg->eps) {
        *factor_out = 0.0;
        return SSM_STATUS_OK;
    }
    double scaled = sqrt(cfg->curvature) * norm;
    if (!(scaled < 1.0)) return SSM_ERR_INVALID;
    double factor = 2.0 * atanh(scaled) / scaled;
    if (!isfinite(factor)) return SSM_ERR_NONFINITE;
    *factor_out = factor;
    return SSM_STATUS_OK;
}

static double ssm_deltanet_update_scalar(double *state, const double *target,
                                         size_t dim, double state_factor,
                                         double target_factor, double beta,
                                         double forget)
{
    double sum = 0.0;
    for (size_t index = 0; index < dim; index++) {
        double previous = forget * (state[index] * state_factor);
        double target_tangent = target[index] * target_factor;
        double next = previous + beta * (target_tangent - previous);
        state[index] = next;
        sum += next * next;
    }
    return sum;
}

#if WUBU_BALL_SSM_X86 && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx2,fma")))
static double ssm_deltanet_update_avx2(double *state, const double *target,
                                       size_t dim, double state_factor,
                                       double target_factor, double beta,
                                       double forget)
{
    __m256d sf = _mm256_set1_pd(state_factor);
    __m256d tf = _mm256_set1_pd(target_factor);
    __m256d beta_v = _mm256_set1_pd(beta);
    __m256d forget_v = _mm256_set1_pd(forget);
    __m256d acc = _mm256_setzero_pd();
    size_t index = 0u;
    for (; index + 4u <= dim; index += 4u) {
        __m256d state_tangent =
            _mm256_mul_pd(_mm256_loadu_pd(state + index), sf);
        __m256d target_tangent =
            _mm256_mul_pd(_mm256_loadu_pd(target + index), tf);
        __m256d previous = _mm256_mul_pd(forget_v, state_tangent);
        __m256d delta = _mm256_sub_pd(target_tangent, previous);
        __m256d next = _mm256_fmadd_pd(beta_v, delta, previous);
        _mm256_storeu_pd(state + index, next);
        acc = _mm256_fmadd_pd(next, next, acc);
    }
    double lanes[4];
    _mm256_storeu_pd(lanes, acc);
    double sum = lanes[0] + lanes[1] + lanes[2] + lanes[3];
    for (; index < dim; index++) {
        double previous = forget * (state[index] * state_factor);
        double target_tangent = target[index] * target_factor;
        double next = previous + beta * (target_tangent - previous);
        state[index] = next;
        sum += next * next;
    }
    return sum;
}

__attribute__((target("avx512f,fma")))
static double ssm_deltanet_update_avx512(double *state, const double *target,
                                         size_t dim, double state_factor,
                                         double target_factor, double beta,
                                         double forget)
{
    __m512d sf = _mm512_set1_pd(state_factor);
    __m512d tf = _mm512_set1_pd(target_factor);
    __m512d beta_v = _mm512_set1_pd(beta);
    __m512d forget_v = _mm512_set1_pd(forget);
    __m512d acc = _mm512_setzero_pd();
    size_t index = 0u;
    for (; index + 8u <= dim; index += 8u) {
        __m512d state_tangent =
            _mm512_mul_pd(_mm512_loadu_pd(state + index), sf);
        __m512d target_tangent =
            _mm512_mul_pd(_mm512_loadu_pd(target + index), tf);
        __m512d previous = _mm512_mul_pd(forget_v, state_tangent);
        __m512d delta = _mm512_sub_pd(target_tangent, previous);
        __m512d next = _mm512_fmadd_pd(beta_v, delta, previous);
        _mm512_storeu_pd(state + index, next);
        acc = _mm512_fmadd_pd(next, next, acc);
    }
    double lanes[8];
    _mm512_storeu_pd(lanes, acc);
    double sum = 0.0;
    for (size_t lane = 0; lane < 8u; lane++) sum += lanes[lane];
    for (; index < dim; index++) {
        double previous = forget * (state[index] * state_factor);
        double target_tangent = target[index] * target_factor;
        double next = previous + beta * (target_tangent - previous);
        state[index] = next;
        sum += next * next;
    }
    return sum;
}
#endif

static double ssm_deltanet_update(SsmIsa isa, double *state,
                                  const double *target, size_t dim,
                                  double state_factor, double target_factor,
                                  double beta, double forget)
{
#if WUBU_BALL_SSM_X86 && (defined(__GNUC__) || defined(__clang__))
    if (isa == SSM_ISA_AVX512 && dim >= 8u) {
        return ssm_deltanet_update_avx512(state, target, dim, state_factor,
                                          target_factor, beta, forget);
    }
    if (isa == SSM_ISA_AVX2 && dim >= 4u) {
        return ssm_deltanet_update_avx2(state, target, dim, state_factor,
                                        target_factor, beta, forget);
    }
#else
    (void)isa;
#endif
    return ssm_deltanet_update_scalar(state, target, dim, state_factor,
                                      target_factor, beta, forget);
}

#define SSM_HOUSEHOLDER_COLUMNS (SSM_TILE_DOUBLES * 8u)

static void ssm_householder_forward_tile_scalar(
    double *state, size_t cols, size_t col0, size_t width,
    const double *normal, double inv_normal_norm, size_t rows,
    double gate, double forget, double *dot, double *norm2)
{
    for (size_t col = 0; col < width; col++) {
        dot[col] = 0.0;
        norm2[col] = 0.0;
    }
    for (size_t row = 0; row < rows; row++) {
        double unit = normal[row] * inv_normal_norm;
        double *row_ptr = state + row * cols + col0;
        for (size_t col = 0; col < width; col++) {
            double value = forget * row_ptr[col];
            row_ptr[col] = value;
            dot[col] += unit * value;
        }
    }
    for (size_t row = 0; row < rows; row++) {
        double unit = normal[row] * inv_normal_norm;
        double gate_unit = gate * unit;
        double *row_ptr = state + row * cols + col0;
        for (size_t col = 0; col < width; col++) {
            double value = row_ptr[col] - gate_unit * dot[col];
            row_ptr[col] = value;
            norm2[col] += value * value;
        }
    }
}

static void ssm_householder_scale_tile_scalar(double *state, size_t cols,
                                              size_t col0, size_t width,
                                              size_t rows, const double *scale)
{
    for (size_t row = 0; row < rows; row++) {
        double *row_ptr = state + row * cols + col0;
        for (size_t col = 0; col < width; col++) {
            row_ptr[col] *= scale[col];
        }
    }
}

#if WUBU_BALL_SSM_X86 && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx2,fma")))
static void ssm_householder_forward_tile_avx2(
    double *state, size_t cols, size_t col0, size_t width,
    const double *normal, double inv_normal_norm, size_t rows,
    double gate, double forget, double *dot, double *norm2)
{
    for (size_t col = 0; col < width; col++) {
        dot[col] = 0.0;
        norm2[col] = 0.0;
    }
    __m256d forget_v = _mm256_set1_pd(forget);
    for (size_t row = 0; row < rows; row++) {
        double unit = normal[row] * inv_normal_norm;
        __m256d unit_v = _mm256_set1_pd(unit);
        double *row_ptr = state + row * cols + col0;
        size_t col = 0u;
        for (; col + 4u <= width; col += 4u) {
            __m256d value = _mm256_mul_pd(_mm256_loadu_pd(row_ptr + col),
                                          forget_v);
            _mm256_storeu_pd(row_ptr + col, value);
            __m256d sum = _mm256_loadu_pd(dot + col);
            _mm256_storeu_pd(dot + col, _mm256_fmadd_pd(unit_v, value, sum));
        }
        for (; col < width; col++) {
            double value = forget * row_ptr[col];
            row_ptr[col] = value;
            dot[col] += unit * value;
        }
    }
    for (size_t row = 0; row < rows; row++) {
        double unit = normal[row] * inv_normal_norm;
        __m256d gate_unit = _mm256_set1_pd(gate * unit);
        double *row_ptr = state + row * cols + col0;
        size_t col = 0u;
        for (; col + 4u <= width; col += 4u) {
            __m256d alpha = _mm256_mul_pd(gate_unit,
                                          _mm256_loadu_pd(dot + col));
            __m256d value = _mm256_sub_pd(_mm256_loadu_pd(row_ptr + col),
                                          alpha);
            _mm256_storeu_pd(row_ptr + col, value);
            __m256d sum = _mm256_loadu_pd(norm2 + col);
            _mm256_storeu_pd(norm2 + col, _mm256_fmadd_pd(value, value, sum));
        }
        for (; col < width; col++) {
            double value = row_ptr[col] - gate * unit * dot[col];
            row_ptr[col] = value;
            norm2[col] += value * value;
        }
    }
}

__attribute__((target("avx512f,fma")))
static void ssm_householder_forward_tile_avx512(
    double *state, size_t cols, size_t col0, size_t width,
    const double *normal, double inv_normal_norm, size_t rows,
    double gate, double forget, double *dot, double *norm2)
{
    for (size_t col = 0; col < width; col++) {
        dot[col] = 0.0;
        norm2[col] = 0.0;
    }
    __m512d forget_v = _mm512_set1_pd(forget);
    for (size_t row = 0; row < rows; row++) {
        double unit = normal[row] * inv_normal_norm;
        __m512d unit_v = _mm512_set1_pd(unit);
        double *row_ptr = state + row * cols + col0;
        size_t col = 0u;
        for (; col + 8u <= width; col += 8u) {
            __m512d value = _mm512_mul_pd(_mm512_loadu_pd(row_ptr + col),
                                          forget_v);
            _mm512_storeu_pd(row_ptr + col, value);
            __m512d sum = _mm512_loadu_pd(dot + col);
            _mm512_storeu_pd(dot + col, _mm512_fmadd_pd(unit_v, value, sum));
        }
        for (; col < width; col++) {
            double value = forget * row_ptr[col];
            row_ptr[col] = value;
            dot[col] += unit * value;
        }
    }
    for (size_t row = 0; row < rows; row++) {
        double unit = normal[row] * inv_normal_norm;
        __m512d gate_unit = _mm512_set1_pd(gate * unit);
        double *row_ptr = state + row * cols + col0;
        size_t col = 0u;
        for (; col + 8u <= width; col += 8u) {
            __m512d alpha = _mm512_mul_pd(gate_unit,
                                          _mm512_loadu_pd(dot + col));
            __m512d value = _mm512_sub_pd(_mm512_loadu_pd(row_ptr + col),
                                          alpha);
            _mm512_storeu_pd(row_ptr + col, value);
            __m512d sum = _mm512_loadu_pd(norm2 + col);
            _mm512_storeu_pd(norm2 + col, _mm512_fmadd_pd(value, value, sum));
        }
        for (; col < width; col++) {
            double value = row_ptr[col] - gate * unit * dot[col];
            row_ptr[col] = value;
            norm2[col] += value * value;
        }
    }
}

__attribute__((target("avx2,fma")))
static void ssm_householder_scale_tile_avx2(double *state, size_t cols,
                                            size_t col0, size_t width,
                                            size_t rows, const double *scale)
{
    for (size_t row = 0; row < rows; row++) {
        double *row_ptr = state + row * cols + col0;
        size_t col = 0u;
        for (; col + 4u <= width; col += 4u) {
            _mm256_storeu_pd(row_ptr + col,
                _mm256_mul_pd(_mm256_loadu_pd(row_ptr + col),
                              _mm256_loadu_pd(scale + col)));
        }
        for (; col < width; col++) row_ptr[col] *= scale[col];
    }
}

__attribute__((target("avx512f,fma")))
static void ssm_householder_scale_tile_avx512(double *state, size_t cols,
                                              size_t col0, size_t width,
                                              size_t rows, const double *scale)
{
    for (size_t row = 0; row < rows; row++) {
        double *row_ptr = state + row * cols + col0;
        size_t col = 0u;
        for (; col + 8u <= width; col += 8u) {
            _mm512_storeu_pd(row_ptr + col,
                _mm512_mul_pd(_mm512_loadu_pd(row_ptr + col),
                              _mm512_loadu_pd(scale + col)));
        }
        for (; col < width; col++) row_ptr[col] *= scale[col];
    }
}
#endif

static void ssm_householder_forward_tile(SsmIsa isa, double *state,
                                         size_t cols, size_t col0, size_t width,
                                         const double *normal,
                                         double inv_normal_norm, size_t rows,
                                         double gate, double forget,
                                         double *dot, double *norm2)
{
#if WUBU_BALL_SSM_X86 && (defined(__GNUC__) || defined(__clang__))
    if (isa == SSM_ISA_AVX512 && width >= 8u) {
        ssm_householder_forward_tile_avx512(state, cols, col0, width, normal,
                                            inv_normal_norm, rows, gate, forget,
                                            dot, norm2);
        return;
    }
    if (isa == SSM_ISA_AVX2 && width >= 4u) {
        ssm_householder_forward_tile_avx2(state, cols, col0, width, normal,
                                          inv_normal_norm, rows, gate, forget,
                                          dot, norm2);
        return;
    }
#else
    (void)isa;
#endif
    ssm_householder_forward_tile_scalar(state, cols, col0, width, normal,
                                        inv_normal_norm, rows, gate, forget,
                                        dot, norm2);
}

static void ssm_householder_scale_tile(SsmIsa isa, double *state, size_t cols,
                                       size_t col0, size_t width, size_t rows,
                                       const double *scale)
{
#if WUBU_BALL_SSM_X86 && (defined(__GNUC__) || defined(__clang__))
    if (isa == SSM_ISA_AVX512 && width >= 8u) {
        ssm_householder_scale_tile_avx512(state, cols, col0, width, rows,
                                          scale);
        return;
    }
    if (isa == SSM_ISA_AVX2 && width >= 4u) {
        ssm_householder_scale_tile_avx2(state, cols, col0, width, rows, scale);
        return;
    }
#else
    (void)isa;
#endif
    ssm_householder_scale_tile_scalar(state, cols, col0, width, rows, scale);
}

double wubu_ball_ssm_deltanet_spectral_radius(double beta)
{
    if (!isfinite(beta) || beta < 0.0 || beta > 1.0) return -1.0;
    return fabs(1.0 - beta);
}

int wubu_ball_ssm_deltanet_gated_step(const WuBuBallSsmCfg *cfg,
                                      double *ball_state,
                                      const double *ball_target,
                                      double beta, double forget)
{
    if (!cfg || !ball_state || !ball_target ||
        !isfinite(beta) || !(beta >= 0.0 && beta <= 1.0) ||
        !isfinite(forget) || !(forget >= 0.0 && forget <= 1.0) ||
        wubu_ball_ssm_cfg_validate(cfg) != 0 ||
        !ssm_finite_array(ball_state, cfg->dim) ||
        !ssm_finite_array(ball_target, cfg->dim)) return SSM_ERR_INVALID;
    if (forget * fabs(1.0 - beta) > 1.0 + cfg->eps) return SSM_ERR_DIVERGED;
    SsmIsa isa = (SsmIsa)ssm_isa_select();
    double state_factor = 0.0;
    double target_factor = 0.0;
    int status = ssm_ball_log_factor(cfg, ball_state, isa, NULL,
                                     &state_factor);
    if (status != 0) return status;
    status = ssm_ball_log_factor(cfg, ball_target, isa, NULL, &target_factor);
    if (status != 0) return status;
    size_t dim = (size_t)cfg->dim;
    double norm2 = ssm_deltanet_update(isa, ball_state, ball_target, dim,
                                       state_factor, target_factor, beta,
                                       forget);
    if (!isfinite(norm2)) {
        memset(ball_state, 0, dim * sizeof(double));
        return SSM_ERR_NONFINITE;
    }
    double norm = sqrt(norm2);
    if (norm > cfg->state_clip && norm > cfg->eps) {
        double clip_scale = cfg->state_clip / norm;
        for (size_t index = 0; index < dim; index++) {
            ball_state[index] *= clip_scale;
        }
        norm = cfg->state_clip;
    }
    if (!(norm > cfg->eps)) {
        memset(ball_state, 0, dim * sizeof(double));
        return SSM_STATUS_OK;
    }
    double root = sqrt(cfg->curvature);
    double ball_factor = tanh(0.5 * root * norm) / (root * norm);
    for (size_t index = 0; index < dim; index++) {
        ball_state[index] *= ball_factor;
    }
    double ball_norm2 = ssm_vec_dot(isa, ball_state, ball_state, dim);
    if (!isfinite(ball_norm2)) {
        memset(ball_state, 0, dim * sizeof(double));
        return SSM_ERR_NONFINITE;
    }
    double ball_norm = sqrt(ball_norm2);
    double allowed = cfg->max_norm_ratio / root;
    if (ball_norm > cfg->eps && ball_norm > allowed) {
        double rescale = allowed / ball_norm;
        for (size_t index = 0; index < dim; index++) {
            ball_state[index] *= rescale;
        }
    }
    if (!ssm_finite_array(ball_state, cfg->dim)) {
        memset(ball_state, 0, dim * sizeof(double));
        return SSM_ERR_NONFINITE;
    }
    return SSM_STATUS_OK;
}

int wubu_ball_ssm_deltanet_step(const WuBuBallSsmCfg *cfg,
                                double *ball_state,
                                const double *ball_target, double beta)
{
    return wubu_ball_ssm_deltanet_gated_step(cfg, ball_state, ball_target,
                                             beta, 1.0);
}

double wubu_ball_ssm_householder_spectral_radius(const WuBuBallSsmCfg *cfg,
                                                 double gate)
{
    if (!cfg || wubu_ball_ssm_cfg_validate(cfg) != 0 || !isfinite(gate) ||
        gate < 0.0 || gate > 2.0) return -1.0;
    double reflected = fabs(1.0 - gate);
    return reflected > 1.0 ? reflected : 1.0;
}

int wubu_ball_ssm_householder_reflect(const WuBuBallSsmCfg *cfg,
                                      const double *normal_tangent,
                                      const double *in_tangent,
                                      double gate, double *out_tangent)
{
    if (!cfg || !normal_tangent || !in_tangent || !out_tangent ||
        !(gate >= 0.0 && gate <= 2.0) || !isfinite(gate) ||
        wubu_ball_ssm_cfg_validate(cfg) != 0 ||
        !ssm_finite_array(normal_tangent, cfg->dim) ||
        !ssm_finite_array(in_tangent, cfg->dim)) return SSM_ERR_INVALID;
    size_t dim = (size_t)cfg->dim;
    SsmIsa isa = (SsmIsa)ssm_isa_select();
    double normal_norm2 = ssm_vec_dot(isa, normal_tangent, normal_tangent,
                                     dim);
    if (!isfinite(normal_norm2)) return SSM_ERR_NONFINITE;
    double normal_norm = sqrt(normal_norm2);
    if (!(normal_norm > cfg->eps)) return SSM_ERR_INVALID;
    double dot = ssm_vec_dot(isa, normal_tangent, in_tangent, dim) /
                 normal_norm;
    double coefficient = gate * dot / normal_norm;
    for (size_t index = 0; index < dim; index++) {
        out_tangent[index] = in_tangent[index] -
                             coefficient * normal_tangent[index];
    }
    if (!ssm_finite_array(out_tangent, dim)) return SSM_ERR_NONFINITE;
    return SSM_STATUS_OK;
}

int wubu_ball_ssm_householder_state_gated(const WuBuBallSsmCfg *cfg,
                                          double *state, size_t rows, size_t cols,
                                          const double *normal_tangent,
                                          double gate, double forget)
{
    if (!cfg || !state || !normal_tangent || rows == 0u || cols == 0u ||
        !(gate >= 0.0 && gate <= 2.0) || !isfinite(gate) ||
        !isfinite(forget) || !(forget >= 0.0 && forget <= 1.0) ||
        wubu_ball_ssm_cfg_validate(cfg) != 0 ||
        rows != (size_t)cfg->dim ||
        !ssm_finite_array(normal_tangent, rows)) return SSM_ERR_INVALID;
    size_t span = 0u;
    if (ssm_checked_span(rows, cols, &span) != 0) return SSM_ERR_OVERFLOW;
    if (!ssm_finite_array(state, span)) return SSM_ERR_INVALID;
    if (forget * wubu_ball_ssm_householder_spectral_radius(cfg, gate) >
        1.0 + cfg->eps) return SSM_ERR_DIVERGED;
    SsmIsa isa = (SsmIsa)ssm_isa_select();
    double normal_norm2 = ssm_vec_dot(isa, normal_tangent, normal_tangent,
                                      rows);
    if (!isfinite(normal_norm2)) return SSM_ERR_NONFINITE;
    double normal_norm = sqrt(normal_norm2);
    if (!(normal_norm > cfg->eps)) return SSM_ERR_INVALID;
    double inv_normal_norm = 1.0 / normal_norm;
    double dot[SSM_HOUSEHOLDER_COLUMNS];
    double norm2[SSM_HOUSEHOLDER_COLUMNS];
    double scale[SSM_HOUSEHOLDER_COLUMNS];
    for (size_t col0 = 0; col0 < cols; col0 += SSM_HOUSEHOLDER_COLUMNS) {
        size_t width = cols - col0;
        if (width > SSM_HOUSEHOLDER_COLUMNS) width = SSM_HOUSEHOLDER_COLUMNS;
        ssm_householder_forward_tile(isa, state, cols, col0, width,
                                     normal_tangent, inv_normal_norm, rows,
                                     gate, forget, dot, norm2);
        int needs_scale = 0;
        for (size_t col = 0; col < width; col++) {
            if (!isfinite(norm2[col])) {
                for (size_t row = 0; row < rows; row++) {
                    state[row * cols + col0 + col] = 0.0;
                }
                return SSM_ERR_NONFINITE;
            }
            double norm = sqrt(norm2[col]);
            double column_scale = 1.0;
            if (norm > cfg->state_clip && norm > cfg->eps) {
                column_scale = cfg->state_clip / norm;
                needs_scale = 1;
            }
            scale[col] = column_scale;
        }
        if (needs_scale) {
            ssm_householder_scale_tile(isa, state, cols, col0, width, rows,
                                       scale);
        }
    }
    if (!ssm_finite_array(state, span)) return SSM_ERR_NONFINITE;
    return SSM_STATUS_OK;
}

int wubu_ball_ssm_householder_state(const WuBuBallSsmCfg *cfg,
                                    double *state, size_t rows, size_t cols,
                                    const double *normal_tangent, double gate)
{
    return wubu_ball_ssm_householder_state_gated(cfg, state, rows, cols,
                                                 normal_tangent, gate, 1.0);
}

double wubu_ball_ssm_rope_frequency(const WuBuBallSsmCfg *cfg,
                                    uint32_t pair, uint32_t pairs)
{
    if (!cfg || pairs == 0u || pair >= pairs ||
        wubu_ball_ssm_cfg_validate(cfg) != 0) return -1.0;
    double dimension = 2.0 * (double)pairs;
    double base_frequency = pow(cfg->rope_base,
                                -2.0 * (double)pair / dimension);
    double ntk_exponent = pairs > 1u
        ? 2.0 * (double)pair / (dimension - 2.0)
        : 0.0;
    double ntk_frequency = base_frequency *
                           pow(cfg->ntk_scale, -ntk_exponent);
    double context_scale = cfg->max_context / cfg->train_context;
    if (context_scale < 1.0) context_scale = 1.0;
    double interpolated_frequency = base_frequency / context_scale;
    double wavelength = 2.0 * ssm_pi() / base_frequency;
    double ramp = ssm_smoothstep(cfg->yarn_beta_slow,
                                 cfg->yarn_beta_fast, wavelength) *
                  cfg->yarn_extrapolation;
    return ntk_frequency * (1.0 - ramp) +
           interpolated_frequency * ramp;
}

int wubu_ball_ssm_gyrorope_tangent(const WuBuBallSsmCfg *cfg,
                                   const double *in_tangent, uint64_t position,
                                   double *out_tangent)
{
    if (!cfg || !in_tangent || !out_tangent ||
        wubu_ball_ssm_cfg_validate(cfg) != 0 ||
        !ssm_finite_array(in_tangent, cfg->dim)) return -1;
    size_t dim = (size_t)cfg->dim;
    uint32_t pairs = (uint32_t)(dim / 2u);
    /* Pairwise in-place rotation is alias-safe: each pair reads its two
     * inputs before writing the same two outputs, so no scratch is needed. */
    if (pairs == 0u) {
        memcpy(out_tangent, in_tangent, dim * sizeof(double));
        return 0;
    }
    double period = 2.0 * ssm_pi();
    for (uint32_t pair = 0; pair < pairs; pair++) {
        double frequency = wubu_ball_ssm_rope_frequency(cfg, pair, pairs);
        double angle = remainder((double)position * frequency, period);
        double cosine = cos(angle);
        double sine = sin(angle);
        double first = in_tangent[2u * pair];
        double second = in_tangent[2u * pair + 1u];
        out_tangent[2u * pair] = first * cosine - second * sine;
        out_tangent[2u * pair + 1u] = first * sine + second * cosine;
    }
    if ((dim & 1u) != 0u) out_tangent[dim - 1u] = in_tangent[dim - 1u];
    return 0;
}

int wubu_ball_ssm_gyrorope_ball(const WuBuBallSsmCfg *cfg,
                                const double *in_ball, uint64_t position,
                                double *out_ball)
{
    if (!cfg || !in_ball || !out_ball ||
        wubu_ball_ssm_cfg_validate(cfg) != 0 ||
        !ssm_finite_array(in_ball, cfg->dim)) return -1;
    size_t dim = (size_t)cfg->dim;
    double *tangent = (double *)calloc(dim, sizeof(double));
    if (!tangent) return -1;
    int status = wubu_ball_ssm_log0(cfg, in_ball, tangent);
    if (status == 0) {
        status = wubu_ball_ssm_gyrorope_tangent(cfg, tangent, position,
                                                tangent);
    }
    if (status == 0) status = wubu_ball_ssm_exp0(cfg, tangent, out_ball);
    free(tangent);
    return status;
}

/* Single causal local-attention row.  `scores` needs capacity for at least
 * min(cfg->attention_window, token + 1) entries and `result` for cfg->dim
 * doubles.  Keeping the row streaming lets the hybrid path consume O(dim)
 * scratch instead of an O(tokens * dim) attention tensor. */
static int ssm_local_attention_row(const WuBuBallSsmCfg *cfg,
                                   const double *x, size_t token,
                                   SsmIsa isa, double *scores,
                                   double *result, double *out_row)
{
    size_t dim = (size_t)cfg->dim;
    size_t window = (size_t)cfg->attention_window;
    if (window > token + 1u) window = token + 1u;
    size_t start = token + 1u - window;
    const double *query = x + token * dim;
    double scale = 1.0 /
        (sqrt((double)dim) * cfg->attention_temperature);
    double maximum = cfg->attention_sink;
    for (size_t offset = 0; offset < window; offset++) {
        const double *key = x + (start + offset) * dim;
        double dot = ssm_vec_dot(isa, query, key, dim);
        scores[offset] = dot * scale;
        if (!isfinite(scores[offset])) return SSM_ERR_NONFINITE;
        if (scores[offset] > maximum) maximum = scores[offset];
    }
    double denominator = exp(cfg->attention_sink - maximum);
    if (!(denominator > cfg->eps) || !isfinite(denominator)) {
        return SSM_ERR_NONFINITE;
    }
    memset(result, 0, dim * sizeof(double));
    for (size_t offset = 0; offset < window; offset++) {
        double weight = exp(scores[offset] - maximum);
        denominator += weight;
        const double *value = x + (start + offset) * dim;
        ssm_vec_axpy(isa, result, value, weight, dim);
    }
    if (!(denominator > cfg->eps) || !isfinite(denominator)) {
        return SSM_ERR_NONFINITE;
    }
    for (size_t index = 0; index < dim; index++) {
        out_row[index] = result[index] / denominator;
    }
    if (!ssm_finite_array(out_row, dim)) return SSM_ERR_NONFINITE;
    return SSM_STATUS_OK;
}

int wubu_ball_ssm_local_attention(const WuBuBallSsmCfg *cfg,
                                  const double *x, size_t tokens,
                                  double *out)
{
    if (!cfg || !x || !out || tokens == 0u ||
        wubu_ball_ssm_cfg_validate(cfg) != 0) return SSM_ERR_INVALID;
    size_t span = 0u;
    if (!ssm_span_within_capacity(cfg, tokens, &span)) {
        return SSM_ERR_OVERFLOW;
    }
    if (!ssm_finite_array(x, span)) return SSM_ERR_INVALID;
    size_t dim = (size_t)cfg->dim;
    size_t capacity = cfg->attention_window;
    if (capacity > tokens) capacity = tokens;
    double *scores = (double *)malloc(capacity * sizeof(double));
    double *result = (double *)malloc(dim * sizeof(double));
    if (!scores || !result) {
        free(scores);
        free(result);
        return SSM_ERR_OVERFLOW;
    }
    SsmIsa isa = (SsmIsa)ssm_isa_select();
    int status = SSM_STATUS_OK;
    for (size_t token = 0; token < tokens && status == 0; token++) {
        status = ssm_local_attention_row(cfg, x, token, isa, scores,
                                         result, out + token * dim);
    }
    free(scores);
    free(result);
    return status;
}

/* Attention is usable only while every value stays finite and inside the
 * configured tangent envelope.  The hybrid path falls back to the pure
 * recurrent branch when this fails, which keeps long-context runs stable. */
static int ssm_attention_is_stable(const WuBuBallSsmCfg *cfg,
                                   const double *attention, size_t count)
{
    if (!attention) return 0;
    for (size_t index = 0; index < count; index++) {
        if (!isfinite(attention[index])) return 0;
        if (fabs(attention[index]) > cfg->state_clip) return 0;
    }
    return 1;
}

int wubu_ball_ssm_hybrid_forward(const WuBuBallSsmCfg *cfg,
                                 const WuBuBallSsmParams *params,
                                 const double *x, size_t tokens,
                                 WuBuBallSsmState *state, double *out)
{
    if (!cfg || !params || !x || !out || !state || tokens == 0u ||
        !state->tangent || state->dim != cfg->dim ||
        wubu_ball_ssm_cfg_validate(cfg) != 0) return SSM_ERR_INVALID;
    size_t span = 0u;
    if (!ssm_span_within_capacity(cfg, tokens, &span)) {
        return SSM_ERR_OVERFLOW;
    }
    if (!ssm_params_finite(params, cfg->dim) ||
        !ssm_finite_array(x, span)) return SSM_ERR_INVALID;
    size_t dim = (size_t)cfg->dim;
    double mix = cfg->attention_mix;
    int attention_enabled = mix > 0.0;
    size_t capacity = 0u;
    double *scores = NULL;
    double *attention = NULL;
    double *ssm_output = (double *)malloc(dim * sizeof(double));
    if (!ssm_output) return SSM_ERR_OVERFLOW;
    if (attention_enabled) {
        capacity = cfg->attention_window;
        if (capacity > tokens) capacity = tokens;
        scores = (double *)malloc(capacity * sizeof(double));
        attention = (double *)malloc(dim * sizeof(double));
        if (!scores || !attention) {
            free(scores);
            free(attention);
            free(ssm_output);
            return SSM_ERR_OVERFLOW;
        }
    }
    SsmIsa isa = (SsmIsa)ssm_isa_select();
    int status = SSM_STATUS_OK;
    for (size_t token = 0; token < tokens && status == 0; token++) {
        status = ssm_step_core(cfg, params, state,
                               x + token * dim, ssm_output);
        if (status != 0) break;
        if (attention_enabled) {
            int attention_status = ssm_local_attention_row(
                cfg, x, token, isa, scores, attention, attention);
            if (attention_status != 0 ||
                !ssm_attention_is_stable(cfg, attention, dim)) {
                /* Stable-hybrid fallback: drop the attention branch for this
                 * and every later token, keeping O(dim) working memory. */
                attention_enabled = 0;
                mix = 0.0;
            }
        }
        double *destination = out + token * dim;
        for (size_t index = 0; index < dim; index++) {
            double recurrent = ssm_output[index];
            double local = attention_enabled ? attention[index] : 0.0;
            destination[index] = (1.0 - mix) * recurrent + mix * local;
        }
        if (ssm_clamp_tangent_norm(cfg, destination, NULL) < 0.0) {
            status = SSM_ERR_NONFINITE;
        }
    }
    free(scores);
    free(attention);
    free(ssm_output);
    return status;
}

int wubu_ball_ssm_stream_benchmark(const WuBuBallSsmCfg *cfg,
                                   const WuBuBallSsmParams *params,
                                   const double *x, size_t tokens,
                                   size_t repeats,
                                   WuBuBallSsmBenchReport *report)
{
    if (!cfg || !params || !x || !report || tokens == 0u || repeats == 0u ||
        wubu_ball_ssm_cfg_validate(cfg) != 0) return SSM_ERR_INVALID;
    size_t span = 0u;
    if (!ssm_span_within_capacity(cfg, tokens, &span)) {
        return SSM_ERR_OVERFLOW;
    }
    if (!ssm_params_finite(params, cfg->dim) ||
        !ssm_finite_array(x, span)) return SSM_ERR_INVALID;
    if (repeats > SIZE_MAX / tokens) return SSM_ERR_OVERFLOW;
    WuBuBallSsmState state;
    if (wubu_ball_ssm_state_init(&state, cfg) != 0) return SSM_ERR_OVERFLOW;
    clock_t start = clock();
    int status = 0;
    for (size_t repeat = 0; repeat < repeats && status == 0; repeat++) {
        wubu_ball_ssm_state_reset(&state, cfg);
        for (size_t token = 0; token < tokens; token++) {
            status = wubu_ball_ssm_step(cfg, params, &state,
                                        x + token * (size_t)cfg->dim, NULL);
            if (status != 0) break;
        }
    }
    clock_t finish = clock();
    if (status == 0) {
        double elapsed = (double)(finish - start) / (double)CLOCKS_PER_SEC;
        if (elapsed <= 0.0) elapsed = 1.0 / (double)CLOCKS_PER_SEC;
        report->elapsed_seconds = elapsed;
        report->tokens = tokens * repeats;
        report->tokens_per_second = (double)report->tokens / elapsed;
        report->state_bytes = wubu_ball_ssm_state_bytes(cfg);
    }
    wubu_ball_ssm_state_free(&state);
    return status;
}

/* ---- Long-context diagnostics ------------------------------------------ */

typedef struct {
    size_t tokens;
    size_t state_bytes;
    size_t peak_state_bytes;
    size_t working_bytes;
    double state_norm;
    double state_drift;
    double norm_drift;
    double position_angle;
    double rope_frequency;
    double rope_radius;
    double elapsed_seconds;
    double tokens_per_second;
} WuBuBallSsmContextPoint;

static void ssm_sweep_input(const WuBuBallSsmCfg *cfg, size_t token,
                            uint32_t index, double *value)
{
    /* Bounded, eventually periodic drive so the state converges to a known
     * steady orbit; long-context drift then measures numerical rather than
     * phase-sampling error. */
    double amplitude = cfg->state_clip / (double)(cfg->dim + 1u);
    double phase = 0.23 * (double)(index + 1u) +
                   0.13 * (double)(token & 1u);
    *value = amplitude * sin(phase);
}

/* Streaming context-length sweep.  Feed one synthetic token stream through the
 * O(1)-memory recurrence, recording state size, tangent norm, L2 drift
 * against the first checkpoint, RoPE frequency/angle, rotation radius and
 * latency at every checkpoint.  Memory is constant for the whole sweep: only
 * the recurrent state, one input row and one baseline state are allocated
 * regardless of the longest length. */
int wubu_ball_ssm_context_sweep(const WuBuBallSsmCfg *cfg,
                                const WuBuBallSsmParams *params,
                                const size_t *lengths, size_t length_count,
                                WuBuBallSsmContextPoint *points)
{
    if (!cfg || !params || !lengths || !points || length_count == 0u ||
        wubu_ball_ssm_cfg_validate(cfg) != 0 ||
        !ssm_params_finite(params, cfg->dim)) return SSM_ERR_INVALID;
    size_t longest = 0u;
    for (size_t item = 0; item < length_count; item++) {
        if (lengths[item] == 0u) return SSM_ERR_INVALID;
        if (item > 0u && lengths[item] < lengths[item - 1u]) {
            return SSM_ERR_INVALID;
        }
        if (lengths[item] > longest) longest = lengths[item];
    }
    if (!ssm_capacity_ok(cfg, longest)) return SSM_ERR_OVERFLOW;
    size_t total_bytes = wubu_ball_ssm_state_bytes(cfg);
    if (total_bytes == 0u) return SSM_ERR_INVALID;
    size_t dim = (size_t)cfg->dim;
    size_t working_bytes = total_bytes;
    if (dim > (SIZE_MAX - working_bytes) / (3u * sizeof(double))) {
        return SSM_ERR_OVERFLOW;
    }
    working_bytes += 3u * dim * sizeof(double);
    WuBuBallSsmState state;
    if (wubu_ball_ssm_state_init(&state, cfg) != 0) return SSM_ERR_OVERFLOW;
    double *row = (double *)malloc(dim * sizeof(double));
    double *baseline_state = (double *)calloc(dim, sizeof(double));
    double *rotated = (double *)calloc(dim, sizeof(double));
    if (!row || !baseline_state || !rotated) {
        free(row);
        free(baseline_state);
        free(rotated);
        wubu_ball_ssm_state_free(&state);
        return SSM_ERR_OVERFLOW;
    }
    uint32_t pairs = (uint32_t)(dim / 2u);
    double frequency = pairs > 0u
        ? wubu_ball_ssm_rope_frequency(cfg, 0u, pairs)
        : 0.0;
    clock_t start = clock();
    size_t next = 0u;
    double baseline_norm = 0.0;
    int status = SSM_STATUS_OK;
    for (size_t token = 0; token < longest && status == 0; token++) {
        for (uint32_t index = 0; index < cfg->dim; index++) {
            ssm_sweep_input(cfg, token, index, row + index);
        }
        status = ssm_step_core(cfg, params, &state, row, NULL);
        while (status == 0 && next < length_count &&
               lengths[next] == token + 1u) {
            clock_t now = clock();
            double elapsed = (double)(now - start) / (double)CLOCKS_PER_SEC;
            if (elapsed < 0.0) elapsed = 0.0;
            points[next].tokens = lengths[next];
            points[next].state_bytes = total_bytes;
            points[next].peak_state_bytes = total_bytes;
            points[next].working_bytes = working_bytes;
            points[next].state_norm = state.norm;
            points[next].elapsed_seconds = elapsed;
            points[next].tokens_per_second =
                elapsed > 0.0 ? (double)lengths[next] / elapsed : 0.0;
            if (next == 0u) {
                baseline_norm = state.norm;
                memcpy(baseline_state, state.tangent, dim * sizeof(double));
            }
            double difference = 0.0;
            for (size_t index = 0; index < dim; index++) {
                double delta = state.tangent[index] - baseline_state[index];
                difference += delta * delta;
            }
            double norm_scale = baseline_norm > cfg->eps ? baseline_norm : 1.0;
            points[next].state_drift =
                sqrt(difference) / (norm_scale + cfg->eps);
            points[next].norm_drift =
                fabs(state.norm - baseline_norm) / norm_scale;
            points[next].position_angle =
                (double)(lengths[next] - 1u) * frequency;
            points[next].rope_frequency = frequency;
            points[next].rope_radius = 1.0;
            if (pairs > 0u) {
                status = wubu_ball_ssm_gyrorope_tangent(
                    cfg, state.tangent, (uint64_t)(lengths[next] - 1u),
                    rotated);
                if (status != 0) break;
                double source_norm = ssm_norm(state.tangent, dim);
                double rotated_norm = ssm_norm(rotated, dim);
                points[next].rope_radius = rotated_norm /
                    (source_norm > cfg->eps ? source_norm : 1.0);
            }
            next++;
        }
    }
    free(row);
    free(baseline_state);
    free(rotated);
    wubu_ball_ssm_state_free(&state);
    return status;
}

/* ---- Deterministic in-file self-test suite ----------------------------- */

static WuBuBallSsmCfg ssm_self_test_cfg(uint32_t dim)
{
    WuBuBallSsmCfg cfg;
    wubu_ball_ssm_default_cfg(&cfg, dim);
    cfg.chunk_size = 3u;
    cfg.curvature = 0.75;
    cfg.curvature_min = 0.35;
    cfg.curvature_max = 1.4;
    cfg.max_norm_ratio = 0.82;
    cfg.eps = 1e-12;
    cfg.contraction_min = 0.45;
    cfg.contraction_max = 0.96;
    cfg.decay_min = 0.55;
    cfg.decay_max = 0.97;
    cfg.state_clip = 4.0;
    cfg.output_gain = 0.9;
    cfg.tangent_scale = 0.65;
    cfg.param_init_scale = 0.08;
    cfg.param_init_bias = 0.03;
    cfg.attention_window = 4u;
    cfg.attention_mix = 0.25;
    cfg.attention_temperature = 0.8;
    cfg.attention_sink = 0.2;
    cfg.yarn_beta_fast = 8.0;
    cfg.yarn_beta_slow = 1.0;
    cfg.train_context = 4096.0;
    cfg.max_context = 1048576.0;
    return cfg;
}

static double ssm_self_test_value(size_t token, uint32_t index)
{
    return 0.31 * sin(0.37 * (double)(token + 1u) +
                      0.23 * (double)(index + 1u)) +
           0.11 * cos(0.19 * (double)(token + 2u) -
                      0.41 * (double)(index + 1u));
}

static int ssm_self_test_boundaries(void)
{
    const uint32_t dims[] = {1u, 2u, 3u, 5u, 8u};
    const size_t lengths[] = {1u, 2u, 3u, 7u, 8u, 9u, 31u, 32u, 33u};
    for (size_t dim_index = 0; dim_index < sizeof(dims) / sizeof(dims[0]);
         dim_index++) {
        uint32_t dim = dims[dim_index];
        WuBuBallSsmCfg cfg = ssm_self_test_cfg(dim);
        WuBuBallSsmParamSet set;
        if (wubu_ball_ssm_params_init(&cfg, &set, 17u + dim_index) != 0) {
            return -1;
        }
        WuBuBallSsmParams params = wubu_ball_ssm_params_view(&set);
        for (size_t item = 0; item < sizeof(lengths) / sizeof(lengths[0]);
             item++) {
            size_t tokens = lengths[item];
            size_t span = tokens * (size_t)dim;
            double *raw = (double *)malloc((span + 1u) * sizeof(double));
            double *recurrent = (double *)malloc(span * sizeof(double));
            double *parallel = (double *)malloc(span * sizeof(double));
            double *coeff_a = (double *)malloc(span * sizeof(double));
            double *coeff_u = (double *)malloc(span * sizeof(double));
            double *sequence = (double *)malloc(span * sizeof(double));
            double *brute = (double *)malloc(span * sizeof(double));
            double initial[8] = {0.0};
            double final_scan[8] = {0.0};
            double final_parallel[8] = {0.0};
            if (!raw || !recurrent || !parallel || !coeff_a || !coeff_u ||
                !sequence || !brute) {
                free(raw); free(recurrent); free(parallel);
                free(coeff_a); free(coeff_u); free(sequence); free(brute);
                wubu_ball_ssm_params_free(&set);
                return -1;
            }
            /* Unaligned view: offset the input row by one double. */
            double *x = raw + 1;
            for (size_t token = 0; token < tokens; token++) {
                for (uint32_t index = 0; index < dim; index++) {
                    x[token * dim + index] =
                        ssm_self_test_value(token, index);
                }
            }
            for (uint32_t index = 0; index < dim; index++) {
                initial[index] = 0.05 - 0.01 * (double)index;
            }
            WuBuBallSsmState state;
            if (wubu_ball_ssm_state_init(&state, &cfg) != 0) {
                free(raw); free(recurrent); free(parallel);
                free(coeff_a); free(coeff_u); free(sequence); free(brute);
                wubu_ball_ssm_params_free(&set);
                return -1;
            }
            memcpy(state.tangent, initial, (size_t)dim * sizeof(double));
            int status = wubu_ball_ssm_forward_recurrent(
                &cfg, &params, x, tokens, &state, recurrent);
            if (status == 0) {
                status = wubu_ball_ssm_forward_parallel(
                    &cfg, &params, x, tokens, initial, parallel,
                    final_parallel);
            }
            for (size_t token = 0; token < tokens && status == 0; token++) {
                status = wubu_ball_ssm_affine_coefficients(
                    &cfg, &params, x + token * dim,
                    coeff_a + token * dim, coeff_u + token * dim,
                    NULL, NULL, NULL);
            }
            if (status == 0) {
                status = wubu_ball_ssm_parallel_scan(
                    &cfg, coeff_a, coeff_u, tokens, initial,
                    sequence, final_scan);
            }
            if (status == 0) {
                double running[8];
                for (uint32_t index = 0; index < dim; index++) {
                    running[index] = initial[index];
                }
                for (size_t token = 0; token < tokens; token++) {
                    for (uint32_t index = 0; index < dim; index++) {
                        running[index] =
                            coeff_a[token * dim + index] * running[index] +
                            coeff_u[token * dim + index];
                        brute[token * dim + index] = running[index];
                    }
                }
                if (ssm_max_abs_difference(recurrent, parallel, span) >
                    1e-6) status = SSM_ERR_DIVERGED;
                if (status == 0 &&
                    ssm_max_abs_difference(sequence, brute, span) > 1e-9) {
                    status = SSM_ERR_DIVERGED;
                }
                for (uint32_t index = 0; index < dim && status == 0;
                     index++) {
                    if (fabs(final_scan[index] - final_parallel[index]) >
                        1e-9) status = SSM_ERR_DIVERGED;
                    if (fabs(final_scan[index] - state.tangent[index]) >
                        1e-6) status = SSM_ERR_DIVERGED;
                    if (fabs(final_scan[index] - running[index]) > 1e-9) {
                        status = SSM_ERR_DIVERGED;
                    }
                }
            }
            wubu_ball_ssm_state_free(&state);
            free(raw); free(recurrent); free(parallel);
            free(coeff_a); free(coeff_u); free(sequence); free(brute);
            if (status != 0) {
                wubu_ball_ssm_params_free(&set);
                return -1;
            }
        }
        /* Empty inputs and over-capacity inputs are deterministic errors. */
        double dummy[8] = {0.0};
        if (wubu_ball_ssm_parallel_scan(&cfg, dummy, dummy, 0u,
                                        NULL, NULL, NULL) == 0) {
            wubu_ball_ssm_params_free(&set);
            return -1;
        }
        WuBuBallSsmState empty_state;
        if (wubu_ball_ssm_state_init(&empty_state, &cfg) != 0) {
            wubu_ball_ssm_params_free(&set);
            return -1;
        }
        WuBuBallSsmCfg small = cfg;
        small.train_context = 4.0;
        small.max_context = 4.0;
        double *small_x = (double *)calloc(5u * (size_t)dim, sizeof(double));
        if (!small_x) {
            wubu_ball_ssm_state_free(&empty_state);
            wubu_ball_ssm_params_free(&set);
            return -1;
        }
        int ok = 1;
        if (wubu_ball_ssm_forward_recurrent(&cfg, &params, dummy, 0u,
                                            &empty_state, dummy) == 0) {
            ok = 0;
        }
        if (wubu_ball_ssm_forward_parallel(&cfg, &params, dummy, 0u,
                                           NULL, dummy, NULL) == 0) {
            ok = 0;
        }
        if (wubu_ball_ssm_forward_parallel(&small, &params, small_x, 5u,
                                           NULL, small_x, NULL) !=
            SSM_ERR_OVERFLOW) {
            ok = 0;
        }
        free(small_x);
        wubu_ball_ssm_state_free(&empty_state);
        wubu_ball_ssm_params_free(&set);
        if (!ok) return -1;
    }
    return 0;
}

static int ssm_self_test_oracles(void)
{
    WuBuBallSsmCfg cfg = ssm_self_test_cfg(4u);
    WuBuBallSsmParamSet set;
    if (wubu_ball_ssm_params_init(&cfg, &set, 23u) != 0) return -1;
    const size_t tokens = 64u;
    double *a = (double *)malloc(tokens * cfg.dim * sizeof(double));
    double *u = (double *)malloc(tokens * cfg.dim * sizeof(double));
    double *b = (double *)malloc(tokens * cfg.dim * sizeof(double));
    if (!a || !u || !b) {
        free(a); free(u); free(b);
        wubu_ball_ssm_params_free(&set);
        return -1;
    }
    for (size_t token = 0; token < tokens; token++) {
        for (uint32_t index = 0; index < cfg.dim; index++) {
            a[token * cfg.dim + index] =
                0.62 + 0.03 * (double)(token % 5u) +
                0.01 * (double)index;
            u[token * cfg.dim + index] =
                0.16 * sin(0.41 * (double)(token + 1u) +
                           0.27 * (double)(index + 1u));
            b[token * cfg.dim + index] =
                0.12 * cos(0.31 * (double)(token + 1u) -
                           0.19 * (double)(index + 1u));
        }
    }
    double initial[4] = {0.15, -0.08, 0.03, 0.11};
    double *full = (double *)malloc(tokens * cfg.dim * sizeof(double));
    double *chunked = (double *)malloc(tokens * cfg.dim * sizeof(double));
    double *brute = (double *)malloc(tokens * cfg.dim * sizeof(double));
    if (!full || !chunked || !brute) {
        free(a); free(u); free(b); free(full); free(chunked); free(brute);
        wubu_ball_ssm_params_free(&set);
        return -1;
    }
    double final_full[4], final_chunked[4];
    if (ssm_scan_block(&cfg, a, u, tokens, initial,
                       full, final_full) != 0 ||
        wubu_ball_ssm_parallel_scan(&cfg, a, u, tokens, initial,
                                    chunked, final_chunked) != 0) {
        free(a); free(u); free(b); free(full); free(chunked); free(brute);
        wubu_ball_ssm_params_free(&set);
        return -1;
    }
    double state[4];
    for (uint32_t index = 0; index < cfg.dim; index++) state[index] = initial[index];
    for (size_t token = 0; token < tokens; token++) {
        for (uint32_t index = 0; index < cfg.dim; index++) {
            state[index] = a[token * cfg.dim + index] * state[index] +
                           u[token * cfg.dim + index];
            brute[token * cfg.dim + index] = state[index];
        }
    }
    for (size_t index = 0; index < tokens * cfg.dim; index++) {
        if (fabs(brute[index] - full[index]) > 1e-9) {
            free(a); free(u); free(b); free(full); free(chunked); free(brute);
            wubu_ball_ssm_params_free(&set);
            return -1;
        }
        if (fabs(brute[index] - chunked[index]) > 1e-9) {
            free(a); free(u); free(b); free(full); free(chunked); free(brute);
            wubu_ball_ssm_params_free(&set);
            return -1;
        }
    }
    /* Scratch API parity, bounded sizing, malformed scratch rejection. */
    size_t scratch_bytes = wubu_ball_ssm_scan_scratch_bytes(&cfg, tokens);
    if (scratch_bytes == 0u) {
        free(a); free(u); free(b); free(full); free(chunked); free(brute);
        wubu_ball_ssm_params_free(&set);
        return -1;
    }
    double *scratch = NULL;
    double *scratch_out = (double *)malloc(tokens * cfg.dim * sizeof(double));
    if (ssm_aligned_alloc_doubles(scratch_bytes / sizeof(double),
                                  &scratch) != 0 || !scratch_out) {
        free(scratch); free(scratch_out);
        free(a); free(u); free(b); free(full); free(chunked); free(brute);
        wubu_ball_ssm_params_free(&set);
        return -1;
    }
    double final_scratch[4];
    int scratch_status = wubu_ball_ssm_parallel_scan_scratch(
        &cfg, a, u, tokens, initial, scratch_out, final_scratch, scratch,
        scratch_bytes / sizeof(double));
    int scratch_ok = scratch_status == 0 &&
        ssm_max_abs_difference(scratch_out, brute, tokens * cfg.dim) <= 1e-9;
    if (scratch_ok) {
        scratch_ok = wubu_ball_ssm_parallel_scan_scratch(
            &cfg, a, u, tokens, initial, scratch_out, final_scratch,
            scratch, 1u) == SSM_ERR_OVERFLOW;
    }
    if (scratch_ok) {
        scratch_ok = ssm_scan_run_impl(
            (SsmIsa)ssm_isa_select(), &cfg, a, u, tokens, initial,
            scratch_out, final_scratch, scratch,
            scratch_bytes / sizeof(double), 1) == 0 &&
            ssm_max_abs_difference(scratch_out, brute,
                                   tokens * cfg.dim) <= 1e-9;
    }
    free(scratch);
    free(scratch_out);
    if (!scratch_ok) {
        free(a); free(u); free(b); free(full); free(chunked); free(brute);
        wubu_ball_ssm_params_free(&set);
        return -1;
    }

    /* state_bytes independent oracle across dimensions. */
    for (uint32_t dim = 1u; dim <= 16u; dim++) {
        WuBuBallSsmCfg scalar_cfg;
        wubu_ball_ssm_default_cfg(&scalar_cfg, dim);
        size_t expected = sizeof(WuBuBallSsmState) +
                          (size_t)dim * sizeof(double);
        if (wubu_ball_ssm_state_bytes(&scalar_cfg) != expected) return -1;
        size_t compact = wubu_ball_ssm_state_bytes_fp16(&scalar_cfg);
        if (compact == 0u || compact >= expected) return -1;
    }
    if (wubu_ball_ssm_state_bytes(NULL) != 0u) return -1;

    /* Multi-seed, multi-chunk associative scan parity oracle. */
    const uint32_t chunk_sizes[] = {0u, 1u, 2u, 3u, 7u, 32u};
    uint64_t scan_seed = 0x51ed270b9a7c3d11ULL;
    for (size_t chunk_index = 0;
         chunk_index < sizeof(chunk_sizes) / sizeof(chunk_sizes[0]);
         chunk_index++) {
        WuBuBallSsmCfg scan_cfg = cfg;
        scan_cfg.chunk_size = chunk_sizes[chunk_index];
        for (int seed_index = 0; seed_index < 3; seed_index++) {
            for (size_t index = 0; index < tokens * cfg.dim; index++) {
                a[index] = 0.40 +
                    0.50 * fabs(ssm_random_signed(&scan_seed));
                u[index] = ssm_random_signed(&scan_seed);
            }
            if (ssm_scan_block(&scan_cfg, a, u, tokens, initial, full,
                               final_full) != 0 ||
                wubu_ball_ssm_parallel_scan(&scan_cfg, a, u, tokens,
                                            initial, chunked,
                                            final_chunked) != 0) {
                free(a); free(u); free(b); free(full); free(chunked);
                free(brute);
                wubu_ball_ssm_params_free(&set);
                return -1;
            }
            if (ssm_max_abs_difference(full, chunked,
                                       tokens * cfg.dim) > 1e-9 ||
                ssm_max_abs_difference(final_full, final_chunked,
                                       cfg.dim) > 1e-9) {
                free(a); free(u); free(b); free(full); free(chunked);
                free(brute);
                wubu_ball_ssm_params_free(&set);
                return -1;
            }
        }
    }

    /* DeltaNet spectral radius and gated midpoint oracle. */
    for (int step = 0; step <= 20; step++) {
        double beta = 0.05 * (double)step;
        double radius = wubu_ball_ssm_deltanet_spectral_radius(beta);
        if (!(radius >= 0.0 && radius <= 1.0 + cfg.eps)) return -1;
    }
    double state_ball[4], target_ball[4];
    double state_tangent[4] = {0.08, -0.04, 0.03, 0.02};
    double target_tangent[4] = {0.20, 0.05, -0.11, 0.09};
    if (wubu_ball_ssm_exp0(&cfg, state_tangent, state_ball) != 0 ||
        wubu_ball_ssm_exp0(&cfg, target_tangent, target_ball) != 0) return -1;
    memcpy(b, state_ball, sizeof(state_ball));
    if (wubu_ball_ssm_deltanet_gated_step(&cfg, b, target_ball, 0.5, 0.5) != 0) {
        return -1;
    }
    double midpoint[4] = {0.0}, midpoint_ball[4] = {0.0};
    for (uint32_t index = 0; index < cfg.dim; index++) {
        midpoint[index] = 0.5 * (0.5 * state_tangent[index] +
                                 target_tangent[index]);
    }
    if (wubu_ball_ssm_exp0(&cfg, midpoint, midpoint_ball) != 0) return -1;
    if (ssm_max_abs_difference(b, midpoint_ball, cfg.dim) > 1e-10) {
        return -1;
    }
    /* Householder spectral radius and involution oracle. */
    double normal[4] = {0.5, -0.5, 0.5, -0.5};
    for (int step = 0; step <= 4; step++) {
        double gate = 0.5 * (double)step;
        double radius = wubu_ball_ssm_householder_spectral_radius(&cfg, gate);
        if (!(radius <= 1.0 + cfg.eps)) return -1;
    }
    double reflected[4], twice[4];
    double input[4] = {0.12, 0.07, -0.04, 0.09};
    if (wubu_ball_ssm_householder_reflect(&cfg, normal, input, 2.0,
                                          reflected) != 0 ||
        wubu_ball_ssm_householder_reflect(&cfg, normal, reflected, 2.0,
                                          twice) != 0) return -1;
    if (ssm_max_abs_difference(twice, input, cfg.dim) > 1e-12) return -1;
    double matrix[8] = {0.10, -0.20, 0.05, 0.15, -0.07, 0.03, 0.01, -0.02};
    double matrix2[8];
    memcpy(matrix2, matrix, sizeof(matrix));
    if (wubu_ball_ssm_householder_state_gated(&cfg, matrix, 4u, 2u,
                                             normal, 1.5, 0.5) != 0) return -1;
    for (size_t index = 0; index < 8u; index++) {
        if (!isfinite(matrix[index])) return -1;
    }
    /* Analytic backward vs central finite difference oracle. */
    {
        WuBuBallSsmCfg fd_cfg = ssm_self_test_cfg(3u);
        WuBuBallSsmParamSet fd_set;
        if (wubu_ball_ssm_params_init(&fd_cfg, &fd_set, 19u) != 0) return -1;
        WuBuBallSsmParams fd_params = wubu_ball_ssm_params_view(&fd_set);
        double x[12], target[12], analytic[12], numeric[12];
        for (size_t token = 0; token < 4u; token++) {
            for (uint32_t index = 0; index < 3u; index++) {
                x[token * 3u + index] =
                    ssm_self_test_value(token, index);
                target[token * 3u + index] =
                    0.25 * ssm_self_test_value(token + 3u, index);
            }
        }
        double start[3] = {0.04, -0.01, 0.02};
        double analytic_loss = 0.0, numeric_loss = 0.0;
        if (wubu_ball_ssm_backward(&fd_cfg, &fd_params, x, 4u, start,
                                   target, analytic, NULL,
                                   &analytic_loss) != 0 ||
            wubu_ball_ssm_central_fd_grad(&fd_cfg, &fd_params, x, 4u, start,
                                          target, 1e-6, numeric,
                                          &numeric_loss) != 0) {
            wubu_ball_ssm_params_free(&fd_set);
            return -1;
        }
        if (ssm_max_abs_difference(analytic, numeric, 12u) > 1e-6) {
            wubu_ball_ssm_params_free(&fd_set);
            return -1;
        }
        wubu_ball_ssm_params_free(&fd_set);
    }
    free(a); free(u); free(b); free(full); free(chunked); free(brute);
    wubu_ball_ssm_params_free(&set);
    return 0;
}

static int ssm_self_test_fuzz(void)
{
    uint64_t random_state = 0x9e3779b97f4a7c15ULL;
    const uint32_t dims[] = {1u, 2u, 3u, 4u, 5u, 7u};
    const double scales[] = {0.0, 1e-12, 1.0, 1e6, 1e-6};
    for (size_t iteration = 0; iteration < 1000u; iteration++) {
        uint32_t dim = dims[ssm_random_next(&random_state) %
                            (sizeof(dims) / sizeof(dims[0]))];
        size_t tokens = 1u + (size_t)(ssm_random_next(&random_state) % 48u);
        size_t span = tokens * (size_t)dim;
        double *x = (double *)malloc(span * sizeof(double));
        double *first = (double *)malloc(span * sizeof(double));
        double *second = (double *)malloc(span * sizeof(double));
        if (!x || !first || !second) {
            free(x); free(first); free(second);
            return -1;
        }
        WuBuBallSsmCfg cfg = ssm_self_test_cfg(dim);
        cfg.chunk_size = (uint32_t)(1u +
            ssm_random_next(&random_state) % 7u);
        WuBuBallSsmParamSet set;
        if (wubu_ball_ssm_params_init(&cfg, &set,
                                      1u + (iteration % 31u)) != 0) {
            free(x); free(first); free(second);
            return -1;
        }
        WuBuBallSsmParams params = wubu_ball_ssm_params_view(&set);
        double scale = scales[ssm_random_next(&random_state) %
                              (sizeof(scales) / sizeof(scales[0]))];
        for (size_t index = 0; index < span; index++) {
            double unit = ssm_random_signed(&random_state);
            x[index] = scale * unit;
        }
        WuBuBallSsmState state;
        if (wubu_ball_ssm_state_init(&state, &cfg) != 0) {
            wubu_ball_ssm_params_free(&set);
            free(x); free(first); free(second);
            return -1;
        }
        int status_a = wubu_ball_ssm_forward_recurrent(
            &cfg, &params, x, tokens, &state, first);
        wubu_ball_ssm_state_reset(&state, &cfg);
        int status_b = wubu_ball_ssm_forward_recurrent(
            &cfg, &params, x, tokens, &state, second);
        int ok = 1;
        if (status_a != status_b) ok = 0;
        if (status_a == 0) {
            for (size_t index = 0; index < span; index++) {
                if (!isfinite(first[index]) ||
                    first[index] != second[index]) {
                    ok = 0;
                    break;
                }
            }
            double *parallel = (double *)malloc(span * sizeof(double));
            if (!parallel) ok = 0;
            if (ok && wubu_ball_ssm_forward_parallel(
                          &cfg, &params, x, tokens, NULL, parallel,
                          NULL) != 0) ok = 0;
            if (ok) {
                double tolerance = 1e-5 * (1.0 + scale);
                for (size_t index = 0; index < span; index++) {
                    if (!isfinite(parallel[index]) ||
                        fabs(parallel[index] - first[index]) > tolerance) {
                        ok = 0;
                        break;
                    }
                }
            }
            free(parallel);
        }
        wubu_ball_ssm_state_free(&state);
        wubu_ball_ssm_params_free(&set);
        free(x); free(first); free(second);
        if (!ok) return -1;
    }
    /* Deterministic malformed-input corpus: every entry must fail with a
     * stable status and no allocation/leak/crash. */
    WuBuBallSsmCfg cfg = ssm_self_test_cfg(3u);
    WuBuBallSsmParamSet set;
    if (wubu_ball_ssm_params_init(&cfg, &set, 5u) != 0) return -1;
    WuBuBallSsmParams params = wubu_ball_ssm_params_view(&set);
    WuBuBallSsmState state;
    if (wubu_ball_ssm_state_init(&state, &cfg) != 0) return -1;
    double bad[3] = {0.1, NAN, 0.2};
    double infinite[3] = {0.1, INFINITY, 0.2};
    double good[3] = {0.1, 0.2, 0.3};
    double out[3];
    WuBuBallSsmCfg invalid = cfg;
    invalid.dim = 0u;
    int ok = wubu_ball_ssm_state_bytes(NULL) == 0u &&
             wubu_ball_ssm_state_bytes(&invalid) == 0u;
    if (ok) ok = wubu_ball_ssm_step(&cfg, &params, &state, bad, out) ==
                 SSM_ERR_INVALID;
    if (ok) ok = wubu_ball_ssm_step(&cfg, &params, &state, infinite, out) ==
                 SSM_ERR_INVALID;
    if (ok) ok = wubu_ball_ssm_parallel_scan(&cfg, bad, good, 1u, NULL,
                                             out, NULL) == SSM_ERR_INVALID;
    if (ok) ok = wubu_ball_ssm_parallel_scan(&cfg, good, infinite, 1u, NULL,
                                             out, NULL) == SSM_ERR_INVALID;
    if (ok) ok = wubu_ball_ssm_parallel_scan(&cfg, good, good, 1u, bad,
                                             out, NULL) == SSM_ERR_INVALID;
    if (ok) ok = wubu_ball_ssm_parallel_scan(&cfg, good, good, 0u, NULL,
                                             out, NULL) == SSM_ERR_INVALID;
    if (ok) {
        invalid = cfg;
        invalid.delta_rate = 1.5;
        ok = wubu_ball_ssm_cfg_validate(&invalid) == -1;
    }
    if (ok) {
        invalid = cfg;
        invalid.householder_gate = 2.5;
        ok = wubu_ball_ssm_cfg_validate(&invalid) == -1;
    }
    if (ok) {
        invalid = cfg;
        invalid.param_init_bias = NAN;
        ok = wubu_ball_ssm_cfg_validate(&invalid) == -1;
    }
    if (ok) {
        WuBuBallSsmContextPoint points[2];
        const size_t unsorted[2] = {8u, 4u};
        const size_t zero_length[2] = {0u, 4u};
        const size_t over_capacity[1] = {1048577u};
        ok = wubu_ball_ssm_context_sweep(&cfg, &params, NULL, 2u,
                                         points) == SSM_ERR_INVALID &&
             wubu_ball_ssm_context_sweep(&cfg, &params, unsorted, 2u,
                                         points) == SSM_ERR_INVALID &&
             wubu_ball_ssm_context_sweep(&cfg, &params, zero_length, 2u,
                                         points) == SSM_ERR_INVALID &&
             wubu_ball_ssm_context_sweep(&cfg, &params, over_capacity, 1u,
                                         points) == SSM_ERR_OVERFLOW;
    }
    if (ok) {
        double ball[3] = {0.05, 0.01, -0.02};
        double target[3] = {0.03, -0.01, 0.04};
        ok = wubu_ball_ssm_deltanet_gated_step(&cfg, ball, target, 0.5,
                                               1.5) == SSM_ERR_INVALID &&
             wubu_ball_ssm_deltanet_gated_step(&cfg, ball, target, 1.5,
                                               0.5) == SSM_ERR_INVALID;
    }
    if (ok) {
        double normal[3] = {0.3, -0.4, 0.5};
        double matrix[6] = {0.1, -0.2, 0.05, 0.15, -0.07, 0.03};
        ok = wubu_ball_ssm_householder_state_gated(&cfg, matrix, 3u, 2u,
                                                   normal, 2.0, 1.5) ==
                 SSM_ERR_INVALID;
    }
    if (ok) {
        double small_x[6] = {0.1, 0.2, 0.3, 0.4, 0.5, 0.6};
        WuBuBallSsmCfg small = cfg;
        small.train_context = 2.0;
        small.max_context = 2.0;
        ok = wubu_ball_ssm_forward_parallel(&small, &params, small_x, 3u,
                                            NULL, small_x, NULL) ==
             SSM_ERR_OVERFLOW;
    }
    (void)good;
    wubu_ball_ssm_state_free(&state);
    wubu_ball_ssm_params_free(&set);
    return ok ? 0 : -1;
}

static int ssm_self_test_quantization(void)
{
    WuBuBallSsmCfg cfg = ssm_self_test_cfg(17u);
    uint64_t random_state = 0xfeedfacecafebeefULL;
    double nonfinite = NAN;
    double state[17];
    for (uint32_t index = 0; index < cfg.dim; index++) {
        state[index] = 2.0 * ssm_random_signed(&random_state);
    }
    uint16_t encoded[17];
    uint16_t reencoded[17];
    double decoded[17];
    if (wubu_ball_ssm_state_encode_fp16(&cfg, state, encoded) != 0 ||
        wubu_ball_ssm_state_decode_fp16(&cfg, encoded, decoded) != 0 ||
        wubu_ball_ssm_state_encode_fp16(&cfg, decoded, reencoded) != 0) {
        return -1;
    }
    if (memcmp(encoded, reencoded, sizeof(encoded)) != 0) return -1;
    for (uint32_t index = 0; index < cfg.dim; index++) {
        double magnitude = fabs(state[index]);
        double error = fabs(decoded[index] - state[index]);
        if (magnitude > 1e-3 && error > 0.02 * magnitude) return -1;
    }

    const size_t rows = 32u;
    const size_t cols = 17u;
    const size_t count = rows * cols;
    double *tensor = (double *)malloc(count * sizeof(double));
    double *roundtrip = (double *)malloc(count * sizeof(double));
    int8_t *quantized = (int8_t *)malloc(count);
    int8_t *requantized = (int8_t *)malloc(count);
    double *scales = (double *)malloc(rows * sizeof(double));
    double *new_scales = (double *)malloc(rows * sizeof(double));
    if (!tensor || !roundtrip || !quantized || !requantized ||
        !scales || !new_scales) {
        free(tensor); free(roundtrip); free(quantized); free(requantized);
        free(scales); free(new_scales);
        return -1;
    }
    for (size_t index = 0; index < count; index++) {
        tensor[index] = 1.5 * ssm_random_signed(&random_state);
    }
    int ok = wubu_ball_ssm_tensor_int8_encode(tensor, rows, cols, quantized,
                                              scales) == 0 &&
             wubu_ball_ssm_tensor_int8_decode(quantized, rows, cols, scales,
                                              roundtrip) == 0 &&
             wubu_ball_ssm_tensor_int8_encode(roundtrip, rows, cols,
                                              requantized, new_scales) == 0;
    if (ok && (memcmp(quantized, requantized, count) != 0 ||
               memcmp(scales, new_scales, rows * sizeof(double)) != 0)) {
        ok = 0;
    }
    for (size_t row = 0; row < rows && ok; row++) {
        double maximum = 0.0;
        for (size_t col = 0; col < cols; col++) {
            double magnitude = fabs(tensor[row * cols + col]);
            if (magnitude > maximum) maximum = magnitude;
        }
        for (size_t col = 0; col < cols; col++) {
            double error = fabs(roundtrip[row * cols + col] -
                                tensor[row * cols + col]);
            if (maximum > 1e-6 && error > 0.02 * maximum) {
                ok = 0;
                break;
            }
        }
    }
    if (ok) {
        ok = wubu_ball_ssm_tensor_int8_encode(&nonfinite, 1u, 1u, quantized,
                                               scales) == SSM_ERR_NONFINITE;
    }
    if (ok) {
        WuBuBallSsmCfg tiny = ssm_self_test_cfg(1u);
        ok = wubu_ball_ssm_state_encode_fp16(&tiny, &nonfinite, encoded) ==
             SSM_ERR_INVALID;
    }
    free(tensor); free(roundtrip); free(quantized); free(requantized);
    free(scales); free(new_scales);
    return ok ? 0 : -1;
}

static int ssm_self_test_stability(void)
{
    WuBuBallSsmCfg cfg = ssm_self_test_cfg(2u);
    WuBuBallSsmParamSet set;
    if (wubu_ball_ssm_params_init(&cfg, &set, 31u) != 0) return -1;
    WuBuBallSsmParams params = wubu_ball_ssm_params_view(&set);
    WuBuBallSsmState state;
    if (wubu_ball_ssm_state_init(&state, &cfg) != 0) return -1;
    /* 1M-step stream: no divergence, norm stays inside the clip. */
    double max_norm = 0.0;
    int status = SSM_STATUS_OK;
    for (size_t token = 0; token < 1000000u && status == 0; token++) {
        double row[2];
        for (uint32_t index = 0; index < cfg.dim; index++) {
            row[index] = ssm_self_test_value(token, index);
        }
        status = wubu_ball_ssm_step(&cfg, &params, &state, row, NULL);
        if (status == 0 && state.norm > max_norm) max_norm = state.norm;
        if (status == 0 && (!isfinite(state.norm) ||
                            state.norm > cfg.state_clip + 1e-9)) {
            status = SSM_ERR_DIVERGED;
        }
    }
    wubu_ball_ssm_state_free(&state);
    if (status == 0 && !wubu_ball_ssm_isa_name()) status = SSM_ERR_INVALID;
    /* 1M-step gated DeltaNet and Householder streams: spectral radius stays
     * <= 1.0 and the state never leaves the configured envelope. */
    if (status == 0) {
        double tangent_state[2] = {0.05, -0.03};
        double tangent_target[2] = {0.04, 0.02};
        double ball_state[2], ball_target[2];
        if (wubu_ball_ssm_exp0(&cfg, tangent_state, ball_state) != 0 ||
            wubu_ball_ssm_exp0(&cfg, tangent_target, ball_target) != 0) {
            status = SSM_ERR_INVALID;
        } else {
            double beta = 0.5;
            double forget = 0.9;
            double radius = wubu_ball_ssm_deltanet_spectral_radius(beta);
            if (!isfinite(radius) || radius > 1.0 + cfg.eps ||
                forget * radius > 1.0 + cfg.eps) {
                status = SSM_ERR_DIVERGED;
            }
            for (size_t token = 0; token < 1000000u && status == 0; token++) {
                status = wubu_ball_ssm_deltanet_gated_step(
                    &cfg, ball_state, ball_target, beta, forget);
                if (status == 0) {
                    double norm = sqrt(ball_state[0] * ball_state[0] +
                                       ball_state[1] * ball_state[1]);
                    double ball_radius = sqrt(cfg.curvature) * norm;
                    if (!isfinite(ball_radius) ||
                        ball_radius > cfg.max_norm_ratio + 1e-12) {
                        status = SSM_ERR_DIVERGED;
                    }
                }
            }
        }
    }
    if (status == 0) {
        double normal[2] = {0.6, -0.8};
        double matrix[4] = {0.12, -0.05, 0.03, 0.09};
        double gate = 1.0;
        double forget = 0.9;
        double radius = wubu_ball_ssm_householder_spectral_radius(&cfg, gate);
        if (!isfinite(radius) || radius > 1.0 + cfg.eps ||
            forget * radius > 1.0 + cfg.eps) {
            status = SSM_ERR_DIVERGED;
        }
        for (size_t token = 0; token < 1000000u && status == 0; token++) {
            status = wubu_ball_ssm_householder_state_gated(
                &cfg, matrix, 2u, 2u, normal, gate, forget);
            if (status == 0) {
                for (size_t index = 0; index < 4u; index++) {
                    if (!isfinite(matrix[index])) status = SSM_ERR_DIVERGED;
                }
            }
        }
    }
    /* Stable-hybrid fallback: attention beyond the tangent envelope is
     * dropped in favour of the recurrent branch. */
    if (status == 0) {
        const size_t tokens = 4u;
        double x[8] = {20.0, -20.0, 20.0, -20.0, 20.0, -20.0, 20.0, -20.0};
        double hybrid[8], recurrent[8];
        WuBuBallSsmCfg fallback_cfg = cfg;
        fallback_cfg.attention_mix = 0.5;
        WuBuBallSsmState hybrid_state, recurrent_state;
        if (wubu_ball_ssm_state_init(&hybrid_state, &fallback_cfg) != 0 ||
            wubu_ball_ssm_state_init(&recurrent_state, &fallback_cfg) != 0) {
            status = SSM_ERR_INVALID;
        } else {
            if (wubu_ball_ssm_hybrid_forward(&fallback_cfg, &params, x,
                                             tokens, &hybrid_state,
                                             hybrid) != 0) {
                status = SSM_ERR_INVALID;
            }
            fallback_cfg.attention_mix = 0.0;
            if (status == 0 &&
                wubu_ball_ssm_forward_recurrent(&fallback_cfg, &params, x,
                                                tokens, &recurrent_state,
                                                recurrent) != 0) {
                status = SSM_ERR_INVALID;
            }
            if (status == 0 &&
                ssm_max_abs_difference(hybrid, recurrent, 8u) > 1e-12) {
                status = SSM_ERR_DIVERGED;
            }
            wubu_ball_ssm_state_free(&hybrid_state);
            wubu_ball_ssm_state_free(&recurrent_state);
        }
    }
    wubu_ball_ssm_params_free(&set);
    (void)max_norm;
    return status == 0 ? 0 : -1;
}

static int ssm_self_test_long_context(void)
{
    WuBuBallSsmCfg cfg = ssm_self_test_cfg(2u);
    cfg.chunk_size = 64u;
    const size_t tokens = 65536u;
    size_t span = tokens * (size_t)cfg.dim;
    double *x = (double *)malloc(span * sizeof(double));
    double *recurrent = (double *)malloc(span * sizeof(double));
    double *parallel = (double *)malloc(span * sizeof(double));
    if (!x || !recurrent || !parallel) {
        free(x); free(recurrent); free(parallel);
        return -1;
    }
    for (size_t token = 0; token < tokens; token++) {
        for (uint32_t index = 0; index < cfg.dim; index++) {
            x[token * cfg.dim + index] =
                0.05 * ssm_self_test_value(token, index);
        }
    }
    const uint64_t parity_seeds[] = {41u, 53u, 67u};
    int status = SSM_STATUS_OK;
    for (size_t seed_index = 0;
         seed_index < sizeof(parity_seeds) / sizeof(parity_seeds[0]) &&
         status == 0;
         seed_index++) {
        WuBuBallSsmParamSet set;
        if (wubu_ball_ssm_params_init(&cfg, &set,
                                      parity_seeds[seed_index]) != 0) {
            status = SSM_ERR_INVALID;
            break;
        }
        WuBuBallSsmParams params = wubu_ball_ssm_params_view(&set);
        WuBuBallSsmState state;
        if (wubu_ball_ssm_state_init(&state, &cfg) != 0) {
            status = SSM_ERR_OVERFLOW;
            wubu_ball_ssm_params_free(&set);
            break;
        }
        status = wubu_ball_ssm_forward_recurrent(&cfg, &params, x, tokens,
                                                 &state, recurrent);
        if (status == 0) {
            status = wubu_ball_ssm_forward_parallel(&cfg, &params, x, tokens,
                                                    NULL, parallel, NULL);
        }
        if (status == 0) {
            double error = ssm_max_abs_difference(recurrent, parallel, span);
            if (error > 1e-5) status = SSM_ERR_DIVERGED;
        }
        wubu_ball_ssm_state_free(&state);
        wubu_ball_ssm_params_free(&set);
    }
    free(x);
    free(recurrent);
    free(parallel);

    /* Context-length sweep: fixed memory, RoPE scaling, bounded drift. */
    if (status == 0) {
        WuBuBallSsmCfg sweep_cfg = ssm_self_test_cfg(2u);
        sweep_cfg.contraction_min = 0.95;
        sweep_cfg.contraction_max = 0.98;
        sweep_cfg.decay_min = 0.95;
        sweep_cfg.decay_max = 0.99;
        const uint64_t sweep_seeds[] = {43u, 59u};
        const size_t lengths[3] = {32768u, 131072u, 1048576u};
        for (size_t seed_index = 0;
             seed_index < sizeof(sweep_seeds) / sizeof(sweep_seeds[0]) &&
             status == 0;
             seed_index++) {
            WuBuBallSsmParamSet sweep_set;
            if (wubu_ball_ssm_params_init(&sweep_cfg, &sweep_set,
                                          sweep_seeds[seed_index]) != 0) {
                status = SSM_ERR_INVALID;
                break;
            }
            WuBuBallSsmParams sweep_params =
                wubu_ball_ssm_params_view(&sweep_set);
            WuBuBallSsmContextPoint points[3];
            if (wubu_ball_ssm_context_sweep(&sweep_cfg, &sweep_params,
                                            lengths, 3u, points) != 0) {
                status = SSM_ERR_DIVERGED;
            }
            for (size_t item = 0; item < 3u && status == 0; item++) {
                if (points[item].state_bytes > 2u * 1024u * 1024u ||
                    points[item].peak_state_bytes != points[item].state_bytes) {
                    status = SSM_ERR_OVERFLOW;
                    break;
                }
                if (item > 0u &&
                    (points[item].state_bytes != points[0].state_bytes ||
                     points[item].working_bytes != points[0].working_bytes)) {
                    status = SSM_ERR_DIVERGED;
                    break;
                }
                if (!isfinite(points[item].state_norm) ||
                    !isfinite(points[item].state_drift) ||
                    !isfinite(points[item].norm_drift) ||
                    !isfinite(points[item].position_angle) ||
                    !isfinite(points[item].rope_frequency) ||
                    !isfinite(points[item].rope_radius) ||
                    !isfinite(points[item].elapsed_seconds) ||
                    !isfinite(points[item].tokens_per_second)) {
                    status = SSM_ERR_NONFINITE;
                    break;
                }
                if (points[item].state_drift > 0.05 ||
                    points[item].norm_drift > 0.05) {
                    status = SSM_ERR_DIVERGED;
                    break;
                }
                if (!(points[item].rope_frequency > 0.0) ||
                    fabs(points[item].rope_radius - 1.0) > 1e-9 ||
                    points[item].position_angle < 0.0 ||
                    points[item].tokens_per_second < 0.0) {
                    status = SSM_ERR_DIVERGED;
                    break;
                }
                if (item > 0u && (points[item].position_angle <
                                  points[item - 1u].position_angle ||
                                  points[item].elapsed_seconds <
                                  points[item - 1u].elapsed_seconds)) {
                    status = SSM_ERR_DIVERGED;
                    break;
                }
            }
            wubu_ball_ssm_params_free(&sweep_set);
        }
        if (status == 0) {
            WuBuBallSsmCfg compact_cfg = sweep_cfg;
            compact_cfg.max_context = compact_cfg.train_context;
            double long_frequency =
                wubu_ball_ssm_rope_frequency(&sweep_cfg, 0u, 1u);
            double base_frequency =
                wubu_ball_ssm_rope_frequency(&compact_cfg, 0u, 1u);
            if (!(long_frequency > 0.0) ||
                long_frequency > base_frequency + 1e-15) {
                status = SSM_ERR_DIVERGED;
            }
        }
    }
    return status == 0 ? 0 : -1;
}

static int ssm_self_test_streaming_hybrid(void)
{
    WuBuBallSsmCfg cfg = ssm_self_test_cfg(4u);
    cfg.attention_mix = 0.4;
    cfg.attention_window = 5u;
    WuBuBallSsmParamSet set;
    if (wubu_ball_ssm_params_init(&cfg, &set, 71u) != 0) return -1;
    WuBuBallSsmParams params = wubu_ball_ssm_params_view(&set);
    const size_t tokens = 17u;
    const size_t span = tokens * (size_t)cfg.dim;
    double *x = (double *)malloc(span * sizeof(double));
    double *recurrent = (double *)malloc(span * sizeof(double));
    double *attention = (double *)malloc(span * sizeof(double));
    double *hybrid = (double *)malloc(span * sizeof(double));
    double *expected = (double *)malloc(span * sizeof(double));
    if (!x || !recurrent || !attention || !hybrid || !expected) {
        free(x); free(recurrent); free(attention); free(hybrid);
        free(expected);
        wubu_ball_ssm_params_free(&set);
        return -1;
    }
    for (size_t token = 0; token < tokens; token++) {
        for (uint32_t index = 0; index < cfg.dim; index++) {
            x[token * cfg.dim + index] =
                0.2 * ssm_self_test_value(token, index);
        }
    }
    WuBuBallSsmState state;
    int ok = wubu_ball_ssm_state_init(&state, &cfg) == 0;
    WuBuBallSsmCfg recurrent_cfg = cfg;
    recurrent_cfg.attention_mix = 0.0;
    if (ok) {
        ok = wubu_ball_ssm_forward_recurrent(&recurrent_cfg, &params, x,
                                             tokens, &state, recurrent) == 0;
    }
    if (ok) {
        ok = wubu_ball_ssm_local_attention(&cfg, x, tokens, attention) == 0;
    }
    if (ok) {
        wubu_ball_ssm_state_reset(&state, &cfg);
        ok = wubu_ball_ssm_hybrid_forward(&cfg, &params, x, tokens,
                                          &state, hybrid) == 0;
    }
    if (ok) {
        for (size_t index = 0; index < span; index++) {
            expected[index] = 0.6 * recurrent[index] +
                              0.4 * attention[index];
        }
        if (ssm_max_abs_difference(hybrid, expected, span) > 1e-12) ok = 0;
    }
    /* Unstable attention values must fall back to the recurrent branch. */
    if (ok) {
        for (size_t index = 0; index < span; index++) {
            x[index] = (index & 1u) ? -20.0 : 20.0;
        }
        wubu_ball_ssm_state_reset(&state, &cfg);
        double *hybrid_bad = (double *)malloc(span * sizeof(double));
        double *recurrent_bad = (double *)malloc(span * sizeof(double));
        if (!hybrid_bad || !recurrent_bad) {
            ok = 0;
        } else {
            int status = wubu_ball_ssm_hybrid_forward(
                &cfg, &params, x, tokens, &state, hybrid_bad);
            wubu_ball_ssm_state_reset(&state, &cfg);
            if (status == 0) {
                status = wubu_ball_ssm_forward_recurrent(
                    &cfg, &params, x, tokens, &state, recurrent_bad);
            }
            if (status != 0 ||
                ssm_max_abs_difference(hybrid_bad, recurrent_bad, span) >
                    1e-12) {
                ok = 0;
            }
        }
        free(hybrid_bad);
        free(recurrent_bad);
    }
    /* In-place rotary rotation must match the out-of-place reference. */
    if (ok) {
        double tangent[4] = {0.12, -0.07, 0.03, 0.09};
        double rotated[4];
        double inplace[4];
        memcpy(inplace, tangent, sizeof(tangent));
        ok = wubu_ball_ssm_gyrorope_tangent(&cfg, tangent, 4096u,
                                            rotated) == 0 &&
             wubu_ball_ssm_gyrorope_tangent(&cfg, inplace, 4096u,
                                            inplace) == 0 &&
             ssm_max_abs_difference(rotated, inplace, 4u) < 1e-15;
    }
    wubu_ball_ssm_state_free(&state);
    free(x); free(recurrent); free(attention); free(hybrid); free(expected);
    wubu_ball_ssm_params_free(&set);
    return ok ? 0 : -1;
}

int wubu_ball_ssm_self_test(void)
{
    if (ssm_self_test_boundaries() != 0) return -1;
    if (ssm_self_test_oracles() != 0) return -1;
    if (ssm_self_test_quantization() != 0) return -1;
    if (ssm_self_test_fuzz() != 0) return -1;
    if (ssm_self_test_stability() != 0) return -1;
    if (ssm_self_test_long_context() != 0) return -1;
    if (ssm_self_test_streaming_hybrid() != 0) return -1;
    return 0;
}
