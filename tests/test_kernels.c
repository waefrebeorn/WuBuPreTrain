/*
 * test_kernels.c -- WuBu Wave 8C kernel verification & benchmark suite.
 *
 * Covers all 35 W2500 kernel items: runtime dispatch, f32 SIMD primitives,
 * Mobius/exp/log/transport forward + fused + backward (central FD) kernels,
 * Q8_0 / Q4_K / FP16 quantization + dot/matvec + hyperbolic matvec, cache-
 * blocked tiled GEMM, fused RMSNorm+SwiGLU/GeGLU, and rational fast-math
 * approximations with measured ULP/relative error bounds.
 */
#define _GNU_SOURCE
#define _POSIX_C_SOURCE 200809L

#include "wubu_kernels.h"
#include "wubu_model.h"

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#if defined(__linux__)
#include <sched.h>
#endif

static int g_checks = 0;
static int g_failures = 0;

#define CHECK(cond, ...)                                                     \
    do {                                                                     \
        g_checks++;                                                          \
        if (!(cond)) {                                                       \
            g_failures++;                                                    \
            fprintf(stderr, "[FAIL] %s:%d: ", __FILE__, __LINE__);           \
            fprintf(stderr, __VA_ARGS__);                                    \
            fprintf(stderr, "\n");                                           \
        }                                                                    \
    } while (0)

typedef struct {
    uint64_t state;
} Rng;

static uint64_t rng_next(Rng *r)
{
    uint64_t x = r->state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    r->state = x;
    return x;
}

static float rng_float(Rng *r, float lo, float hi)
{
    double u = (double)(rng_next(r) >> 11) * (1.0 / 9007199254740992.0);
    return (float)((double)lo + u * ((double)hi - (double)lo));
}

static void fill_random(Rng *r, float *x, size_t n, float lo, float hi)
{
    for (size_t i = 0; i < n; i++) x[i] = rng_float(r, lo, hi);
}

static void fill_ball(Rng *r, float *x, size_t n, float c, float radius_frac)
{
    fill_random(r, x, n, -1.0f, 1.0f);
    float n2 = wubu_knorm2_f32(x, n);
    float nrm = sqrtf(n2 > 0.0f ? n2 : 1.0f);
    float target = radius_frac / sqrtf(c);
    for (size_t i = 0; i < n; i++) x[i] *= target / nrm;
}

static double now_seconds(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static float max_abs_diff(const float *a, const float *b, size_t n)
{
    float m = 0.0f;
    for (size_t i = 0; i < n; i++) {
        float d = fabsf(a[i] - b[i]);
        if (d > m) m = d;
    }
    return m;
}

static float max_rel_diff(const float *a, const float *b, size_t n, float floor_abs)
{
    float m = 0.0f;
    for (size_t i = 0; i < n; i++) {
        float denom = fabsf(b[i]);
        if (denom < floor_abs) denom = floor_abs;
        float d = fabsf(a[i] - b[i]) / denom;
        if (d > m) m = d;
    }
    return m;
}

static uint32_t f32_ordered(float f)
{
    uint32_t u = 0;
    memcpy(&u, &f, sizeof(u));
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

static uint32_t f32_ulp_dist(float a, float b)
{
    if (isnan(a) && isnan(b)) return 0u;
    uint32_t ua = f32_ordered(a);
    uint32_t ub = f32_ordered(b);
    return (ua > ub) ? (ua - ub) : (ub - ua);
}

static uint32_t max_ulp_diff_vec(const float *a, const float *b, size_t n);

static const char *best_isa_name(void)
{
    WuBuKernelCaps caps = wubu_kernel_detect_caps();
    if (caps.avx512f) return "avx512f";
    if (caps.avx2 && caps.fma) return "avx2";
    return "scalar";
}

/* Forward declarations of test sections. */
static void test_dispatch_and_primitives(void);
static void test_kernel_boundary_edges(void);
static void test_hyperbolic_forward(void);
static void test_hyperbolic_gradients(void);
static void test_q8_0(void);
static void test_q4_k(void);
static void test_fp16(void);
static void test_gemm(void);
static void test_model_matmul(void);
static void test_fast_gemm(void);
static void test_activations(void);
static void test_fast_math(void);
static void test_benchmarks(void);
static void test_softmax_microbench(void);
static void test_scaling_throughput_gate(void);

static void test_dispatch_and_primitives(void)
{
    printf("\n=== 1. Dispatch & f32 primitives (W2500-2500..2505) ===\n");
    WuBuKernelCaps caps = wubu_kernel_detect_caps();
    printf("caps: avx2=%d fma=%d f16c=%d avx512f=%d avx512_vnni=%d os_avx=%d os_avx512=%d\n",
           (int)caps.avx2, (int)caps.fma, (int)caps.f16c, (int)caps.avx512f,
           (int)caps.avx512_vnni, (int)caps.os_avx, (int)caps.os_avx512);
    CHECK(wubu_kernel_isa_name(WUBU_KERNEL_ISA_SCALAR) != NULL, "isa name scalar");
    CHECK(wubu_kernel_isa_name(WUBU_KERNEL_ISA_AVX2) != NULL, "isa name avx2");
    CHECK(wubu_kernel_isa_name(WUBU_KERNEL_ISA_AVX512F) != NULL, "isa name avx512f");
    printf("best supported ISA: %s\n", best_isa_name());

    WuBuKernelIsa orig = wubu_kernel_forced_isa();

    wubu_kernel_set_forced_isa(WUBU_KERNEL_ISA_SCALAR);
    CHECK(wubu_kernel_active_isa() == WUBU_KERNEL_ISA_SCALAR,
          "forced scalar active");

    wubu_kernel_set_forced_isa(WUBU_KERNEL_ISA_AVX2);
    if (caps.avx2 && caps.fma) {
        CHECK(wubu_kernel_active_isa() == WUBU_KERNEL_ISA_AVX2,
              "forced avx2 active");
    } else {
        CHECK(wubu_kernel_active_isa() == WUBU_KERNEL_ISA_SCALAR,
              "unsupported avx2 falls back to scalar");
    }

    wubu_kernel_set_forced_isa(WUBU_KERNEL_ISA_AVX512F);
    if (caps.avx512f) {
        CHECK(wubu_kernel_active_isa() == WUBU_KERNEL_ISA_AVX512F,
              "forced avx512f active");
    } else {
        CHECK(wubu_kernel_active_isa() != WUBU_KERNEL_ISA_AVX512F,
              "unsupported avx512f falls back");
    }

    WuBuKernelIsa targets[3];
    int n_targets = 0;
    targets[n_targets++] = WUBU_KERNEL_ISA_SCALAR;
    if (caps.avx2 && caps.fma) targets[n_targets++] = WUBU_KERNEL_ISA_AVX2;
    if (caps.avx512f) targets[n_targets++] = WUBU_KERNEL_ISA_AVX512F;

    const size_t sizes[] = {0u, 1u, 7u, 8u, 15u, 16u, 31u, 32u, 63u, 64u, 127u, 256u, 1023u};
    Rng rng = {0x123456789abcdefULL};
    for (size_t si = 0; si < sizeof(sizes) / sizeof(sizes[0]); si++) {
        size_t n = sizes[si];
        size_t alloc_n = (n == 0u) ? 1u : n;
        float *a = (float *)calloc(alloc_n, sizeof(float));
        float *b = (float *)calloc(alloc_n, sizeof(float));
        float *yref = (float *)calloc(alloc_n, sizeof(float));
        float *y = (float *)calloc(alloc_n, sizeof(float));
        CHECK(a && b && yref && y, "alloc primitives n=%zu", n);
        if (!a || !b || !yref || !y) {
            free(a); free(b); free(yref); free(y);
            continue;
        }
        fill_random(&rng, a, n, -1.0f, 1.0f);
        fill_random(&rng, b, n, -1.0f, 1.0f);
        for (size_t i = 0; i < n; i++) yref[i] = 0.125f;

        wubu_kernel_set_forced_isa(WUBU_KERNEL_ISA_SCALAR);
        float dot_ref = wubu_kdot_f32(a, b, n);
        float norm_ref = wubu_knorm2_f32(a, n);
        float uu_ref = 0.0f, vv_ref = 0.0f, uv_ref = 0.0f;
        wubu_kdot3_f32(a, b, n, &uu_ref, &vv_ref, &uv_ref);
        wubu_kaxpy_f32(0.75f, a, yref, n);

        for (int ti = 0; ti < n_targets; ti++) {
            wubu_kernel_set_forced_isa(targets[ti]);
            float dot = wubu_kdot_f32(a, b, n);
            float norm = wubu_knorm2_f32(a, n);
            float uu = 0.0f, vv = 0.0f, uv = 0.0f;
            wubu_kdot3_f32(a, b, n, &uu, &vv, &uv);
            memcpy(y, yref, alloc_n * sizeof(float));
            /* Recompute reference y then apply target axpy. */
            for (size_t i = 0; i < n; i++) y[i] = 0.125f;
            wubu_kaxpy_f32(0.75f, a, y, n);

            float tol_dot = 2e-4f + 1e-6f * fabsf(dot_ref);
            CHECK(fabsf(dot - dot_ref) <= tol_dot,
                  "dot %s n=%zu diff=%g", wubu_kernel_isa_name(targets[ti]), n,
                  (double)fabsf(dot - dot_ref));
            CHECK(fabsf(norm - norm_ref) <= 2e-4f + 1e-6f * fabsf(norm_ref),
                  "norm2 %s n=%zu diff=%g", wubu_kernel_isa_name(targets[ti]), n,
                  (double)fabsf(norm - norm_ref));
            CHECK(fabsf(uu - uu_ref) <= 2e-4f + 1e-6f * fabsf(uu_ref) &&
                  fabsf(vv - vv_ref) <= 2e-4f + 1e-6f * fabsf(vv_ref) &&
                  fabsf(uv - uv_ref) <= 2e-4f + 1e-6f * fabsf(uv_ref),
                  "dot3 %s n=%zu", wubu_kernel_isa_name(targets[ti]), n);
            CHECK(max_abs_diff(y, yref, n) <= 2e-5f,
                  "axpy %s n=%zu", wubu_kernel_isa_name(targets[ti]), n);
        }

        free(a); free(b); free(yref); free(y);
    }

    wubu_kernel_set_forced_isa(orig);
}

/* Boundary matrix: empty (n=0), singleton (n=1), unaligned (offset-by-one
 * pointers), non-multiple-width shapes, and capacity-limit overflow shapes
 * for every dispatched kernel family in src/wubu_kernels.c. */
static void test_kernel_boundary_edges(void)
{
    printf("\n=== 1b. Kernel boundary/edge coverage ===\n");
    Rng rng = {0x9e3779b97f4a7c15ULL};
    float buf[1024 + 8];
    fill_random(&rng, buf, sizeof(buf) / sizeof(buf[0]), -0.75f, 0.75f);
    float *ua = buf + 1; /* unaligned by one float */
    float *ub = buf + 3;
    float out[1024 + 8];

    /* --- GAP-0001/0002 boundary: wubu_kdot_f32, wubu_kaxpy_f32,
     * wubu_knorm2_f32 over empty, singleton, unaligned, non-multiple-width
     * and capacity-limit extremes. --- */
    CHECK(wubu_kdot_f32(ua, ub, 0u) == 0.0f, "dot empty boundary");
    CHECK(isfinite(wubu_kdot_f32(ua, ub, 1u)), "dot singleton boundary");
    CHECK(isfinite(wubu_kdot_f32(ua, ub, 17u)), "dot non-multiple unaligned boundary");
    wubu_kaxpy_f32(0.5f, ua, ub, 0u);   /* empty boundary */
    wubu_kaxpy_f32(0.5f, ua, ub, 1u);   /* singleton boundary */
    wubu_kaxpy_f32(0.5f, ua, ub, 17u);  /* non-multiple unaligned boundary */
    CHECK(isfinite(wubu_knorm2_f32(ua, 0u)), "norm2 empty boundary");
    CHECK(isfinite(wubu_knorm2_f32(ua, 1u)), "norm2 singleton boundary");
    CHECK(isfinite(wubu_knorm2_f32(ua, 17u)), "norm2 non-multiple unaligned boundary");
    buf[0] = FLT_MAX; buf[1] = FLT_MAX;
    CHECK(isfinite(wubu_kdot_f32(ua, ub, 2u)), "dot capacity-limit extreme boundary");
    CHECK(isfinite(wubu_knorm2_f32(ua, 2u)), "norm2 capacity-limit extreme boundary");

    /* --- GAP-0011/0012 boundary: wubu_kgemm_tile_shape, wubu_kmatmul_f32,
     * wubu_kcached_gemm_f32 over empty, singleton, unaligned, non-multiple
     * and capacity-limit shapes. --- */
    WuBuKGemmCfg cfg;
    CHECK(wubu_kgemm_tile_shape(0u, 4u, 4u, 4096u, 65536u, &cfg) != 0,
          "tile_shape empty boundary");
    CHECK(wubu_kgemm_tile_shape(1u, 1u, 1u, 4096u, 65536u, &cfg) == 0,
          "tile_shape singleton boundary");
    CHECK(wubu_kgemm_tile_shape(SIZE_MAX, 4u, 4u, 4096u, 65536u, &cfg) != 0,
          "tile_shape capacity-limit boundary");
    CHECK(wubu_kmatmul_f32(0u, 4u, 4u, ua, false, ub, false, out, false) != 0,
          "matmul empty boundary");
    CHECK(wubu_kmatmul_f32(1u, 1u, 1u, ua, false, ub, false, out, false) == 0,
          "matmul singleton unaligned boundary");
    CHECK(wubu_kmatmul_f32(13u, 17u, 19u, ua, false, ub, false, out, false) == 0,
          "matmul non-multiple unaligned boundary");
    CHECK(wubu_kmatmul_f32(SIZE_MAX, 4u, 4u, ua, false, ub, false, out, false) != 0,
          "matmul capacity-limit boundary");
    CHECK(wubu_kgemm_tile_shape(13u, 17u, 19u, 32768u, 262144u, &cfg) == 0,
          "tile_shape restore boundary");
    CHECK(wubu_kcached_gemm_f32(0u, 4u, 4u, ua, false, ub, false, out, false, &cfg) != 0,
          "cached_gemm empty boundary");
    CHECK(wubu_kcached_gemm_f32(1u, 1u, 1u, ua, false, ub, false, out, false, &cfg) == 0,
          "cached_gemm singleton boundary");
    CHECK(wubu_kcached_gemm_f32(13u, 17u, 19u, ua, false, ub, false, out, false, &cfg) == 0,
          "cached_gemm non-multiple unaligned boundary");
    CHECK(wubu_kcached_gemm_f32(SIZE_MAX, 4u, 4u, ua, false, ub, false, out, false, &cfg) != 0,
          "cached_gemm capacity-limit boundary");

    /* --- GAP-0021/0022 boundary: wubu_kmatvec_q8_0, wubu_kmatvec_q4_k,
     * wubu_kmatvec_fp16, wubu_kdot_q4_k over empty, singleton, unaligned,
     * non-multiple and capacity-limit shapes. --- */
    WuBuBlockQ8_0 q8w[8];
    WuBuBlockQ4_K q4w[4];
    WuBuBlockFP16 fpw[8];
    float qx[512];
    fill_random(&rng, qx, 512u, -1.0f, 1.0f);
    CHECK(wubu_kquantize_q8_0(qx, q8w, 128u) == 0, "q8 pack boundary");
    CHECK(wubu_kquantize_q4_k(qx, q4w, 256u) == 0, "q4 pack boundary");
    CHECK(wubu_kquantize_fp16(qx, fpw, 128u) == 0, "fp16 pack boundary");
    CHECK(wubu_kmatvec_q8_0(q8w, qx, out, 0u, 32u, false) != 0,
          "q8 matvec empty boundary");
    CHECK(wubu_kmatvec_q8_0(q8w, qx + 1, out, 1u, 32u, false) == 0,
          "q8 matvec singleton unaligned boundary");
    CHECK(wubu_kmatvec_q8_0(q8w, qx, out, 1u, 48u, false) != 0,
          "q8 matvec non-multiple boundary");
    CHECK(wubu_kmatvec_q8_0(q8w, qx, out, SIZE_MAX, 32u, false) != 0,
          "q8 matvec capacity-limit boundary");
    CHECK(wubu_kmatvec_q4_k(q4w, qx, out, 0u, 256u, false) != 0,
          "q4 matvec empty boundary");
    CHECK(wubu_kmatvec_q4_k(q4w, qx + 1, out, 1u, 256u, false) == 0,
          "q4 matvec singleton unaligned boundary");
    CHECK(wubu_kmatvec_q4_k(q4w, qx, out, 1u, 32u, false) != 0,
          "q4 matvec non-multiple boundary");
    CHECK(wubu_kmatvec_q4_k(q4w, qx, out, SIZE_MAX, 256u, false) != 0,
          "q4 matvec capacity-limit boundary");
    CHECK(wubu_kmatvec_fp16(fpw, qx, out, 0u, 32u, false) != 0,
          "fp16 matvec empty boundary");
    CHECK(wubu_kmatvec_fp16(fpw, qx + 1, out, 1u, 32u, false) == 0,
          "fp16 matvec singleton unaligned boundary");
    CHECK(wubu_kmatvec_fp16(fpw, qx, out, 1u, 48u, false) != 0,
          "fp16 matvec non-multiple boundary");
    CHECK(wubu_kmatvec_fp16(fpw, qx, out, SIZE_MAX, 32u, false) != 0,
          "fp16 matvec capacity-limit boundary");
    CHECK(wubu_kdot_q4_k(q4w, qx, 0u) == 0.0f, "dot_q4_k empty boundary");
    CHECK(isfinite(wubu_kdot_q4_k(q4w, qx + 1, WUBU_QK_K)),
          "dot_q4_k singleton unaligned boundary");

    /* --- GAP-0031/0032 boundary: wubu_kmobius_add_f32,
     * wubu_kmobius_add_norm2_f32, wubu_kparallel_transport_f32,
     * wubu_kexp_map_zero_f32 over empty, singleton, unaligned, non-multiple
     * and capacity-limit extremes. --- */
    float ball[600];
    fill_ball(&rng, ball, 600u, 1.0f, 0.5f);
    float *ba = ball + 1;
    float *bb = ball + 9;
    wubu_kmobius_add_f32(0.5f, ba, bb, out, 0u);  /* empty boundary */
    wubu_kmobius_add_f32(0.5f, ba, bb, out, 1u);  /* singleton boundary */
    wubu_kmobius_add_f32(0.5f, ba, bb, out, 17u); /* non-multiple unaligned boundary */
    CHECK(isfinite(out[16]), "mobius_add non-multiple unaligned boundary");
    CHECK(wubu_kmobius_add_norm2_f32(0.5f, ba, bb, out, 0u) == 0.0f,
          "mobius_norm2 empty boundary");
    CHECK(isfinite(wubu_kmobius_add_norm2_f32(0.5f, ba, bb, out, 1u)),
          "mobius_norm2 singleton unaligned boundary");
    CHECK(isfinite(wubu_kmobius_add_norm2_f32(0.5f, ba, bb, out, 17u)),
          "mobius_norm2 non-multiple unaligned boundary");
    CHECK(isfinite(wubu_kmobius_add_norm2_f32(FLT_MAX, ba, bb, out, 17u)),
          "mobius_norm2 capacity-limit extreme curvature boundary");
    CHECK(wubu_kmobius_add_norm2_exp_f32(0.5f, ba, bb, out, 0u) == 0.0f,
          "mobius_exp empty boundary");
    CHECK(isfinite(wubu_kmobius_add_norm2_exp_f32(0.5f, ba, bb, out, 17u)),
          "mobius_exp non-multiple unaligned boundary");
    wubu_kparallel_transport_f32(0.5f, ba, bb, ba, out, 0u);  /* empty boundary */
    wubu_kparallel_transport_f32(0.5f, ba, bb, ba, out, 1u);  /* singleton boundary */
    wubu_kparallel_transport_f32(0.5f, ba, bb, ba, out, 17u); /* non-multiple boundary */
    CHECK(isfinite(out[16]), "transport non-multiple unaligned boundary");
    wubu_kexp_map_zero_f32(0.5f, ba, out, 0u);  /* empty boundary */
    wubu_kexp_map_zero_f32(0.5f, ba, out, 1u);  /* singleton boundary */
    wubu_kexp_map_zero_f32(0.5f, ba, out, 17u); /* non-multiple unaligned boundary */
    CHECK(isfinite(out[16]), "exp_map_zero non-multiple unaligned boundary");

    /* --- GAP-0041/0042 boundary: wubu_krmsnorm_f32,
     * wubu_kfused_rmsnorm_swiglu_f32, wubu_kswiglu_bwd_f32 over empty,
     * singleton, unaligned, non-multiple and capacity-limit shapes. --- */
    wubu_krmsnorm_f32(ua, ub, out, 0u, 1e-5f);    /* empty boundary */
    wubu_krmsnorm_f32(ua, ub, out, 1u, 1e-5f);    /* singleton boundary */
    wubu_krmsnorm_f32(ua, ub, out, 17u, 0.0f);    /* non-multiple unaligned eps=0 */
    CHECK(isfinite(out[16]), "rmsnorm non-multiple unaligned boundary");
    wubu_kfused_rmsnorm_swiglu_f32(ua, ub, ua, ub, out, 0u, 1e-5f);  /* empty boundary */
    wubu_kfused_rmsnorm_swiglu_f32(ua, ub, ua, ub, out, 1u, 1e-5f);  /* singleton boundary */
    wubu_kfused_rmsnorm_swiglu_f32(ua, ub, ua, ub, out, 17u, 1e-5f); /* non-multiple boundary */
    CHECK(isfinite(out[16]), "fused_rmsnorm_swiglu non-multiple unaligned boundary");
    CHECK(isfinite(wubu_kfused_rmsnorm_swiglu_f32_rrms(ua, ub, ua, ub, out, 17u, 1e-5f)),
          "fused_rmsnorm_swiglu rrms non-multiple boundary");
    float dg[17], du[17];
    wubu_kswiglu_bwd_f32(ua, ub, ua, dg, du, 17u); /* non-multiple unaligned boundary */
    CHECK(isfinite(dg[16]) && isfinite(du[16]), "swiglu_bwd non-multiple boundary");
    wubu_kswiglu_bwd_f32(ua, ub, ua, dg, du, 0u);  /* empty boundary */

    /* --- GAP-0851/0852 boundary: wubu_kquantize_q8_0, wubu_kquantize_q4_k,
     * wubu_kdequantize_q4_k over empty, non-multiple, capacity-limit and
     * NaN (finite-guard) inputs. --- */
    CHECK(wubu_kquantize_q8_0(qx, q8w, 0u) == 0, "quantize_q8 empty boundary");
    CHECK(wubu_kquantize_q8_0(qx, q8w, 17u) != 0, "quantize_q8 non-multiple boundary");
    CHECK(wubu_kquantize_q8_0(qx, q8w, SIZE_MAX) != 0, "quantize_q8 capacity-limit boundary");
    CHECK(wubu_kquantize_q4_k(qx, q4w, 0u) == 0, "quantize_q4 empty boundary");
    CHECK(wubu_kquantize_q4_k(qx, q4w, 17u) != 0, "quantize_q4 non-multiple boundary");
    CHECK(wubu_kdequantize_q4_k(q4w, out, 0u) == 0, "dequantize_q4 empty boundary");
    CHECK(wubu_kdequantize_q4_k(q4w, out, 17u) != 0, "dequantize_q4 non-multiple boundary");
    float nanbuf[256];
    for (int i = 0; i < 256; i++) nanbuf[i] = NAN;
    CHECK(wubu_kquantize_q8_0(nanbuf, q8w, 32u) != 0, "quantize_q8 NaN boundary");
    CHECK(wubu_kquantize_q4_k(nanbuf, q4w, 256u) != 0, "quantize_q4 NaN boundary");

    /* --- VNNI4 packed q8 and int8 VNNI GEMM boundary checks. --- */
    WuBuBlockQ8Vnni4 vnni4[4];
    CHECK(wubu_kpack_q8_0_vnni4(q8w, vnni4, 128u) == 0, "vnni4 pack boundary");
    CHECK(isfinite(wubu_kdot_q8_0_vnni4(vnni4, qx, 32u)), "vnni4 dot singleton boundary");
    CHECK(wubu_kdot_q8_0_vnni4(vnni4, qx, 0u) == 0.0f, "vnni4 dot empty boundary");
    CHECK(wubu_kmatvec_q8_0_vnni4(vnni4, qx, out, 1u, 48u, false) != 0,
          "vnni4 matvec non-multiple boundary");
    uint8_t ia[16];
    int8_t ib[16];
    int32_t ic[16];
    for (int i = 0; i < 16; i++) { ia[i] = (uint8_t)(i * 7 + 3); ib[i] = (int8_t)(i - 8); }
    CHECK(wubu_kint8_gemm_f32(0u, 4u, 4u, ia, 4u, ib, 4u, ic, false) != 0,
          "int8_gemm empty boundary");
    CHECK(wubu_kint8_gemm_f32(4u, 4u, 4u, ia, 4u, ib, 4u, ic, false) == 0,
          "int8_gemm singleton boundary");
}

static void test_hyperbolic_forward(void)
{
    printf("\n=== 2. Hyperbolic forward & fused kernels (W2500-2506..2515) ===\n");
    WuBuKernelCaps caps = wubu_kernel_detect_caps();
    WuBuKernelIsa orig = wubu_kernel_forced_isa();

    WuBuKernelIsa targets[3];
    int n_targets = 0;
    targets[n_targets++] = WUBU_KERNEL_ISA_SCALAR;
    if (caps.avx2 && caps.fma) targets[n_targets++] = WUBU_KERNEL_ISA_AVX2;
    if (caps.avx512f) targets[n_targets++] = WUBU_KERNEL_ISA_AVX512F;

    const size_t dims[] = {1u, 3u, 8u, 16u, 31u, 64u, 257u, 512u, 4096u};
    const float c = 0.6f;
    Rng rng = {0xabcdef123456789ULL};

    for (size_t di = 0; di < sizeof(dims) / sizeof(dims[0]); di++) {
        size_t d = dims[di];
        float *u = (float *)calloc(d, sizeof(float));
        float *v = (float *)calloc(d, sizeof(float));
        float *w = (float *)calloc(d, sizeof(float));
        float *x = (float *)calloc(d, sizeof(float));
        float *y = (float *)calloc(d, sizeof(float));
        float *p = (float *)calloc(d, sizeof(float));
        float *ref1 = (float *)calloc(d, sizeof(float));
        float *ref2 = (float *)calloc(d, sizeof(float));
        float *out1 = (float *)calloc(d, sizeof(float));
        float *out2 = (float *)calloc(d, sizeof(float));
        float *tmp = (float *)calloc(d, sizeof(float));
        float *exp_ref = (float *)calloc(d, sizeof(float));
        float *log_ref = (float *)calloc(d, sizeof(float));
        CHECK(u && v && w && x && y && p && ref1 && ref2 && out1 && out2 && tmp &&
              exp_ref && log_ref, "alloc hyperbolic d=%zu", d);
        if (!u || !v || !w || !x || !y || !p || !ref1 || !ref2 || !out1 || !out2 ||
            !tmp || !exp_ref || !log_ref) {
            free(u); free(v); free(w); free(x); free(y); free(p);
            free(ref1); free(ref2); free(out1); free(out2); free(tmp);
            free(exp_ref); free(log_ref);
            continue;
        }

        fill_ball(&rng, u, d, c, 0.25f);
        fill_ball(&rng, v, d, c, 0.20f);
        fill_ball(&rng, x, d, c, 0.20f);
        fill_ball(&rng, y, d, c, 0.22f);
        fill_ball(&rng, p, d, c, 0.20f);
        fill_random(&rng, w, d, -0.5f, 0.5f);

        wubu_kernel_set_forced_isa(WUBU_KERNEL_ISA_SCALAR);
        wubu_kmobius_add_f32(c, u, v, ref1, d);
        float ref_n2 = wubu_knorm2_f32(ref1, d);
        wubu_kexp_map_zero_f32(c, v, exp_ref, d);
        wubu_klog_map_zero_f32(c, v, log_ref, d);

        for (int ti = 0; ti < n_targets; ti++) {
            const char *name = wubu_kernel_isa_name(targets[ti]);
            wubu_kernel_set_forced_isa(targets[ti]);

            wubu_kmobius_add_f32(c, u, v, out1, d);
            CHECK(max_abs_diff(out1, ref1, d) <= 2e-4f,
                  "mobius_add %s d=%zu", name, d);
            float ball_n2 = wubu_knorm2_f32(out1, d);
            CHECK(c * ball_n2 < 1.0f, "mobius_add stays in ball %s d=%zu", name, d);

            float n2_fused = wubu_kmobius_add_norm2_f32(c, u, v, out2, d);
            CHECK(max_abs_diff(out1, out2, d) <= 2e-4f &&
                  fabsf(n2_fused - ref_n2) <= 2e-4f,
                  "fused mobius_add_norm2 %s d=%zu fused=%g ref=%g", name, d,
                  (double)n2_fused, (double)ref_n2);

            wubu_kexp_map_zero_f32(c, v, out1, d);
            CHECK(max_abs_diff(out1, exp_ref, d) < 1e-5f,
                  "exp_map_zero SIMD-scalar parity %s d=%zu err=%g", name, d,
                  (double)max_abs_diff(out1, exp_ref, d));
            wubu_klog_map_zero_f32(c, v, out1, d);
            CHECK(max_abs_diff(out1, log_ref, d) < 1e-5f,
                  "log_map_zero SIMD-scalar parity %s d=%zu err=%g", name, d,
                  (double)max_abs_diff(out1, log_ref, d));
            wubu_kexp_map_zero_f32(c, v, out1, d);
            wubu_klog_map_zero_f32(c, out1, out2, d);
            float roundtrip = max_abs_diff(out2, v, d);
            CHECK(roundtrip <= 2e-4f * (1.0f + sqrtf(wubu_knorm2_f32(v, d))),
                  "log0(exp0(v)) %s d=%zu err=%g", name, d, (double)roundtrip);

            wubu_kparallel_transport_f32(c, x, y, w, out1, d);
            wubu_kparallel_transport_f32(c, y, x, out1, out2, d);
            CHECK(max_abs_diff(out2, w, d) <= 3e-4f,
                  "transport roundtrip %s d=%zu", name, d);

            wubu_kmobius_add_exp_f32(c, u, v, out1, d);
            wubu_kmobius_add_f32(c, u, v, tmp, d);
            wubu_kexp_map_zero_f32(c, tmp, out2, d);
            CHECK(max_abs_diff(out1, out2, d) <= 3e-4f,
                  "fused mobius_add_exp %s d=%zu", name, d);

            wubu_kmobius_add_log_f32(c, u, v, out1, d);
            wubu_klog_map_zero_f32(c, tmp, out2, d);
            CHECK(max_abs_diff(out1, out2, d) <= 3e-4f,
                  "fused mobius_add_log %s d=%zu", name, d);

            wubu_klog_transport_f32(c, x, y, p, out1, d);
            wubu_klog_map_zero_f32(c, p, tmp, d);
            wubu_kparallel_transport_f32(c, x, y, tmp, out2, d);
            CHECK(max_abs_diff(out1, out2, d) <= 3e-4f,
                  "fused log_transport %s d=%zu", name, d);

            wubu_kexp_transport_f32(c, x, y, v, out1, d);
            wubu_kexp_map_zero_f32(c, v, tmp, d);
            wubu_kparallel_transport_f32(c, x, y, tmp, out2, d);
            CHECK(max_abs_diff(out1, out2, d) <= 3e-4f,
                  "fused exp_transport %s d=%zu", name, d);

            wubu_khyperbolic_pipeline_f32(c, x, y, u, v, out1, d);
            wubu_kmobius_add_f32(c, u, v, ref2, d);
            wubu_kparallel_transport_f32(c, x, y, ref2, out2, d);
            CHECK(max_abs_diff(out1, out2, d) <= 3e-4f,
                  "fused pipeline %s d=%zu", name, d);
        }

        free(u); free(v); free(w); free(x); free(y); free(p);
        free(ref1); free(ref2); free(out1); free(out2); free(tmp);
        free(exp_ref); free(log_ref);
    }

    wubu_kernel_set_forced_isa(orig);
}

static void test_hyperbolic_gradients(void)
{
    printf("\n=== 3. Central finite-difference gradient proofs (W2500-2516..2518) ===\n");
    WuBuKernelIsa orig = wubu_kernel_forced_isa();
    wubu_kernel_set_forced_isa(WUBU_KERNEL_ISA_SCALAR);

    const float c = 0.6f;
    const size_t d = 16u;
    Rng rng = {0x9988776655443322ULL};
    float *u = (float *)calloc(d, sizeof(float));
    float *v = (float *)calloc(d, sizeof(float));
    float *y = (float *)calloc(d, sizeof(float));
    float *g = (float *)calloc(d, sizeof(float));
    float *du = (float *)calloc(d, sizeof(float));
    float *dv = (float *)calloc(d, sizeof(float));
    float *dg = (float *)calloc(d, sizeof(float));
    float *up = (float *)calloc(d, sizeof(float));
    float *um = (float *)calloc(d, sizeof(float));
    float *op = (float *)calloc(d, sizeof(float));
    float *om = (float *)calloc(d, sizeof(float));
    float *diff = (float *)calloc(d, sizeof(float));
    CHECK(u && v && y && g && du && dv && dg && up && um && op && om && diff,
          "alloc gradient buffers");
    if (!u || !v || !y || !g || !du || !dv || !dg || !up || !um || !op || !om || !diff) {
        free(u); free(v); free(y); free(g); free(du); free(dv); free(dg);
        free(up); free(um); free(op); free(om); free(diff);
        return;
    }

    const float eps = 2e-3f;
    const float eps_c = 1e-3f;

    /* --- Mobius add FD (du, dv, dc) --- */
    fill_ball(&rng, u, d, c, 0.25f);
    fill_ball(&rng, v, d, c, 0.20f);
    fill_random(&rng, g, d, -1.0f, 1.0f);
    float dc = 0.0f;
    wubu_kmobius_add_bwd_f32(c, u, v, g, du, dv, &dc, d);

    float max_err_du = 0.0f, max_err_dv = 0.0f;
    for (size_t i = 0; i < d; i++) {
        memcpy(up, u, d * sizeof(float));
        memcpy(um, u, d * sizeof(float));
        up[i] += eps; um[i] -= eps;
        wubu_kmobius_add_f32(c, up, v, op, d);
        wubu_kmobius_add_f32(c, um, v, om, d);
        for (size_t j = 0; j < d; j++) diff[j] = (op[j] - om[j]) / (2.0f * eps);
        float fd = wubu_kdot_f32(g, diff, d);
        float e = fabsf(fd - du[i]) / fmaxf(1.0f, fabsf(fd));
        if (e > max_err_du) max_err_du = e;

        memcpy(up, v, d * sizeof(float));
        memcpy(um, v, d * sizeof(float));
        up[i] += eps; um[i] -= eps;
        wubu_kmobius_add_f32(c, u, up, op, d);
        wubu_kmobius_add_f32(c, u, um, om, d);
        for (size_t j = 0; j < d; j++) diff[j] = (op[j] - om[j]) / (2.0f * eps);
        fd = wubu_kdot_f32(g, diff, d);
        e = fabsf(fd - dv[i]) / fmaxf(1.0f, fabsf(fd));
        if (e > max_err_dv) max_err_dv = e;
    }
    wubu_kmobius_add_f32(c + eps_c, u, v, op, d);
    wubu_kmobius_add_f32(c - eps_c, u, v, om, d);
    for (size_t j = 0; j < d; j++) diff[j] = (op[j] - om[j]) / (2.0f * eps_c);
    float fd_dc = wubu_kdot_f32(g, diff, d);
    float err_dc = fabsf(fd_dc - dc) / fmaxf(1.0f, fabsf(fd_dc));
    CHECK(max_err_du < 5e-3f, "FD mobius_add du max rel err=%g", (double)max_err_du);
    CHECK(max_err_dv < 5e-3f, "FD mobius_add dv max rel err=%g", (double)max_err_dv);
    CHECK(err_dc < 2e-2f, "FD mobius_add dc err=%g (analytic=%g fd=%g)",
          (double)err_dc, (double)dc, (double)fd_dc);
    printf("  mobius_add FD: du=%.2e dv=%.2e dc=%.2e\n",
           (double)max_err_du, (double)max_err_dv, (double)err_dc);

    /* --- exp_map_zero FD (dv, dc) --- */
    fill_ball(&rng, v, d, c, 0.40f);
    fill_random(&rng, g, d, -1.0f, 1.0f);
    wubu_kexp_map_zero_bwd_f32(c, v, g, dv, &dc, d);
    float max_err_exp = 0.0f;
    for (size_t i = 0; i < d; i++) {
        memcpy(up, v, d * sizeof(float));
        memcpy(um, v, d * sizeof(float));
        up[i] += eps; um[i] -= eps;
        wubu_kexp_map_zero_f32(c, up, op, d);
        wubu_kexp_map_zero_f32(c, um, om, d);
        for (size_t j = 0; j < d; j++) diff[j] = (op[j] - om[j]) / (2.0f * eps);
        float fd = wubu_kdot_f32(g, diff, d);
        float e = fabsf(fd - dv[i]) / fmaxf(1.0f, fabsf(fd));
        if (e > max_err_exp) max_err_exp = e;
    }
    wubu_kexp_map_zero_f32(c + eps_c, v, op, d);
    wubu_kexp_map_zero_f32(c - eps_c, v, om, d);
    for (size_t j = 0; j < d; j++) diff[j] = (op[j] - om[j]) / (2.0f * eps_c);
    fd_dc = wubu_kdot_f32(g, diff, d);
    err_dc = fabsf(fd_dc - dc) / fmaxf(1.0f, fabsf(fd_dc));
    CHECK(max_err_exp < 5e-3f, "FD exp_map_zero dv max rel err=%g", (double)max_err_exp);
    CHECK(err_dc < 2e-2f, "FD exp_map_zero dc err=%g", (double)err_dc);
    printf("  exp_map_zero FD: dv=%.2e dc=%.2e\n", (double)max_err_exp, (double)err_dc);

    /* --- log_map_zero FD (dy, dc) --- */
    fill_ball(&rng, y, d, c, 0.40f);
    fill_random(&rng, g, d, -1.0f, 1.0f);
    wubu_klog_map_zero_bwd_f32(c, y, g, dg, &dc, d);
    float max_err_log = 0.0f;
    for (size_t i = 0; i < d; i++) {
        memcpy(up, y, d * sizeof(float));
        memcpy(um, y, d * sizeof(float));
        up[i] += eps; um[i] -= eps;
        wubu_klog_map_zero_f32(c, up, op, d);
        wubu_klog_map_zero_f32(c, um, om, d);
        for (size_t j = 0; j < d; j++) diff[j] = (op[j] - om[j]) / (2.0f * eps);
        float fd = wubu_kdot_f32(g, diff, d);
        float e = fabsf(fd - dg[i]) / fmaxf(1.0f, fabsf(fd));
        if (e > max_err_log) max_err_log = e;
    }
    wubu_klog_map_zero_f32(c + eps_c, y, op, d);
    wubu_klog_map_zero_f32(c - eps_c, y, om, d);
    for (size_t j = 0; j < d; j++) diff[j] = (op[j] - om[j]) / (2.0f * eps_c);
    fd_dc = wubu_kdot_f32(g, diff, d);
    err_dc = fabsf(fd_dc - dc) / fmaxf(1.0f, fabsf(fd_dc));
    CHECK(max_err_log < 5e-3f, "FD log_map_zero dy max rel err=%g", (double)max_err_log);
    CHECK(err_dc < 2e-2f, "FD log_map_zero dc err=%g", (double)err_dc);
    printf("  log_map_zero FD: dy=%.2e dc=%.2e\n", (double)max_err_log, (double)err_dc);

    free(u); free(v); free(y); free(g); free(du); free(dv); free(dg);
    free(up); free(um); free(op); free(om); free(diff);
    wubu_kernel_set_forced_isa(orig);
}

static double dot_f64(const float *a, const float *b, size_t n)
{
    double s = 0.0;
    for (size_t i = 0; i < n; i++) s += (double)a[i] * (double)b[i];
    return s;
}

static void matvec_ref(const float *M, const float *x, float *y,
                       size_t rows, size_t cols, const float *y_in, bool accumulate)
{
    for (size_t r = 0; r < rows; r++) {
        double s = 0.0;
        const float *row = M + r * cols;
        for (size_t j = 0; j < cols; j++) s += (double)row[j] * (double)x[j];
        y[r] = (accumulate && y_in) ? (float)((double)y_in[r] + s) : (float)s;
    }
}

static void collect_targets(WuBuKernelIsa *targets, int *n_targets)
{
    WuBuKernelCaps caps = wubu_kernel_detect_caps();
    int n = 0;
    targets[n++] = WUBU_KERNEL_ISA_SCALAR;
    if (caps.avx2 && caps.fma) targets[n++] = WUBU_KERNEL_ISA_AVX2;
    if (caps.avx512f) targets[n++] = WUBU_KERNEL_ISA_AVX512F;
    *n_targets = n;
}

static void test_q8_0(void)
{
    printf("\n=== 4. Q8_0 quantize / dot / matvec / Mobius matvec (W2500-2519..2522) ===\n");
    WuBuKernelIsa orig = wubu_kernel_forced_isa();
    WuBuKernelIsa targets[3];
    int n_targets = 0;
    collect_targets(targets, &n_targets);

    const size_t rows = 7u;
    const size_t cols = 512u;
    const size_t n = rows * cols;
    const size_t nb = n / WUBU_QK32;
    WuBuBlockQ8_0 *blocks = (WuBuBlockQ8_0 *)calloc(nb, sizeof(WuBuBlockQ8_0));
    float *Wf = (float *)calloc(n, sizeof(float));
    float *Wdeq = (float *)calloc(n, sizeof(float));
    float *x = (float *)calloc(cols, sizeof(float));
    float *y = (float *)calloc(rows, sizeof(float));
    float *y_in = (float *)calloc(rows, sizeof(float));
    float *y_ref = (float *)calloc(rows, sizeof(float));
    float *z = (float *)calloc(rows, sizeof(float));
    float *mob_ref = (float *)calloc(rows, sizeof(float));
    float *mob_q = (float *)calloc(rows, sizeof(float));
    CHECK(blocks && Wf && Wdeq && x && y && y_in && y_ref && z && mob_ref && mob_q,
          "alloc q8_0 buffers");
    if (!blocks || !Wf || !Wdeq || !x || !y || !y_in || !y_ref || !z || !mob_ref || !mob_q) {
        free(blocks); free(Wf); free(Wdeq); free(x); free(y); free(y_in);
        free(y_ref); free(z); free(mob_ref); free(mob_q);
        return;
    }

    Rng rng = {0x1111222233334444ULL};
    fill_random(&rng, Wf, n, -2.0f, 2.0f);
    fill_random(&rng, x, cols, -1.0f, 1.0f);
    fill_random(&rng, y_in, rows, -0.5f, 0.5f);

    CHECK(wubu_kquantize_q8_0(Wf, blocks, n) == 0, "q8_0 quantize");
    CHECK(wubu_kquantize_q8_0(Wf, blocks, 17u) == -1, "q8_0 rejects non-multiple length");
    CHECK(wubu_kdequantize_q8_0(blocks, Wdeq, n) == 0, "q8_0 dequantize");

    float max_abs = 0.0f;
    for (size_t i = 0; i < n; i++) {
        float a = fabsf(Wf[i]);
        if (a > max_abs) max_abs = a;
    }
    float max_err = max_abs_diff(Wf, Wdeq, n);
    double err2 = 0.0, sig2 = 0.0;
    for (size_t i = 0; i < n; i++) {
        double d = (double)Wf[i] - (double)Wdeq[i];
        err2 += d * d;
        sig2 += (double)Wf[i] * (double)Wf[i];
    }
    float rel_rms = (float)sqrt(err2 / (sig2 > 0.0 ? sig2 : 1.0));
    CHECK(max_err <= (max_abs / 127.0f) * 2.0f + 1e-5f,
          "q8_0 max abs err=%g bound=%g", (double)max_err,
          (double)((max_abs / 127.0f) * 2.0f + 1e-5f));
    CHECK(rel_rms < 0.01f, "q8_0 rel RMS err=%g", (double)rel_rms);
    printf("  q8_0 roundtrip: max_abs_err=%.6g rel_rms=%.4g%%\n",
           (double)max_err, (double)(rel_rms * 100.0f));

    double dot_ref = dot_f64(Wdeq, x, cols);
    wubu_kernel_set_forced_isa(WUBU_KERNEL_ISA_SCALAR);
    float dot_scalar = wubu_kdot_q8_0(blocks, x, cols);
    CHECK(fabs((double)dot_scalar - dot_ref) <= 2e-3 * (1.0 + fabs(dot_ref)),
          "q8_0 dot vs dequantized double ref");

    for (int ti = 0; ti < n_targets; ti++) {
        const char *name = wubu_kernel_isa_name(targets[ti]);
        wubu_kernel_set_forced_isa(targets[ti]);
        float dot = wubu_kdot_q8_0(blocks, x, cols);
        CHECK(fabsf(dot - dot_scalar) <= 2e-4f * (1.0f + fabsf(dot_scalar)),
              "q8_0 dot %s parity dot=%g scalar=%g", name, (double)dot, (double)dot_scalar);

        CHECK(wubu_kmatvec_q8_0(blocks, x, y, rows, cols, false) == 0,
              "q8_0 matvec %s", name);
        matvec_ref(Wdeq, x, y_ref, rows, cols, NULL, false);
        float merr = max_abs_diff(y, y_ref, rows);
        CHECK(merr <= 2e-3f * (1.0f + fabsf(y_ref[0])),
              "q8_0 matvec %s err=%g", name, (double)merr);

        for (size_t r = 0; r < rows; r++) y[r] = y_in[r];
        CHECK(wubu_kmatvec_q8_0(blocks, x, y, rows, cols, true) == 0,
              "q8_0 matvec accumulate %s", name);
        matvec_ref(Wdeq, x, y_ref, rows, cols, y_in, true);
        CHECK(max_abs_diff(y, y_ref, rows) <= 2e-3f,
              "q8_0 accumulate %s", name);
    }

    /* Hyperbolic Mobius matvec. */
    matvec_ref(Wdeq, x, z, rows, cols, NULL, false);
    wubu_kernel_set_forced_isa(WUBU_KERNEL_ISA_SCALAR);
    wubu_kmobius_matvec_f32(0.5f, Wdeq, x, mob_ref, rows, cols, 1e-6f);
    CHECK(wubu_kmobius_matvec_q8_0(0.5f, blocks, x, mob_q, rows, cols, 1e-6f) == 0,
          "q8_0 mobius matvec");
    CHECK(max_abs_diff(mob_q, mob_ref, rows) <= 3e-3f,
          "q8_0 mobius matvec parity err=%g", (double)max_abs_diff(mob_q, mob_ref, rows));

    CHECK(wubu_kmatvec_q8_0(blocks, x, y, rows, 17u, false) == -1,
          "q8_0 matvec rejects invalid cols");
    CHECK(wubu_kmatvec_q8_0(blocks, x, y, rows, cols, false) == 0,
          "q8_0 matvec valid cols");

    free(blocks); free(Wf); free(Wdeq); free(x); free(y); free(y_in);
    free(y_ref); free(z); free(mob_ref); free(mob_q);
    wubu_kernel_set_forced_isa(orig);
}

static void test_q4_k(void)
{
    printf("\n=== 5. Q4_K super-block quantize / dot / matvec (W2500-2523..2526) ===\n");
    WuBuKernelIsa orig = wubu_kernel_forced_isa();
    WuBuKernelIsa targets[3];
    int n_targets = 0;
    collect_targets(targets, &n_targets);

    const size_t rows = 5u;
    const size_t cols = 512u;
    const size_t n = rows * cols;
    const size_t nb = n / WUBU_QK_K;
    WuBuBlockQ4_K *blocks = (WuBuBlockQ4_K *)calloc(nb, sizeof(WuBuBlockQ4_K));
    float *Wf = (float *)calloc(n, sizeof(float));
    float *Wdeq = (float *)calloc(n, sizeof(float));
    float *x = (float *)calloc(cols, sizeof(float));
    float *y = (float *)calloc(rows, sizeof(float));
    float *y_in = (float *)calloc(rows, sizeof(float));
    float *y_ref = (float *)calloc(rows, sizeof(float));
    float *mob_ref = (float *)calloc(rows, sizeof(float));
    float *mob_q = (float *)calloc(rows, sizeof(float));
    CHECK(blocks && Wf && Wdeq && x && y && y_in && y_ref && mob_ref && mob_q,
          "alloc q4_k buffers");
    if (!blocks || !Wf || !Wdeq || !x || !y || !y_in || !y_ref || !mob_ref || !mob_q) {
        free(blocks); free(Wf); free(Wdeq); free(x); free(y); free(y_in);
        free(y_ref); free(mob_ref); free(mob_q);
        return;
    }

    Rng rng = {0x5555666677778888ULL};
    fill_random(&rng, Wf, n, -2.0f, 2.0f);
    fill_random(&rng, x, cols, -1.0f, 1.0f);
    fill_random(&rng, y_in, rows, -0.5f, 0.5f);

    CHECK(wubu_kquantize_q4_k(Wf, blocks, n) == 0, "q4_k quantize");
    CHECK(wubu_kquantize_q4_k(Wf, blocks, 17u) == -1, "q4_k rejects non-multiple length");
    CHECK(wubu_kdequantize_q4_k(blocks, Wdeq, n) == 0, "q4_k dequantize");

    float max_abs = 0.0f;
    for (size_t i = 0; i < n; i++) {
        float a = fabsf(Wf[i]);
        if (a > max_abs) max_abs = a;
    }
    float max_err = max_abs_diff(Wf, Wdeq, n);
    double err2 = 0.0, sig2 = 0.0;
    for (size_t i = 0; i < n; i++) {
        double d = (double)Wf[i] - (double)Wdeq[i];
        err2 += d * d;
        sig2 += (double)Wf[i] * (double)Wf[i];
    }
    float rel_rms = (float)sqrt(err2 / (sig2 > 0.0 ? sig2 : 1.0));
    CHECK(max_err <= max_abs * 0.10f + 1e-4f,
          "q4_k max abs err=%g bound=%g", (double)max_err, (double)(max_abs * 0.10f + 1e-4f));
    CHECK(rel_rms < 0.08f, "q4_k rel RMS err=%g", (double)rel_rms);
    printf("  q4_k roundtrip: max_abs_err=%.6g rel_rms=%.4g%%\n",
           (double)max_err, (double)(rel_rms * 100.0f));

    double dot_ref = dot_f64(Wdeq, x, cols);
    wubu_kernel_set_forced_isa(WUBU_KERNEL_ISA_SCALAR);
    float dot_scalar = wubu_kdot_q4_k(blocks, x, cols);
    CHECK(fabs((double)dot_scalar - dot_ref) <= 3e-3 * (1.0 + fabs(dot_ref)),
          "q4_k dot vs dequantized double ref");

    for (int ti = 0; ti < n_targets; ti++) {
        const char *name = wubu_kernel_isa_name(targets[ti]);
        wubu_kernel_set_forced_isa(targets[ti]);
        float dot = wubu_kdot_q4_k(blocks, x, cols);
        CHECK(fabsf(dot - dot_scalar) <= 3e-4f * (1.0f + fabsf(dot_scalar)),
              "q4_k dot %s parity dot=%g scalar=%g", name, (double)dot, (double)dot_scalar);

        CHECK(wubu_kmatvec_q4_k(blocks, x, y, rows, cols, false) == 0,
              "q4_k matvec %s", name);
        matvec_ref(Wdeq, x, y_ref, rows, cols, NULL, false);
        float merr = max_abs_diff(y, y_ref, rows);
        CHECK(merr <= 3e-3f * (1.0f + fabsf(y_ref[0])),
              "q4_k matvec %s err=%g", name, (double)merr);

        for (size_t r = 0; r < rows; r++) y[r] = y_in[r];
        CHECK(wubu_kmatvec_q4_k(blocks, x, y, rows, cols, true) == 0,
              "q4_k matvec accumulate %s", name);
        matvec_ref(Wdeq, x, y_ref, rows, cols, y_in, true);
        CHECK(max_abs_diff(y, y_ref, rows) <= 3e-3f,
              "q4_k accumulate %s", name);
    }

    wubu_kernel_set_forced_isa(WUBU_KERNEL_ISA_SCALAR);
    wubu_kmobius_matvec_f32(0.5f, Wdeq, x, mob_ref, rows, cols, 1e-6f);
    CHECK(wubu_kmobius_matvec_q4_k(0.5f, blocks, x, mob_q, rows, cols, 1e-6f) == 0,
          "q4_k mobius matvec");
    CHECK(max_abs_diff(mob_q, mob_ref, rows) <= 4e-3f,
          "q4_k mobius matvec parity err=%g", (double)max_abs_diff(mob_q, mob_ref, rows));

    CHECK(wubu_kmatvec_q4_k(blocks, x, y, rows, 17u, false) == -1,
          "q4_k matvec rejects invalid cols");

    free(blocks); free(Wf); free(Wdeq); free(x); free(y); free(y_in);
    free(y_ref); free(mob_ref); free(mob_q);
    wubu_kernel_set_forced_isa(orig);
}

static void test_fp16(void)
{
    printf("\n=== 6. FP16 block quantize / dot / matvec (W2500-2527..2529) ===\n");
    WuBuKernelIsa orig = wubu_kernel_forced_isa();
    WuBuKernelIsa targets[3];
    int n_targets = 0;
    collect_targets(targets, &n_targets);

    const size_t rows = 5u;
    const size_t cols = 512u;
    const size_t n = rows * cols;
    const size_t nb = n / WUBU_QK32;
    WuBuBlockFP16 *blocks = (WuBuBlockFP16 *)calloc(nb, sizeof(WuBuBlockFP16));
    WuBuBlockFP16 *blocks2 = (WuBuBlockFP16 *)calloc(nb, sizeof(WuBuBlockFP16));
    float *Wf = (float *)calloc(n, sizeof(float));
    float *Wdeq = (float *)calloc(n, sizeof(float));
    float *Wdeq2 = (float *)calloc(n, sizeof(float));
    float *x = (float *)calloc(cols, sizeof(float));
    float *y = (float *)calloc(rows, sizeof(float));
    float *y_ref = (float *)calloc(rows, sizeof(float));
    float *mob_ref = (float *)calloc(rows, sizeof(float));
    float *mob_q = (float *)calloc(rows, sizeof(float));
    CHECK(blocks && blocks2 && Wf && Wdeq && Wdeq2 && x && y && y_ref && mob_ref && mob_q,
          "alloc fp16 buffers");
    if (!blocks || !blocks2 || !Wf || !Wdeq || !Wdeq2 || !x || !y || !y_ref || !mob_ref || !mob_q) {
        free(blocks); free(blocks2); free(Wf); free(Wdeq); free(Wdeq2); free(x);
        free(y); free(y_ref); free(mob_ref); free(mob_q);
        return;
    }

    Rng rng = {0x9999aaaabbbbccccULL};
    fill_random(&rng, Wf, n, -10.0f, 10.0f);
    fill_random(&rng, x, cols, -1.0f, 1.0f);

    CHECK(wubu_kquantize_fp16(Wf, blocks, n) == 0, "fp16 quantize");
    CHECK(wubu_kquantize_fp16(Wf, blocks, 17u) == -1, "fp16 rejects non-multiple length");
    CHECK(wubu_kdequantize_fp16(blocks, Wdeq, n) == 0, "fp16 dequantize");
    CHECK(wubu_kquantize_fp16(Wdeq, blocks2, n) == 0, "fp16 re-quantize");
    CHECK(wubu_kdequantize_fp16(blocks2, Wdeq2, n) == 0, "fp16 re-dequantize");

    float max_abs = 0.0f;
    for (size_t i = 0; i < n; i++) {
        float a = fabsf(Wf[i]);
        if (a > max_abs) max_abs = a;
    }
    float max_err = max_abs_diff(Wf, Wdeq, n);
    float max_rel = max_rel_diff(Wdeq, Wf, n, 1e-4f);
    CHECK(max_rel <= 1.0e-3f, "fp16 max rel err=%g", (double)max_rel);
    CHECK(max_abs_diff(Wdeq, Wdeq2, n) == 0.0f, "fp16 roundtrip idempotent");
    printf("  fp16 roundtrip: max_abs_err=%.6g max_rel=%.4g%%\n",
           (double)max_err, (double)(max_rel * 100.0f));

    /* Special values: zero, tiny subnormal, large finite. */
    {
        float sp[4] = {0.0f, -0.0f, 5.9604644775390625e-8f, 1.0e-3f};
        WuBuBlockFP16 blk;
        float out[32];
        CHECK(wubu_kquantize_fp16(sp, &blk, 4u) == -1, "fp16 rejects 4 elements");
        float sp32[32];
        for (int i = 0; i < 32; i++) sp32[i] = sp[i % 4];
        CHECK(wubu_kquantize_fp16(sp32, &blk, 32u) == 0, "fp16 special quantize");
        CHECK(wubu_kdequantize_fp16(&blk, out, 32u) == 0, "fp16 special dequantize");
        CHECK(isfinite(out[0]) && out[0] == 0.0f, "fp16 zero roundtrip");
        CHECK(isfinite(out[2]) && fabsf(out[2] - 5.9604644775390625e-8f) < 1e-10f,
              "fp16 subnormal roundtrip");
    }

    double dot_ref = dot_f64(Wdeq, x, cols);
    wubu_kernel_set_forced_isa(WUBU_KERNEL_ISA_SCALAR);
    float dot_scalar = wubu_kdot_fp16(blocks, x, cols);
    CHECK(fabs((double)dot_scalar - dot_ref) <= 2e-3 * (1.0 + fabs(dot_ref)),
          "fp16 dot vs dequantized double ref");

    for (int ti = 0; ti < n_targets; ti++) {
        const char *name = wubu_kernel_isa_name(targets[ti]);
        wubu_kernel_set_forced_isa(targets[ti]);
        float dot = wubu_kdot_fp16(blocks, x, cols);
        CHECK(fabsf(dot - dot_scalar) <= 2e-4f * (1.0f + fabsf(dot_scalar)),
              "fp16 dot %s parity dot=%g scalar=%g", name, (double)dot, (double)dot_scalar);

        CHECK(wubu_kmatvec_fp16(blocks, x, y, rows, cols, false) == 0,
              "fp16 matvec %s", name);
        matvec_ref(Wdeq, x, y_ref, rows, cols, NULL, false);
        float merr = max_abs_diff(y, y_ref, rows);
        CHECK(merr <= 2e-3f * (1.0f + fabsf(y_ref[0])),
              "fp16 matvec %s err=%g", name, (double)merr);
    }

    wubu_kernel_set_forced_isa(WUBU_KERNEL_ISA_SCALAR);
    wubu_kmobius_matvec_f32(0.5f, Wdeq, x, mob_ref, rows, cols, 1e-6f);
    CHECK(wubu_kmobius_matvec_fp16(0.5f, blocks, x, mob_q, rows, cols, 1e-6f) == 0,
          "fp16 mobius matvec");
    CHECK(max_abs_diff(mob_q, mob_ref, rows) <= 3e-3f,
          "fp16 mobius matvec parity err=%g", (double)max_abs_diff(mob_q, mob_ref, rows));
    CHECK(wubu_kmatvec_fp16(blocks, x, y, rows, 17u, false) == -1,
          "fp16 matvec rejects invalid cols");

    free(blocks); free(blocks2); free(Wf); free(Wdeq); free(Wdeq2); free(x);
    free(y); free(y_ref); free(mob_ref); free(mob_q);
    wubu_kernel_set_forced_isa(orig);
}

static void gemm_ref(size_t M, size_t N, size_t K,
                     const float *A, bool trans_a,
                     const float *B, bool trans_b,
                     const float *C_in, float *C_out,
                     const float *bias, bool accumulate)
{
    for (size_t i = 0; i < M; i++) {
        for (size_t j = 0; j < N; j++) {
            double s = 0.0;
            for (size_t k = 0; k < K; k++) {
                double a = trans_a ? (double)A[k * M + i] : (double)A[i * K + k];
                double b = trans_b ? (double)B[j * K + k] : (double)B[k * N + j];
                s += a * b;
            }
            if (accumulate && C_in) s += (double)C_in[i * N + j];
            if (bias) s += (double)bias[j];
            C_out[i * N + j] = (float)s;
        }
    }
}

static void test_gemm(void)
{
    printf("\n=== 7. Cache-blocked tiled GEMM + bias (W2500-2530) ===\n");
    WuBuKernelIsa orig = wubu_kernel_forced_isa();
    WuBuKernelIsa targets[3];
    int n_targets = 0;
    collect_targets(targets, &n_targets);

    const size_t shapes[][3] = {
        {17u, 19u, 23u},
        {37u, 53u, 71u},
        {64u, 64u, 64u},
        {128u, 96u, 80u}
    };
    Rng rng = {0xfedcba9876543210ULL};

    for (size_t si = 0; si < sizeof(shapes) / sizeof(shapes[0]); si++) {
        size_t M = shapes[si][0], N = shapes[si][1], K = shapes[si][2];
        float *A = (float *)calloc(M * K, sizeof(float));
        float *B = (float *)calloc(K * N, sizeof(float));
        float *C = (float *)calloc(M * N, sizeof(float));
        float *C_ref = (float *)calloc(M * N, sizeof(float));
        float *C_in = (float *)calloc(M * N, sizeof(float));
        float *bias = (float *)calloc(N, sizeof(float));
        float *C_scalar = (float *)calloc(M * N, sizeof(float));
        CHECK(A && B && C && C_ref && C_in && bias && C_scalar,
              "alloc gemm M=%zu N=%zu K=%zu", M, N, K);
        if (!A || !B || !C || !C_ref || !C_in || !bias || !C_scalar) {
            free(A); free(B); free(C); free(C_ref); free(C_in); free(bias);
            free(C_scalar);
            continue;
        }
        fill_random(&rng, A, M * K, -1.0f, 1.0f);
        fill_random(&rng, B, K * N, -1.0f, 1.0f);
        fill_random(&rng, C_in, M * N, -0.5f, 0.5f);
        fill_random(&rng, bias, N, -0.5f, 0.5f);

        WuBuKGemmCfg cfg;
        CHECK(wubu_kgemm_tile_shape(M, N, K, 32768u, 262144u, &cfg) == 0,
              "gemm tile shape");
        CHECK(cfg.mc > 0u && cfg.nc > 0u && cfg.kc > 0u, "gemm tile shape positive");
        CHECK(wubu_kgemm_tile_shape(M, N, K, 64u, 32u, &cfg) == -1,
              "gemm tile shape rejects invalid budgets");
        CHECK(wubu_kgemm_tile_shape(M, N, K, 32768u, 262144u, &cfg) == 0,
              "gemm tile shape restore");

        for (int ta = 0; ta < 2; ta++) {
            for (int tb = 0; tb < 2; tb++) {
                bool trans_a = (ta != 0);
                bool trans_b = (tb != 0);

                CHECK(wubu_kcached_gemm_f32(M, N, K, A, trans_a, B, trans_b,
                                            C, false, &cfg) == 0,
                      "gemm M=%zu N=%zu K=%zu ta=%d tb=%d", M, N, K, ta, tb);
                gemm_ref(M, N, K, A, trans_a, B, trans_b, NULL, C_ref, NULL, false);
                float err = max_abs_diff(C, C_ref, M * N);
                float scale = 1.0f + fabsf(C_ref[0]);
                CHECK(err <= 3e-3f * scale,
                      "gemm parity M=%zu N=%zu K=%zu ta=%d tb=%d err=%g",
                      M, N, K, ta, tb, (double)err);

                memcpy(C, C_in, M * N * sizeof(float));
                CHECK(wubu_kcached_gemm_f32(M, N, K, A, trans_a, B, trans_b,
                                            C, true, &cfg) == 0,
                      "gemm accumulate");
                gemm_ref(M, N, K, A, trans_a, B, trans_b, C_in, C_ref, NULL, true);
                err = max_abs_diff(C, C_ref, M * N);
                CHECK(err <= 3e-3f * (1.0f + fabsf(C_ref[0])),
                      "gemm accumulate parity err=%g", (double)err);

                CHECK(wubu_kgemm_bias_f32(M, N, K, A, trans_a, B, trans_b,
                                          bias, C, false, &cfg) == 0,
                      "gemm bias");
                gemm_ref(M, N, K, A, trans_a, B, trans_b, NULL, C_ref, bias, false);
                err = max_abs_diff(C, C_ref, M * N);
                CHECK(err <= 3e-3f * (1.0f + fabsf(C_ref[0])),
                      "gemm bias parity err=%g", (double)err);

                wubu_kernel_set_forced_isa(WUBU_KERNEL_ISA_SCALAR);
                CHECK(wubu_kcached_gemm_f32(M, N, K, A, trans_a, B, trans_b,
                                            C_scalar, false, &cfg) == 0,
                      "gemm scalar baseline");
                for (int ti = 0; ti < n_targets; ti++) {
                    wubu_kernel_set_forced_isa(targets[ti]);
                    CHECK(wubu_kcached_gemm_f32(M, N, K, A, trans_a, B, trans_b,
                                                C, false, &cfg) == 0,
                          "gemm parity target %s",
                          wubu_kernel_isa_name(targets[ti]));
                    float perr = max_abs_diff(C, C_scalar, M * N);
                    CHECK(perr < 1e-5f,
                          "gemm SIMD-scalar parity %s M=%zu N=%zu K=%zu ta=%d tb=%d err=%g",
                          wubu_kernel_isa_name(targets[ti]), M, N, K, ta, tb,
                          (double)perr);
                }
            }
        }

        /* Exercise the non-packed transpose-B fallback. */
        cfg.pack_b = false;
        CHECK(wubu_kcached_gemm_f32(M, N, K, A, false, B, true, C, false, &cfg) == 0,
              "gemm unpacked");
        gemm_ref(M, N, K, A, false, B, true, NULL, C_ref, NULL, false);
        CHECK(max_abs_diff(C, C_ref, M * N) <= 3e-3f * (1.0f + fabsf(C_ref[0])),
              "gemm unpacked parity");

        free(A); free(B); free(C); free(C_ref); free(C_in); free(bias);
        free(C_scalar);
    }

    CHECK(wubu_kcached_gemm_f32(4u, 4u, 4u, NULL, false, NULL, false, NULL, false, NULL) == -1,
          "gemm rejects null pointers");

    wubu_kernel_set_forced_isa(orig);
}

static void test_model_matmul(void)
{
    printf("\n=== 7b. Dispatched model GEMM (wubu_kmatmul_f32) ===\n");    WuBuKernelIsa orig = wubu_kernel_forced_isa();
    WuBuKernelIsa targets[3];
    int n_targets = 0;
    collect_targets(targets, &n_targets);

    const size_t shapes[][3] = {
        {1u, 64u, 64u},
        {16u, 33u, 19u},
        {64u, 64u, 64u},
        {64u, 128u, 64u},
        {128u, 128u, 128u}
    };
    Rng rng = {0x0123456789abcdefULL};
    for (size_t si = 0; si < sizeof(shapes) / sizeof(shapes[0]); si++) {
        size_t M = shapes[si][0], N = shapes[si][1], K = shapes[si][2];
        float *A = (float *)calloc(M * K, sizeof(float));
        float *B = (float *)calloc(K * N, sizeof(float));
        float *C = (float *)calloc(M * N, sizeof(float));
        float *C_ref = (float *)calloc(M * N, sizeof(float));
        float *C_scalar = (float *)calloc(M * N, sizeof(float));
        CHECK(A && B && C && C_ref && C_scalar, "alloc k matmul %zu %zu %zu", M, N, K);
        if (!A || !B || !C || !C_ref || !C_scalar) {
            free(A); free(B); free(C); free(C_ref); free(C_scalar);
            continue;
        }
        fill_random(&rng, A, M * K, -1.0f, 1.0f);
        fill_random(&rng, B, K * N, -1.0f, 1.0f);
        for (int ta = 0; ta < 2; ta++) {
            for (int tb = 0; tb < 2; tb++) {
                bool trans_a = (ta != 0);
                bool trans_b = (tb != 0);
                gemm_ref(M, N, K, A, trans_a, B, trans_b, NULL, C_ref, NULL, false);
                CHECK(wubu_kmatmul_f32(M, N, K, A, trans_a, B, trans_b, C, false) == 0,
                      "kmatmul M=%zu N=%zu K=%zu ta=%d tb=%d", M, N, K, ta, tb);
                float err = max_abs_diff(C, C_ref, M * N);
                CHECK(err <= 1e-4f * (1.0f + fabsf(C_ref[0])),
                      "kmatmul parity M=%zu N=%zu K=%zu ta=%d tb=%d err=%g",
                      M, N, K, ta, tb, (double)err);

                for (size_t i = 0; i < M * N; i++) {
                    C_ref[i] = 0.25f;
                    C_scalar[i] = 0.25f;
                }
                gemm_ref(M, N, K, A, trans_a, B, trans_b, C_ref, C, NULL, true);
                wubu_kmatmul_f32(M, N, K, A, trans_a, B, trans_b, C_scalar, true);
                err = max_abs_diff(C, C_scalar, M * N);
                CHECK(err <= 1e-4f * (1.0f + fabsf(C[0])),
                      "kmatmul accumulate M=%zu N=%zu K=%zu ta=%d tb=%d err=%g",
                      M, N, K, ta, tb, (double)err);

                wubu_kernel_set_forced_isa(WUBU_KERNEL_ISA_SCALAR);
                wubu_kmatmul_f32(M, N, K, A, trans_a, B, trans_b, C_scalar, false);
                for (int ti = 0; ti < n_targets; ti++) {
                    wubu_kernel_set_forced_isa(targets[ti]);
                    wubu_kmatmul_f32(M, N, K, A, trans_a, B, trans_b, C, false);
                    float perr = max_abs_diff(C, C_scalar, M * N);
                    CHECK(perr < 1e-5f,
                          "kmatmul SIMD-scalar parity %s M=%zu N=%zu K=%zu ta=%d tb=%d err=%g",
                          wubu_kernel_isa_name(targets[ti]), M, N, K, ta, tb,
                          (double)perr);
                }
            }
        }
        free(A); free(B); free(C); free(C_ref); free(C_scalar);
    }
    CHECK(wubu_kmatmul_f32(4u, 4u, 4u, NULL, false, NULL, false, NULL, false) == -1,
          "kmatmul rejects null pointers");
    wubu_kernel_set_forced_isa(orig);
}

static void test_fast_gemm(void)
{
    printf("\n=== 7c. Packed register-blocked GEMM (wubu_kfast_gemm_f32) ===\n");
    WuBuKernelIsa orig = wubu_kernel_forced_isa();
    WuBuKernelIsa targets[3];
    int n_targets = 0;
    collect_targets(targets, &n_targets);

    const size_t shapes[][3] = {
        {1u, 64u, 64u},
        {7u, 37u, 19u},
        {12u, 32u, 32u},
        {64u, 64u, 64u},
        {128u, 160u, 160u},
        {256u, 160u, 256u}
    };
    Rng rng = {0xfedcba9876543210ULL};
    for (size_t si = 0; si < sizeof(shapes) / sizeof(shapes[0]); si++) {
        size_t M = shapes[si][0], N = shapes[si][1], K = shapes[si][2];
        size_t asz = M * K, bsz = K * N;
        float *A = (float *)calloc(asz, sizeof(float));
        float *B = (float *)calloc(bsz, sizeof(float));
        float *C = (float *)calloc(M * N, sizeof(float));
        float *C_ref = (float *)calloc(M * N, sizeof(float));
        float *C_scalar = (float *)calloc(M * N, sizeof(float));
        CHECK(A && B && C && C_ref && C_scalar, "alloc fast gemm %zu %zu %zu", M, N, K);
        if (!A || !B || !C || !C_ref || !C_scalar) {
            free(A); free(B); free(C); free(C_ref); free(C_scalar);
            continue;
        }
        fill_random(&rng, A, asz, -1.0f, 1.0f);
        fill_random(&rng, B, bsz, -1.0f, 1.0f);
        for (int ta = 0; ta < 2; ta++) {
            for (int tb = 0; tb < 2; tb++) {
                bool trans_a = (ta != 0);
                bool trans_b = (tb != 0);
                gemm_ref(M, N, K, A, trans_a, B, trans_b, NULL, C_ref, NULL, false);
                CHECK(wubu_kfast_gemm_f32(M, N, K, A, trans_a, B, trans_b, C, false) == 0,
                      "fast gemm M=%zu N=%zu K=%zu ta=%d tb=%d", M, N, K, ta, tb);
                float err = max_abs_diff(C, C_ref, M * N);
                CHECK(err <= 1e-4f * (1.0f + fabsf(C_ref[0])),
                      "fast gemm parity M=%zu N=%zu K=%zu ta=%d tb=%d err=%g",
                      M, N, K, ta, tb, (double)err);

                for (size_t i = 0; i < M * N; i++) {
                    C_ref[i] = 0.25f;
                    C_scalar[i] = 0.25f;
                }
                gemm_ref(M, N, K, A, trans_a, B, trans_b, C_ref, C, NULL, true);
                wubu_kfast_gemm_f32(M, N, K, A, trans_a, B, trans_b, C_scalar, true);
                err = max_abs_diff(C, C_scalar, M * N);
                CHECK(err <= 1e-4f * (1.0f + fabsf(C[0])),
                      "fast gemm accumulate M=%zu N=%zu K=%zu ta=%d tb=%d err=%g",
                      M, N, K, ta, tb, (double)err);

                wubu_kernel_set_forced_isa(WUBU_KERNEL_ISA_SCALAR);
                wubu_kfast_gemm_f32(M, N, K, A, trans_a, B, trans_b, C_scalar, false);
                for (int ti = 0; ti < n_targets; ti++) {
                    wubu_kernel_set_forced_isa(targets[ti]);
                    wubu_kfast_gemm_f32(M, N, K, A, trans_a, B, trans_b, C, false);
                    float perr = max_abs_diff(C, C_scalar, M * N);
                    CHECK(perr < 1e-5f,
                          "fast gemm SIMD-scalar parity %s M=%zu N=%zu K=%zu ta=%d tb=%d err=%g",
                          wubu_kernel_isa_name(targets[ti]), M, N, K, ta, tb,
                          (double)perr);
                }
            }
        }
        free(A); free(B); free(C); free(C_ref); free(C_scalar);
    }
    CHECK(wubu_kfast_gemm_f32(4u, 4u, 4u, NULL, false, NULL, false, NULL, false) == -1,
          "fast gemm rejects null pointers");
    wubu_kernel_set_forced_isa(orig);
}

static void test_activations(void)
{
    printf("\n=== 8. Fused RMSNorm + SwiGLU / GeGLU (W2500-2531) ===\n");
    WuBuKernelIsa orig = wubu_kernel_forced_isa();
    WuBuKernelIsa targets[3];
    int n_targets = 0;
    collect_targets(targets, &n_targets);

    const size_t n = 257u;
    const float eps = 1e-5f;
    Rng rng = {0x13579bdf2468ace0ULL};
    float *x = (float *)calloc(n, sizeof(float));
    float *w = (float *)calloc(n, sizeof(float));
    float *gate = (float *)calloc(n, sizeof(float));
    float *up = (float *)calloc(n, sizeof(float));
    float *out = (float *)calloc(n, sizeof(float));
    float *ref_rms = (float *)calloc(n, sizeof(float));
    float *ref_swi = (float *)calloc(n, sizeof(float));
    float *ref_geg = (float *)calloc(n, sizeof(float));
    float *ref_fs = (float *)calloc(n, sizeof(float));
    float *ref_fg = (float *)calloc(n, sizeof(float));
    float *sep = (float *)calloc(n, sizeof(float));
    CHECK(x && w && gate && up && out && ref_rms && ref_swi && ref_geg &&
          ref_fs && ref_fg && sep, "alloc activation buffers");
    if (!x || !w || !gate || !up || !out || !ref_rms || !ref_swi || !ref_geg ||
        !ref_fs || !ref_fg || !sep) {
        free(x); free(w); free(gate); free(up); free(out);
        free(ref_rms); free(ref_swi); free(ref_geg); free(ref_fs); free(ref_fg); free(sep);
        return;
    }

    fill_random(&rng, x, n, -2.0f, 2.0f);
    fill_random(&rng, w, n, 0.5f, 1.5f);
    fill_random(&rng, gate, n, -4.0f, 4.0f);
    fill_random(&rng, up, n, -1.0f, 1.0f);

    double ms = 0.0;
    for (size_t i = 0; i < n; i++) ms += (double)x[i] * (double)x[i];
    double inv_rms = 1.0 / sqrt(ms / (double)n + (double)eps);
    for (size_t i = 0; i < n; i++) {
        double xi = x[i], wi = w[i], gi = gate[i], ui = up[i];
        ref_rms[i] = (float)(xi * inv_rms * wi);
        double silu = gi / (1.0 + exp(-gi));
        double gelu_in = sqrt(2.0 / 3.14159265358979323846) *
                         (gi + 0.044715 * gi * gi * gi);
        double gelu = 0.5 * gi * (1.0 + tanh(gelu_in));
        ref_swi[i] = (float)(ui * silu);
        ref_geg[i] = (float)(ui * gelu);
        ref_fs[i] = (float)(xi * inv_rms * wi * silu * ui);
        ref_fg[i] = (float)(xi * inv_rms * wi * gelu * ui);
    }

    for (int ti = 0; ti < n_targets; ti++) {
        const char *name = wubu_kernel_isa_name(targets[ti]);
        wubu_kernel_set_forced_isa(targets[ti]);

        wubu_krmsnorm_f32(x, w, out, n, eps);
        CHECK(max_abs_diff(out, ref_rms, n) <= 2e-5f,
              "rmsnorm %s err=%g", name, (double)max_abs_diff(out, ref_rms, n));

        wubu_kswiglu_f32(gate, up, out, n);
        CHECK(max_abs_diff(out, ref_swi, n) <= 2e-4f,
              "swiglu %s err=%g", name, (double)max_abs_diff(out, ref_swi, n));

        wubu_kgeglu_f32(gate, up, out, n);
        CHECK(max_abs_diff(out, ref_geg, n) <= 2e-4f,
              "geglu %s err=%g", name, (double)max_abs_diff(out, ref_geg, n));

        wubu_kfused_rmsnorm_swiglu_f32(x, w, gate, up, out, n, eps);
        CHECK(max_abs_diff(out, ref_fs, n) <= 3e-4f,
              "fused rmsnorm swiglu %s err=%g", name,
              (double)max_abs_diff(out, ref_fs, n));
        for (size_t i = 0; i < n; i++) sep[i] = ref_rms[i] * ref_swi[i];
        CHECK(max_abs_diff(out, sep, n) <= 3e-4f,
              "fused rmsnorm swiglu vs separate %s", name);

        wubu_kfused_rmsnorm_geglu_f32(x, w, gate, up, out, n, eps);
        CHECK(max_abs_diff(out, ref_fg, n) <= 3e-4f,
              "fused rmsnorm geglu %s err=%g", name,
              (double)max_abs_diff(out, ref_fg, n));
        for (size_t i = 0; i < n; i++) sep[i] = ref_rms[i] * ref_geg[i];
        CHECK(max_abs_diff(out, sep, n) <= 3e-4f,
              "fused rmsnorm geglu vs separate %s", name);
    }

    free(x); free(w); free(gate); free(up); free(out);
    free(ref_rms); free(ref_swi); free(ref_geg); free(ref_fs); free(ref_fg); free(sep);

    /* Large-dimension fused RMSNorm+SwiGLU parity vs forced-scalar baseline. */
    {
        const size_t bn = 65536u;
        float *bx = (float *)calloc(bn, sizeof(float));
        float *bw = (float *)calloc(bn, sizeof(float));
        float *bg = (float *)calloc(bn, sizeof(float));
        float *bu = (float *)calloc(bn, sizeof(float));
        float *bo = (float *)calloc(bn, sizeof(float));
        float *bs = (float *)calloc(bn, sizeof(float));
        CHECK(bx && bw && bg && bu && bo && bs, "alloc large activation parity");
        if (bx && bw && bg && bu && bo && bs) {
            fill_random(&rng, bx, bn, -1.0f, 1.0f);
            fill_random(&rng, bw, bn, 0.5f, 1.5f);
            fill_random(&rng, bg, bn, -4.0f, 4.0f);
            fill_random(&rng, bu, bn, -1.0f, 1.0f);
            wubu_kernel_set_forced_isa(WUBU_KERNEL_ISA_SCALAR);
            wubu_kfused_rmsnorm_swiglu_f32(bx, bw, bg, bu, bs, bn, eps);
            for (int ti = 0; ti < n_targets; ti++) {
                wubu_kernel_set_forced_isa(targets[ti]);
                wubu_kfused_rmsnorm_swiglu_f32(bx, bw, bg, bu, bo, bn, eps);
                float perr = max_abs_diff(bo, bs, bn);
                CHECK(perr < 1e-5f,
                      "rmsnorm_swiglu SIMD-scalar parity %s n=%zu err=%g",
                      wubu_kernel_isa_name(targets[ti]), bn, (double)perr);
            }
        }
        free(bx); free(bw); free(bg); free(bu); free(bo); free(bs);
    }
    wubu_kernel_set_forced_isa(orig);
}

static void test_fast_math(void)
{
    printf("\n=== 9. Fast rational tanh / atanh / acosh accuracy (W2500-2532..2534) ===\n");
    WuBuKernelIsa orig = wubu_kernel_forced_isa();
    WuBuKernelIsa targets[3];
    int n_targets = 0;
    collect_targets(targets, &n_targets);

    const size_t N = 200001u;
    float *xs = (float *)calloc(N, sizeof(float));
    float *ys = (float *)calloc(N, sizeof(float));
    CHECK(xs && ys, "alloc fast math buffers");
    if (!xs || !ys) { free(xs); free(ys); return; }

    /* --- tanh on [-10, 10] --- */
    uint32_t max_ulp_tanh = 0u;
    double max_rel_tanh = 0.0;
    for (size_t i = 0; i < N; i++) {
        float x = -10.0f + 20.0f * (float)i / (float)(N - 1u);
        float got = wubu_kfast_tanh_f32(x);
        float ref = (float)tanh((double)x);
        uint32_t ulp = f32_ulp_dist(got, ref);
        if (ulp > max_ulp_tanh) max_ulp_tanh = ulp;
        if (fabs((double)ref) > 1e-4) {
            double rel = fabs((double)got - (double)ref) / fabs((double)ref);
            if (rel > max_rel_tanh) max_rel_tanh = rel;
        }
    }
    CHECK(max_ulp_tanh <= 8u, "fast tanh max ULP=%u", max_ulp_tanh);
    CHECK(max_rel_tanh <= 2e-6, "fast tanh max rel=%g", max_rel_tanh);
    printf("  fast_tanh:  max_ulp=%u max_rel=%.3e\n", max_ulp_tanh, max_rel_tanh);

    /* --- atanh on (-1, 1) --- */
    uint32_t max_ulp_atanh = 0u;
    double max_rel_atanh = 0.0;
    for (size_t i = 0; i < N; i++) {
        float t = -0.99999f + 1.99998f * (float)i / (float)(N - 1u);
        float got = wubu_kfast_atanh_f32(t);
        float ref = (float)atanh((double)t);
        uint32_t ulp = f32_ulp_dist(got, ref);
        if (ulp > max_ulp_atanh) max_ulp_atanh = ulp;
        if (fabs((double)ref) > 1e-4) {
            double rel = fabs((double)got - (double)ref) / fabs((double)ref);
            if (rel > max_rel_atanh) max_rel_atanh = rel;
        }
    }
    CHECK(max_ulp_atanh <= 32u, "fast atanh max ULP=%u", max_ulp_atanh);
    CHECK(max_rel_atanh <= 8e-6, "fast atanh max rel=%g", max_rel_atanh);
    printf("  fast_atanh: max_ulp=%u max_rel=%.3e\n", max_ulp_atanh, max_rel_atanh);

    /* --- acosh on [1, 1e5] (linear near 1, log-spaced far) --- */
    uint32_t max_ulp_acosh = 0u;
    double max_rel_acosh = 0.0;
    for (size_t i = 0; i < N; i++) {
        float x;
        if (i < N / 2u) {
            x = 1.0f + 9.0f * (float)i / (float)(N / 2u - 1u);
        } else {
            double f = (double)(i - N / 2u) / (double)(N - N / 2u - 1u);
            x = (float)(10.0 * pow(10000.0, f));
        }
        float got = wubu_kfast_acosh_f32(x);
        float ref = (float)acosh((double)x);
        uint32_t ulp = f32_ulp_dist(got, ref);
        if (ulp > max_ulp_acosh) max_ulp_acosh = ulp;
        if (fabs((double)ref) > 1e-4) {
            double rel = fabs((double)got - (double)ref) / fabs((double)ref);
            if (rel > max_rel_acosh) max_rel_acosh = rel;
        }
    }
    CHECK(max_ulp_acosh <= 32u, "fast acosh max ULP=%u", max_ulp_acosh);
    CHECK(max_rel_acosh <= 8e-6, "fast acosh max rel=%g", max_rel_acosh);
    printf("  fast_acosh: max_ulp=%u max_rel=%.3e\n", max_ulp_acosh, max_rel_acosh);

    /* Edge cases. */
    CHECK(wubu_kfast_tanh_f32(0.0f) == 0.0f, "tanh(0)==0");
    CHECK(wubu_kfast_tanh_f32(100.0f) == 1.0f, "tanh(100)==1");
    CHECK(wubu_kfast_tanh_f32(-100.0f) == -1.0f, "tanh(-100)==-1");
    CHECK(wubu_kfast_atanh_f32(0.0f) == 0.0f, "atanh(0)==0");
    CHECK(isinf(wubu_kfast_atanh_f32(1.0f)) && wubu_kfast_atanh_f32(1.0f) > 0.0f,
          "atanh(1)==+inf");
    CHECK(wubu_kfast_acosh_f32(1.0f) == 0.0f, "acosh(1)==0");
    CHECK(wubu_kfast_acosh_f32(0.5f) == 0.0f, "acosh(<1) clamped to 0");

    /* Vectorized dispatchers must match the scalar fast path. */
    const size_t M = 4096u;
    float *vin = (float *)calloc(M, sizeof(float));
    float *vout = (float *)calloc(M, sizeof(float));
    float *vref = (float *)calloc(M, sizeof(float));
    CHECK(vin && vout && vref, "alloc vector math buffers");
    if (vin && vout && vref) {
        for (size_t i = 0; i < M; i++) vin[i] = -9.5f + 19.0f * (float)i / (float)(M - 1u);
        for (size_t i = 0; i < M; i++) vref[i] = wubu_kfast_tanh_f32(vin[i]);
        for (int ti = 0; ti < n_targets; ti++) {
            wubu_kernel_set_forced_isa(targets[ti]);
            wubu_kfast_tanh_vec_f32(vin, vout, M);
            CHECK(max_ulp_diff_vec(vout, vref, M) <= 4u,
                  "tanh vec %s", wubu_kernel_isa_name(targets[ti]));
        }
        for (size_t i = 0; i < M; i++) vin[i] = -0.99f + 1.98f * (float)i / (float)(M - 1u);
        for (size_t i = 0; i < M; i++) vref[i] = wubu_kfast_atanh_f32(vin[i]);
        for (int ti = 0; ti < n_targets; ti++) {
            wubu_kernel_set_forced_isa(targets[ti]);
            wubu_kfast_atanh_vec_f32(vin, vout, M);
            CHECK(max_ulp_diff_vec(vout, vref, M) <= 4u,
                  "atanh vec %s", wubu_kernel_isa_name(targets[ti]));
        }
        for (size_t i = 0; i < M; i++) vin[i] = 1.0f + 999.0f * (float)i / (float)(M - 1u);
        for (size_t i = 0; i < M; i++) vref[i] = wubu_kfast_acosh_f32(vin[i]);
        for (int ti = 0; ti < n_targets; ti++) {
            wubu_kernel_set_forced_isa(targets[ti]);
            wubu_kfast_acosh_vec_f32(vin, vout, M);
            CHECK(max_ulp_diff_vec(vout, vref, M) <= 4u,
                  "acosh vec %s", wubu_kernel_isa_name(targets[ti]));
        }
    }
    free(vin); free(vout); free(vref);
    free(xs); free(ys);
    wubu_kernel_set_forced_isa(orig);
}

static volatile double g_bench_sink = 0.0;

#define BENCH_TRIAL(dst_sec, reps_n, call_expr)                               \
    do {                                                                      \
        for (int _r = 0; _r < (reps_n); _r++) {                               \
            double _t0 = now_seconds();                                       \
            call_expr;                                                        \
            double _cur = now_seconds() - _t0;                                \
            if (_cur < (dst_sec)) (dst_sec) = _cur;                           \
        }                                                                     \
    } while (0)

#define BENCH_KERNEL(idx, reps_n, call_expr)                                  \
    do {                                                                      \
        for (int _rd = 0; _rd < bench_rounds; _rd++) {                        \
            for (int _ti = 0; _ti < n_targets; _ti++) {                       \
                wubu_kernel_set_forced_isa(targets[_ti]);                     \
                BENCH_TRIAL(t[(idx)][_ti], (reps_n), call_expr);              \
            }                                                                 \
        }                                                                     \
    } while (0)

static void test_benchmarks(void)
{
    printf("\n=== 10. Measured SIMD dispatch speedups vs scalar ===\n");
    WuBuKernelIsa orig = wubu_kernel_forced_isa();
    WuBuKernelCaps caps = wubu_kernel_detect_caps();
    WuBuKernelIsa targets[3];
    int n_targets = 0;
    targets[n_targets++] = WUBU_KERNEL_ISA_SCALAR;
    if (caps.avx2 && caps.fma) targets[n_targets++] = WUBU_KERNEL_ISA_AVX2;
    if (caps.avx512f) targets[n_targets++] = WUBU_KERNEL_ISA_AVX512F;

    const size_t n1 = 1u << 20;
    const size_t dh = 4096u;
    const size_t nq8 = 16384u;
    const size_t nq4 = 16384u;
    const size_t nfp = 16384u;
    const size_t nact = 65536u;
    const size_t M = 128u, N = 128u, K = 128u;

    float *a = (float *)calloc(n1, sizeof(float));
    float *b = (float *)calloc(n1, sizeof(float));
    float *c = (float *)calloc(n1, sizeof(float));
    float *u = (float *)calloc(dh, sizeof(float));
    float *v = (float *)calloc(dh, sizeof(float));
    float *o = (float *)calloc(dh, sizeof(float));
    float *xq8 = (float *)calloc(nq8, sizeof(float));
    float *xq4 = (float *)calloc(nq4, sizeof(float));
    float *xfp = (float *)calloc(nfp, sizeof(float));
    WuBuBlockQ8_0 *q8 = (WuBuBlockQ8_0 *)calloc(nq8 / WUBU_QK32, sizeof(WuBuBlockQ8_0));
    WuBuBlockQ4_K *q4 = (WuBuBlockQ4_K *)calloc(nq4 / WUBU_QK_K, sizeof(WuBuBlockQ4_K));
    WuBuBlockFP16 *fp = (WuBuBlockFP16 *)calloc(nfp / WUBU_QK32, sizeof(WuBuBlockFP16));
    float *A = (float *)calloc(M * K, sizeof(float));
    float *B = (float *)calloc(K * N, sizeof(float));
    float *C = (float *)calloc(M * N, sizeof(float));
    float *gat = (float *)calloc(nact, sizeof(float));
    float *upp = (float *)calloc(nact, sizeof(float));
    float *wgt = (float *)calloc(nact, sizeof(float));
    float *act_out = (float *)calloc(nact, sizeof(float));
    CHECK(a && b && c && u && v && o && xq8 && xq4 && xfp && q8 && q4 && fp &&
          A && B && C && gat && upp && wgt && act_out, "alloc benchmark buffers");
    if (!a || !b || !c || !u || !v || !o || !xq8 || !xq4 || !xfp || !q8 || !q4 ||
        !fp || !A || !B || !C || !gat || !upp || !wgt || !act_out) {
        free(a); free(b); free(c); free(u); free(v); free(o); free(xq8); free(xq4);
        free(xfp); free(q8); free(q4); free(fp); free(A); free(B); free(C);
        free(gat); free(upp); free(wgt); free(act_out);
        return;
    }

    Rng rng = {0x246813579bdf0246ULL};
    fill_random(&rng, a, n1, -1.0f, 1.0f);
    fill_random(&rng, b, n1, -1.0f, 1.0f);
    fill_random(&rng, c, n1, 0.0f, 1.0f);
    fill_random(&rng, u, dh, -0.2f, 0.2f);
    fill_random(&rng, v, dh, -0.2f, 0.2f);
    fill_random(&rng, xq8, nq8, -1.0f, 1.0f);
    fill_random(&rng, xq4, nq4, -1.0f, 1.0f);
    fill_random(&rng, xfp, nfp, -1.0f, 1.0f);
    fill_random(&rng, A, M * K, -1.0f, 1.0f);
    fill_random(&rng, B, K * N, -1.0f, 1.0f);
    fill_random(&rng, gat, nact, -2.0f, 2.0f);
    fill_random(&rng, upp, nact, -1.0f, 1.0f);
    fill_random(&rng, wgt, nact, 0.5f, 1.5f);

    wubu_kquantize_q8_0(xq8, q8, nq8);
    wubu_kquantize_q4_k(xq4, q4, nq4);
    wubu_kquantize_fp16(xfp, fp, nfp);
    WuBuKGemmCfg gcfg;
    wubu_kgemm_tile_shape(M, N, K, 32768u, 262144u, &gcfg);

    int scale = 1;
#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_UNDEFINED__)
    scale = 4;
#endif
    const int bench_rounds = 1;
    const int reps_dot = 8 / scale > 0 ? 8 / scale : 1;
    const int reps_dot_l1 = 1000 / scale > 0 ? 1000 / scale : 1;
    const int reps_axpy = 8 / scale > 0 ? 8 / scale : 1;
    const int reps_hyp = 200 / scale > 0 ? 200 / scale : 1;
    const int reps_exp = 10000 / scale > 0 ? 10000 / scale : 1;
    const int reps_q = 200 / scale > 0 ? 200 / scale : 1;
    const int reps_gemm = 4 / scale > 0 ? 4 / scale : 1;
    const int reps_act = 40 / scale > 0 ? 40 / scale : 1;

    enum { BK_DOT, BK_DOT_L1, BK_AXPY, BK_NORM, BK_MOB, BK_TRANS, BK_Q8, BK_Q4,
           BK_FP16, BK_GEMM, BK_FAST_GEMM, BK_RMSSWIGLU, BK_FASTTANH, BK_EXP,
           BK_COUNT };
    static const char *knames[BK_COUNT] = {
        "dot_f32", "dot_f32_l1", "axpy_f32", "norm2_f32", "mobius_add",
        "parallel_transport", "q8_0_dot", "q4_k_dot", "fp16_dot", "gemm_128",
        "fast_gemm_128", "rmsnorm_swiglu", "fast_tanh_vec", "exp_map_zero"
    };
    double t[BK_COUNT][3];
    for (int k = 0; k < BK_COUNT; k++) {
        for (int ti = 0; ti < 3; ti++) t[k][ti] = 1e30;
    }

    BENCH_KERNEL(BK_DOT, reps_dot, g_bench_sink += wubu_kdot_f32(a, b, n1));
    BENCH_KERNEL(BK_DOT_L1, reps_dot_l1, g_bench_sink += wubu_kdot_f32(a, b, 2048u));
    BENCH_KERNEL(BK_AXPY, reps_axpy, wubu_kaxpy_f32(0.25f, a, c, n1));
    BENCH_KERNEL(BK_NORM, reps_dot, g_bench_sink += wubu_knorm2_f32(a, n1));
    BENCH_KERNEL(BK_MOB, reps_hyp, wubu_kmobius_add_f32(0.6f, u, v, o, dh));
    BENCH_KERNEL(BK_TRANS, reps_hyp,
                 wubu_kparallel_transport_f32(0.6f, u, v, a, o, dh));
    BENCH_KERNEL(BK_Q8, reps_q, g_bench_sink += wubu_kdot_q8_0(q8, xq8, nq8));
    BENCH_KERNEL(BK_Q4, reps_q, g_bench_sink += wubu_kdot_q4_k(q4, xq4, nq4));
    BENCH_KERNEL(BK_FP16, reps_q, g_bench_sink += wubu_kdot_fp16(fp, xfp, nfp));
    BENCH_KERNEL(BK_GEMM, reps_gemm,
                 g_bench_sink += wubu_kcached_gemm_f32(M, N, K, A, false, B, false,
                                                       C, false, &gcfg));
    BENCH_KERNEL(BK_FAST_GEMM, reps_gemm,
                 g_bench_sink += wubu_kfast_gemm_f32(M, N, K, A, false, B, false,
                                                     C, false));
    BENCH_KERNEL(BK_RMSSWIGLU, reps_act,
                 wubu_kfused_rmsnorm_swiglu_f32(a, wgt, gat, upp, act_out, nact, 1e-5f));
    BENCH_KERNEL(BK_FASTTANH, reps_act,
                 wubu_kfast_tanh_vec_f32(a, act_out, nact));
    BENCH_KERNEL(BK_EXP, reps_exp, wubu_kexp_map_zero_f32(0.6f, u, o, dh));

    printf("%-18s %10s", "kernel", "scalar_us");
    for (int ti = 1; ti < n_targets; ti++) {
        printf("  %10s(x)", wubu_kernel_isa_name(targets[ti]));
    }
    printf("\n");
    for (int k = 0; k < BK_COUNT; k++) {
        double base = t[k][0];
        printf("%-18s %10.2f", knames[k], base * 1e6);
        for (int ti = 1; ti < n_targets; ti++) {
            double cur = t[k][ti];
            double speedup = (cur > 0.0) ? base / cur : 0.0;
            printf("  %10.2f(%5.2fx)", cur * 1e6, speedup);
        }
        printf("\n");
    }

#if !defined(__SANITIZE_ADDRESS__) && !defined(__SANITIZE_UNDEFINED__)
    for (int ti = 1; ti < n_targets; ti++) {
        const char *name = wubu_kernel_isa_name(targets[ti]);
        double gemm_x = (t[BK_GEMM][ti] > 0.0) ? t[BK_GEMM][0] / t[BK_GEMM][ti] : 0.0;
        double act_x = (t[BK_RMSSWIGLU][ti] > 0.0)
                           ? t[BK_RMSSWIGLU][0] / t[BK_RMSSWIGLU][ti] : 0.0;
        double exp_x = (t[BK_EXP][ti] > 0.0) ? t[BK_EXP][0] / t[BK_EXP][ti] : 0.0;
        CHECK(gemm_x >= 10.0, "gemm %s speedup %.2fx >= 10x", name, gemm_x);
        CHECK(act_x >= 10.0, "rmsnorm_swiglu %s speedup %.2fx >= 10x", name, act_x);
        CHECK(exp_x >= 10.0, "exp_map_zero %s speedup %.2fx >= 10x", name, exp_x);
    }
#endif

    free(a); free(b); free(c); free(u); free(v); free(o); free(xq8); free(xq4);
    free(xfp); free(q8); free(q4); free(fp); free(A); free(B); free(C);
    free(gat); free(upp); free(wgt); free(act_out);
    wubu_kernel_set_forced_isa(orig);
}

static void softmax_ref_scalar(const float *x, float *out, size_t n, double *lse_out)
{
    double mx = -1e300;
    for (size_t i = 0; i < n; i++) {
        double v = (double)x[i];
        if (v > mx) mx = v;
    }
    double sum = 0.0;
    for (size_t i = 0; i < n; i++) {
        double e = exp((double)x[i] - mx);
        out[i] = (float)e;
        sum += e;
    }
    for (size_t i = 0; i < n; i++) out[i] = (float)((double)out[i] / sum);
    if (lse_out) *lse_out = mx + log(sum);
}

static void test_softmax_microbench(void)
{
    printf("\n=== 11. Fused SIMD RMSNorm / softmax micro-benchmark (W2500-2531/2535) ===\n");
    WuBuKernelIsa orig = wubu_kernel_forced_isa();
    WuBuKernelIsa targets[3];
    int n_targets = 0;
    collect_targets(targets, &n_targets);

    const size_t n = 1u << 16;
    const float eps = 1e-5f;
    Rng rng = {0x9e3779b97f4a7c15ULL};
    float *x = (float *)calloc(n, sizeof(float));
    float *w = (float *)calloc(n, sizeof(float));
    float *out = (float *)calloc(n, sizeof(float));
    float *ref_rms = (float *)calloc(n, sizeof(float));
    float *ref_sm = (float *)calloc(n, sizeof(float));
    CHECK(x && w && out && ref_rms && ref_sm, "alloc softmax microbench buffers");
    if (!x || !w || !out || !ref_rms || !ref_sm) {
        free(x); free(w); free(out); free(ref_rms); free(ref_sm);
        wubu_kernel_set_forced_isa(orig);
        return;
    }

    fill_random(&rng, x, n, -4.0f, 4.0f);
    fill_random(&rng, w, n, 0.5f, 1.5f);

    double sumsq = 0.0;
    for (size_t i = 0; i < n; i++) sumsq += (double)x[i] * (double)x[i];
    double inv_rms = 1.0 / sqrt(sumsq / (double)n + (double)eps);
    for (size_t i = 0; i < n; i++)
        ref_rms[i] = (float)((double)x[i] * inv_rms * (double)w[i]);

    double lse_ref = 0.0;
    softmax_ref_scalar(x, ref_sm, n, &lse_ref);

    for (int ti = 0; ti < n_targets; ti++) {
        const char *name = wubu_kernel_isa_name(targets[ti]);
        wubu_kernel_set_forced_isa(targets[ti]);
        wubu_krmsnorm_f32(x, w, out, n, eps);
        float rms_err = max_abs_diff(out, ref_rms, n);
        CHECK(rms_err < 1e-5f, "rmsnorm microbench parity %s err=%g",
              name, (double)rms_err);
        double lse = wubu_kfused_softmax_f32(x, out, n);
        float sm_err = max_abs_diff(out, ref_sm, n);
        CHECK(sm_err < 1e-5f, "softmax microbench parity %s err=%g",
              name, (double)sm_err);
        CHECK(fabs(lse - lse_ref) < 1e-4, "softmax microbench LSE parity %s err=%g",
              name, fabs(lse - lse_ref));
    }

#if !defined(__SANITIZE_ADDRESS__) && !defined(__SANITIZE_UNDEFINED__)
    {
        const int reps = 10;
        double rms_t[3] = {0.0, 0.0, 0.0};
        double sm_t[3] = {0.0, 0.0, 0.0};
        for (int ti = 0; ti < n_targets; ti++) {
            wubu_kernel_set_forced_isa(targets[ti]);
            double best = 1e30;
            for (int r = 0; r < reps; r++) {
                double t0 = now_seconds();
                wubu_krmsnorm_f32(x, w, out, n, eps);
                double dt = now_seconds() - t0;
                if (dt < best) best = dt;
                g_bench_sink += (double)out[0];
            }
            rms_t[ti] = best;
            best = 1e30;
            for (int r = 0; r < reps; r++) {
                double t0 = now_seconds();
                g_bench_sink += wubu_kfused_softmax_f32(x, out, n);
                double dt = now_seconds() - t0;
                if (dt < best) best = dt;
            }
            sm_t[ti] = best;
        }
        printf("%-14s %10s", "kernel", "scalar_us");
        for (int ti = 1; ti < n_targets; ti++)
            printf("  %10s(x)", wubu_kernel_isa_name(targets[ti]));
        printf("\n");
        printf("%-14s %10.2f", "rmsnorm", rms_t[0] * 1e6);
        for (int ti = 1; ti < n_targets; ti++)
            printf("  %10.2f(%5.2fx)", rms_t[ti] * 1e6, rms_t[0] / rms_t[ti]);
        printf("\n");
        printf("%-14s %10.2f", "softmax", sm_t[0] * 1e6);
        for (int ti = 1; ti < n_targets; ti++)
            printf("  %10.2f(%5.2fx)", sm_t[ti] * 1e6, sm_t[0] / sm_t[ti]);
        printf("\n");
        for (int ti = 1; ti < n_targets; ti++) {
            const char *name = wubu_kernel_isa_name(targets[ti]);
            double rms_x = rms_t[0] / rms_t[ti];
            double sm_x = sm_t[0] / sm_t[ti];
            CHECK(rms_x >= 1.5, "rmsnorm %s speedup %.2fx >= 1.5x", name, rms_x);
            CHECK(sm_x >= 1.5, "softmax %s speedup %.2fx >= 1.5x", name, sm_x);
        }
    }
#endif

    free(x); free(w); free(out); free(ref_rms); free(ref_sm);
    wubu_kernel_set_forced_isa(orig);
}

static int kernel_env_int(const char *name, int fallback)
{
    const char *raw = getenv(name);
    if (!raw || !*raw) return fallback;
    char *end = NULL;
    long val = strtol(raw, &end, 10);
    if (!end || *end != '\0' || val < 1 || val > 1000000) return fallback;
    return (int)val;
}

static double kernel_env_double(const char *name, double fallback)
{
    const char *raw = getenv(name);
    if (!raw || !*raw) return fallback;
    char *end = NULL;
    double val = strtod(raw, &end);
    if (!end || *end != '\0' || !isfinite(val) || val <= 0.0) return fallback;
    return val;
}

static double kernel_host_load_per_core(void)
{
    long cpus = sysconf(_SC_NPROCESSORS_ONLN);
    if (cpus < 1) cpus = 1;
    FILE *f = fopen("/proc/loadavg", "r");
    if (!f) return 0.0;
    double load = 0.0;
    if (fscanf(f, "%lf", &load) != 1 || !isfinite(load) || load < 0.0) load = 0.0;
    fclose(f);
    return load / (double)cpus;
}

static int scaling_run_tps(unsigned n_layers, unsigned d_model, unsigned n_heads,
                           unsigned d_ff, unsigned ctx_len,
                           int workers, int steps, int batch, double *tps_out)
{
    if (tps_out) *tps_out = 0.0;
    WuBuConfig cfg = wubu_preset(WUBU_SCALE_BASE);
    cfg.n_layers = n_layers;
    cfg.d_model = d_model;
    cfg.n_heads = n_heads;
    cfg.d_ff = d_ff;
    cfg.ctx_len = ctx_len;
    WuBuModel model;
    memset(&model, 0, sizeof(model));
    if (wubu_init(&model, &cfg, 42u) != 0) return 1;

    const size_t train_len = 2048u;
    uint8_t *train = (uint8_t *)malloc(train_len);
    if (!train) { wubu_free(&model); return 1; }
    for (size_t i = 0; i < train_len; i++)
        train[i] = (uint8_t)((i * 131u + 7u) % 61u + 'a');

    WuBuTrainConfig tcfg;
    memset(&tcfg, 0, sizeof(tcfg));
    tcfg.steps = steps;
    tcfg.batch_size = batch;
    tcfg.num_workers = workers;
    tcfg.lr_max = 1e-3;
    tcfg.seed = 42;
    tcfg.eval_every = 0;
    WuBuTrainStats st;
    memset(&st, 0, sizeof(st));
    int rc = wubu_train(&model, train, train_len, train, 1024u, &tcfg, &st);
    double tps = (rc == 0) ? st.tok_per_sec : 0.0;
    if (!(tps > 0.0) && st.elapsed_sec > 0.0)
        tps = (double)st.total_tokens / st.elapsed_sec;
    if (tps_out) *tps_out = tps;

    wubu_free(&model);
    free(train);
    return rc;
}

/* Default-suite path: tiny deterministic config, never a timing assertion
 * under sanitizers. The heavy D16 proof runs only via `--scaling-gate`. */
static void test_scaling_smoke(void)
{
    printf("\n=== 12. Deterministic tiny training scaling smoke (D16 default path) ===\n");
    double tps1 = 0.0, tps2 = 0.0;
    int rc1 = scaling_run_tps(2u, 32u, 4u, 64u, 16u, 1, 1, 1, &tps1);
    int rc2 = scaling_run_tps(2u, 32u, 4u, 64u, 16u, 2, 1, 1, &tps2);
    CHECK(rc1 == 0, "tiny smoke 1-worker training rc=%d", rc1);
    CHECK(rc2 == 0, "tiny smoke 2-worker training rc=%d", rc2);
#if !defined(__SANITIZE_ADDRESS__) && !defined(__SANITIZE_UNDEFINED__)
    CHECK(tps1 > 0.0, "tiny smoke 1-worker throughput > 0");
    CHECK(tps2 > 0.0, "tiny smoke 2-worker throughput > 0");
#endif
    printf("  tiny smoke: 1 worker %.1f tok/s, 2 workers %.1f tok/s\n", tps1, tps2);

    /* Regression: a preset config with ssm_mask set and attn_window 0 derives
     * attention weights during wubu_init; wubu_count_params must match. */
    WuBuConfig pcfg = wubu_preset(WUBU_SCALE_BASE);
    pcfg.n_layers = 2u; pcfg.d_model = 32u; pcfg.n_heads = 4u;
    pcfg.d_ff = 64u; pcfg.ctx_len = 16u;
    WuBuModel pm;
    memset(&pm, 0, sizeof(pm));
    int prc = wubu_init(&pm, &pcfg, 42u);
    CHECK(prc == 0, "preset layout probe init rc=%d", prc);
    if (prc == 0) {
        CHECK(wubu_count_params(&pcfg) == pm.n_params,
              "wubu_count_params %zu matches wubu_init n_params %zu",
              wubu_count_params(&pcfg), pm.n_params);
        wubu_free(&pm);
    }
}

/* D16 proof: deterministic 1.2M / 8M parameter throughput with 1 vs N workers.
 * Run explicitly via `make scaling-gate` (test_kernels --scaling-gate). */
static void test_scaling_throughput_gate(void)
{
    printf("\n=== D16 Deterministic 1.2M / 8M training throughput scaling (1 vs %d workers) ===\n",
           kernel_env_int("WUBU_SCALING_GATE_WORKERS", 4));
    int steps = kernel_env_int("WUBU_SCALING_GATE_STEPS", 2);
    int batch = kernel_env_int("WUBU_SCALING_GATE_BATCH", 4);
    int workers = kernel_env_int("WUBU_SCALING_GATE_WORKERS", 4);
    double min_speedup = kernel_env_double("WUBU_SCALING_GATE_MIN_SPEEDUP", 1.05);
    double max_load = kernel_env_double("WUBU_SCALING_GATE_MAX_LOAD", 0.25);
    double load_per_core = kernel_host_load_per_core();
    int contended = load_per_core > max_load;
    int trials = contended ? 1 : kernel_env_int("WUBU_SCALING_GATE_TRIALS", 2);
#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_UNDEFINED__)
    const int assert_scaling = 0;
#else
    const int assert_scaling = !contended;
#endif
    if (contended) {
        printf("  host load/core %.2f > %.2f: timing assertion skipped (external contention)\n",
               load_per_core, max_load);
    }
    /* Dims are chosen so the all-designs-on layout lands inside the fixed
     * 1.2M / 8M parameter bands below (params = wubu_count_params, resolved
     * with the same derived defaults wubu_init applies). */
    static const struct {
        const char *label;
        unsigned n_layers, d_model, n_heads, d_ff, ctx_len;
        size_t min_params, max_params;
    } models[2] = {
        { "1.2M",  5u, 128u, 16u, 208u, 64u, 1150000u, 1350000u },
        { "8M",   12u, 224u,  8u, 256u, 64u, 7500000u, 8500000u },
    };
    for (int mi = 0; mi < 2; mi++) {
        WuBuConfig cfg = wubu_preset(WUBU_SCALE_BASE);
        cfg.n_layers = models[mi].n_layers;
        cfg.d_model = models[mi].d_model;
        cfg.n_heads = models[mi].n_heads;
        cfg.d_ff = models[mi].d_ff;
        cfg.ctx_len = models[mi].ctx_len;
        size_t n_params = wubu_count_params(&cfg);
        printf("  %s config: %zu params (L=%u d=%u H=%u ff=%u ctx=%u)\n",
               models[mi].label, n_params, cfg.n_layers, cfg.d_model,
               cfg.n_heads, cfg.d_ff, cfg.ctx_len);
        CHECK(n_params >= models[mi].min_params && n_params <= models[mi].max_params,
              "%s parameter count %zu within [%zu, %zu]", models[mi].label,
              n_params, models[mi].min_params, models[mi].max_params);

        /* The reported parameter count must match what wubu_init allocates. */
        WuBuModel layout_probe;
        memset(&layout_probe, 0, sizeof(layout_probe));
        int probe_rc = wubu_init(&layout_probe, &cfg, 42u);
        CHECK(probe_rc == 0, "%s layout probe init rc=%d", models[mi].label, probe_rc);
        if (probe_rc == 0) {
            CHECK(layout_probe.n_params == n_params,
                  "%s wubu_count_params %zu matches wubu_init n_params %zu",
                  models[mi].label, n_params, layout_probe.n_params);
            wubu_free(&layout_probe);
        }

        double tps1 = 0.0, tpsn = 0.0;
        int rc1 = 0, rcn = 0;
        for (int t = 0; t < trials; t++) {
            double tps = 0.0;
            rc1 = scaling_run_tps(models[mi].n_layers, models[mi].d_model,
                                  models[mi].n_heads, models[mi].d_ff,
                                  models[mi].ctx_len, 1, steps, batch, &tps);
            if (tps > tps1) tps1 = tps;
            rcn = scaling_run_tps(models[mi].n_layers, models[mi].d_model,
                                  models[mi].n_heads, models[mi].d_ff,
                                  models[mi].ctx_len, workers, steps, batch, &tps);
            if (tps > tpsn) tpsn = tps;
        }
        CHECK(rc1 == 0, "%s 1-worker training rc=%d", models[mi].label, rc1);
        CHECK(rcn == 0, "%s %d-worker training rc=%d", models[mi].label, workers, rcn);
        double scale_x = (tps1 > 0.0) ? tpsn / tps1 : 0.0;
        printf("  %s throughput: 1 worker %.1f tok/s, %d workers %.1f tok/s (%.2fx, best of %d)\n",
               models[mi].label, tps1, workers, tpsn, scale_x, trials);
        CHECK(tps1 > 0.0, "%s 1-worker throughput > 0", models[mi].label);
        CHECK(tpsn > 0.0, "%s %d-worker throughput > 0", models[mi].label, workers);
        if (assert_scaling) {
            CHECK(scale_x >= min_speedup,
                  "%s 1->%d worker scaling %.2fx >= %.2fx (no regression under contention)",
                  models[mi].label, workers, scale_x, min_speedup);
        }
        (void)scale_x;
    }
}

static uint32_t max_ulp_diff_vec(const float *a, const float *b, size_t n)
{
    uint32_t m = 0u;
    for (size_t i = 0; i < n; i++) {
        uint32_t d = f32_ulp_dist(a[i], b[i]);
        if (d > m) m = d;
    }
    return m;
}

/* =========================================================================
 * Machine-readable benchmarks for the kernel scaling gate (D16 large-shape
 * GEMM throughput + D18 hot-path SIMD RMSNorm/softmax). Each mode prints a
 * single strict JSON object; every threshold lives in the gate script.
 * ========================================================================= */

static double bench_monotonic_s(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

/* Observed clock of the CPU currently running this thread, in MHz.
 * Used by the scaling gate to separate core-clock changes (single-core turbo /
 * all-core AVX license) from real per-core contention. Returns 0 if the
 * platform does not expose cpufreq. */
static double bench_cpu_mhz(void)
{
#if defined(__linux__)
    int cpu = sched_getcpu();
    if (cpu < 0) return 0.0;
    char path[128];
    snprintf(path, sizeof(path),
             "/sys/devices/system/cpu/cpu%d/cpufreq/scaling_cur_freq", cpu);
    FILE *f = fopen(path, "r");
    if (!f) return 0.0;
    long khz = 0;
    if (fscanf(f, "%ld", &khz) != 1) khz = 0;
    fclose(f);
    return (double)khz / 1000.0;
#else
    return 0.0;
#endif
}

static int kernel_gemm_bench_mode(const char *shape, int iters)
{
    size_t M = 0u, N = 0u, K = 0u;
    if (strcmp(shape, "1m") == 0) {
        M = 256u; N = 1152u; K = 1024u;
    } else if (strcmp(shape, "8m") == 0) {
        M = 256u; N = 2048u; K = 4096u;
    } else {
        fprintf(stderr, "unknown gemm shape: %s\n", shape);
        return 2;
    }
    if (iters < 1) iters = 1;

    float *A = (float *)malloc(M * K * sizeof(float));
    float *B = (float *)malloc(N * K * sizeof(float));
    float *C = (float *)malloc(M * N * sizeof(float));
    if (!A || !B || !C) {
        free(A); free(B); free(C);
        return 2;
    }
    Rng rng = {0x123456789abcdefULL};
    fill_random(&rng, A, M * K, -1.0f, 1.0f);
    fill_random(&rng, B, N * K, -1.0f, 1.0f);
    if (wubu_kfast_gemm_f32(M, N, K, A, false, B, true, C, false) != 0) {
        free(A); free(B); free(C);
        return 2;
    }

    double max_rel = 0.0;
    for (size_t s = 0u; s < 8u; s++) {
        size_t i = (s * 7919u + 3u) % M;
        size_t j = (s * 104729u + 11u) % N;
        double ref = 0.0;
        for (size_t k = 0; k < K; k++)
            ref += (double)A[i * K + k] * (double)B[j * K + k];
        double denom = fabs(ref) > 1e-30 ? fabs(ref) : 1e-30;
        double rel = fabs((double)C[i * N + j] - ref) / denom;
        if (rel > max_rel) max_rel = rel;
    }

    int finite = 1;
    for (size_t i = 0; i < M * N; i++) {
        if (!isfinite(C[i])) { finite = 0; break; }
    }

    struct timespec c0, c1;
    double mhz0 = bench_cpu_mhz();
    double t0 = bench_monotonic_s();
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &c0);
    for (int it = 0; it < iters; it++)
        (void)wubu_kfast_gemm_f32(M, N, K, A, false, B, true, C, false);
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &c1);
    double wall = bench_monotonic_s() - t0;
    double mhz1 = bench_cpu_mhz();
    double mhz = (mhz0 > 0.0 && mhz1 > 0.0) ? 0.5 * (mhz0 + mhz1)
               : (mhz0 > 0.0 ? mhz0 : mhz1);
    double cpu = (double)(c1.tv_sec - c0.tv_sec) + (double)(c1.tv_nsec - c0.tv_nsec) * 1e-9;
    if (!(wall > 0.0) || !isfinite(wall)) wall = 1e-9;
    if (!(cpu > 0.0) || !isfinite(cpu)) cpu = 1e-9;
    double flops = 2.0 * (double)M * (double)N * (double)K * (double)iters;
    double gflops = flops / cpu / 1e9;
    double wall_gflops = flops / wall / 1e9;

    double checksum = 0.0;
    for (size_t i = 0; i < M * N; i += 997u) checksum += (double)C[i];

    printf("KERNEL_GEMM_JSON {\"schema\":\"wubu_kernel_gemm_bench\",\"shape\":\"%s\","
           "\"M\":%zu,\"N\":%zu,\"K\":%zu,\"weights\":%zu,\"iters\":%d,"
           "\"elapsed_s\":%.12g,\"cpu_s\":%.12g,\"gflops\":%.12g,"
           "\"wall_gflops\":%.12g,\"cpu_mhz\":%.12g,\"max_rel_err\":%.12g,"
           "\"checksum\":%.17g,\"finite\":%s}\n",
           shape, M, N, K, K * N, iters, wall, cpu, gflops,
           wall_gflops, mhz, max_rel, checksum, finite ? "true" : "false");

    free(A); free(B); free(C);
    return (finite && isfinite(gflops) && isfinite(wall_gflops) && isfinite(max_rel)) ? 0 : 1;
}

static int kernel_simd_bench_mode(void)
{
    const size_t n = 1u << 16;
    const float eps = 1e-5f;
    const int reps = 10;
    WuBuKernelIsa orig = wubu_kernel_forced_isa();
    WuBuKernelCaps caps = wubu_kernel_detect_caps();
    WuBuKernelIsa kernel_isa = WUBU_KERNEL_ISA_SCALAR;
    if (caps.avx512f) kernel_isa = WUBU_KERNEL_ISA_AVX512F;
    else if (caps.avx2 && caps.fma) kernel_isa = WUBU_KERNEL_ISA_AVX2;

    Rng rng = {0x9e3779b97f4a7c15ULL};
    float *x = (float *)calloc(n, sizeof(float));
    float *w = (float *)calloc(n, sizeof(float));
    float *out = (float *)calloc(n, sizeof(float));
    float *ref_rms = (float *)calloc(n, sizeof(float));
    float *ref_sm = (float *)calloc(n, sizeof(float));
    if (!x || !w || !out || !ref_rms || !ref_sm) {
        free(x); free(w); free(out); free(ref_rms); free(ref_sm);
        return 2;
    }
    fill_random(&rng, x, n, -4.0f, 4.0f);
    fill_random(&rng, w, n, 0.5f, 1.5f);

    double sumsq = 0.0;
    for (size_t i = 0; i < n; i++) sumsq += (double)x[i] * (double)x[i];
    double inv_rms = 1.0 / sqrt(sumsq / (double)n + (double)eps);
    for (size_t i = 0; i < n; i++)
        ref_rms[i] = (float)((double)x[i] * inv_rms * (double)w[i]);

    double mx = -1e300, sum = 0.0;
    for (size_t i = 0; i < n; i++) if ((double)x[i] > mx) mx = (double)x[i];
    for (size_t i = 0; i < n; i++) {
        double e = exp((double)x[i] - mx);
        ref_sm[i] = (float)e;
        sum += e;
    }
    for (size_t i = 0; i < n; i++) ref_sm[i] = (float)((double)ref_sm[i] / sum);

    double rms_scalar = 1e30, sm_scalar = 1e30;
    wubu_kernel_set_forced_isa(WUBU_KERNEL_ISA_SCALAR);
    for (int r = 0; r < reps; r++) {
        double t0 = bench_monotonic_s();
        wubu_krmsnorm_f32(x, w, out, n, eps);
        double dt = bench_monotonic_s() - t0;
        if (dt < rms_scalar) rms_scalar = dt;
        g_bench_sink += (double)out[0];
        t0 = bench_monotonic_s();
        g_bench_sink += wubu_kfused_softmax_f32(x, out, n);
        dt = bench_monotonic_s() - t0;
        if (dt < sm_scalar) sm_scalar = dt;
    }

    double rms_kernel = 1e30, sm_kernel = 1e30;
    wubu_kernel_set_forced_isa(kernel_isa);
    for (int r = 0; r < reps; r++) {
        double t0 = bench_monotonic_s();
        wubu_krmsnorm_f32(x, w, out, n, eps);
        double dt = bench_monotonic_s() - t0;
        if (dt < rms_kernel) rms_kernel = dt;
        g_bench_sink += (double)out[0];
        t0 = bench_monotonic_s();
        g_bench_sink += wubu_kfused_softmax_f32(x, out, n);
        dt = bench_monotonic_s() - t0;
        if (dt < sm_kernel) sm_kernel = dt;
    }

    int finite = 1;
    wubu_krmsnorm_f32(x, w, out, n, eps);
    double rms_rel = 0.0;
    for (size_t i = 0; i < n; i++) {
        double denom = fabs((double)ref_rms[i]) > 1e-30 ? fabs((double)ref_rms[i]) : 1e-30;
        double rel = fabs((double)out[i] - (double)ref_rms[i]) / denom;
        if (rel > rms_rel) rms_rel = rel;
        if (!isfinite(out[i])) finite = 0;
    }
    double lse = wubu_kfused_softmax_f32(x, out, n);
    double sm_rel = 0.0;
    for (size_t i = 0; i < n; i++) {
        double denom = fabs((double)ref_sm[i]) > 1e-30 ? fabs((double)ref_sm[i]) : 1e-30;
        double rel = fabs((double)out[i] - (double)ref_sm[i]) / denom;
        if (rel > sm_rel) sm_rel = rel;
        if (!isfinite(out[i])) finite = 0;
    }
    if (!isfinite(lse)) finite = 0;

    if (!(rms_scalar > 0.0) || !isfinite(rms_scalar)) rms_scalar = 1e-9;
    if (!(sm_scalar > 0.0) || !isfinite(sm_scalar)) sm_scalar = 1e-9;
    if (!(rms_kernel > 0.0) || !isfinite(rms_kernel)) rms_kernel = 1e-9;
    if (!(sm_kernel > 0.0) || !isfinite(sm_kernel)) sm_kernel = 1e-9;

    printf("KERNEL_SIMD_JSON {\"schema\":\"wubu_kernel_simd_bench\",\"isa\":\"%s\","
           "\"n\":%zu,\"reps\":%d,"
           "\"rmsnorm\":{\"scalar_us\":%.12g,\"kernel_us\":%.12g,"
           "\"speedup\":%.12g,\"max_rel_err\":%.12g},"
           "\"softmax\":{\"scalar_us\":%.12g,\"kernel_us\":%.12g,"
           "\"speedup\":%.12g,\"max_rel_err\":%.12g},"
           "\"finite\":%s}\n",
           wubu_kernel_isa_name(kernel_isa), n, reps,
           rms_scalar * 1e6, rms_kernel * 1e6, rms_scalar / rms_kernel, rms_rel,
           sm_scalar * 1e6, sm_kernel * 1e6, sm_scalar / sm_kernel, sm_rel,
           finite ? "true" : "false");

    free(x); free(w); free(out); free(ref_rms); free(ref_sm);
    wubu_kernel_set_forced_isa(orig);
    return finite ? 0 : 1;
}

/* D18 hot-path probe: one steady-state model forward on the gate benchmark
 * shape. The wired RMSNorm/softmax path (and any scalar-ISA kernel fallback)
 * notes every scalar libm exp/log call; the gate fails if that count exceeds
 * its configured budget. */
static int kernel_hotpath_bench_mode(void)
{
    WuBuConfig cfg = wubu_preset(WUBU_SCALE_BASE);
    cfg.n_layers = 1u;
    cfg.d_model = 32u;
    cfg.n_heads = 2u;
    cfg.d_ff = 64u;
    cfg.ctx_len = 8u;
    cfg.lambda_conf = 0.0f;
    cfg.n_loops = 1u;

    WuBuModel m;
    memset(&m, 0, sizeof(m));
    if (wubu_init(&m, &cfg, 42u) != 0) return 2;

    const size_t seq_len = 2u;
    uint8_t tok[3];
    for (size_t i = 0; i < sizeof(tok); i++)
        tok[i] = (uint8_t)((i * 13u + 7u) % 61u + 'a');

    (void)wubu_seq_forward_backward(&m, tok, seq_len, NULL, NULL);

    wubu_kernel_scalar_transcendental_reset();
    double loss = wubu_seq_forward_backward(&m, tok, seq_len, NULL, NULL);
    uint64_t scalar_calls = wubu_kernel_scalar_transcendental_count();
    int finite = isfinite(loss) ? 1 : 0;

    printf("KERNEL_HOTPATH_JSON {\"schema\":\"wubu_kernel_hotpath_bench\","
           "\"n_layers\":%u,\"d_model\":%u,\"n_heads\":%u,\"d_ff\":%u,"
           "\"seq_len\":%zu,\"lambda_conf\":%.12g,"
           "\"scalar_transcendental_calls\":%llu,"
           "\"loss\":%.12g,\"finite\":%s}\n",
           cfg.n_layers, cfg.d_model, cfg.n_heads, cfg.d_ff, seq_len,
           (double)cfg.lambda_conf, (unsigned long long)scalar_calls,
           loss, finite ? "true" : "false");

    wubu_free(&m);
    return finite ? 0 : 1;
}

int main(int argc, char **argv)
{
    setvbuf(stdout, NULL, _IOLBF, 0);
    if (argc > 1 && strcmp(argv[1], "--gemm-bench") == 0) {
        const char *shape = (argc > 2) ? argv[2] : "1m";
        int iters = (argc > 3) ? atoi(argv[3]) : 8;
        return kernel_gemm_bench_mode(shape, iters);
    }
    if (argc > 1 && strcmp(argv[1], "--simd-bench") == 0)
        return kernel_simd_bench_mode();
    if (argc > 1 && strcmp(argv[1], "--hotpath-bench") == 0)
        return kernel_hotpath_bench_mode();
    if (argc > 1 && strcmp(argv[1], "--scaling-gate") == 0) {
        printf("=== WuBu D16 Scaling Gate (explicit invocation) ===\n");
        test_softmax_microbench();
        test_scaling_throughput_gate();
        printf("\n=== Summary: %d checks, %d failures ===\n", g_checks, g_failures);
        return (g_failures == 0) ? 0 : 1;
    }
    printf("=== WuBu Wave 8C Kernel Suite (35 W2500 upgrades) ===\n");
    test_dispatch_and_primitives();
    test_kernel_boundary_edges();
    test_hyperbolic_forward();
    test_hyperbolic_gradients();
    test_q8_0();
    test_q4_k();
    test_fp16();
    test_gemm();
    test_model_matmul();
    test_fast_gemm();
    test_activations();
    test_fast_math();
    test_benchmarks();
    test_softmax_microbench();
    test_scaling_smoke();
    printf("\n=== Summary: %d checks, %d failures ===\n", g_checks, g_failures);
    return (g_failures == 0) ? 0 : 1;
}
