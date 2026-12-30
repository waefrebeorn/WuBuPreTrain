/*
 * test_wubu_gpu_backend.c -- strict numerical + lifecycle tests for the WuBu
 * GPU backend CPU reference path (and matching device kernels when present).
 */
#include "../src/wubu_gpu_backend.h"

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_failures = 0;

#define CHECK(cond)                                                          \
    do {                                                                     \
        if (!(cond)) {                                                       \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);  \
            g_failures++;                                                    \
        }                                                                    \
    } while (0)

static unsigned int rng_next(unsigned int *state)
{
    *state = (*state) * 1664525u + 1013904223u;
    return *state;
}

static float rng_unit(unsigned int *state)
{
    return (float)((rng_next(state) >> 8) & 0x00FFFFFFu) / 16777216.0f;
}

static float rng_signed(unsigned int *state)
{
    return rng_unit(state) * 2.0f - 1.0f;
}

static int all_finite(const float *a, size_t n)
{
    for (size_t i = 0; i < n; i++) {
        if (!isfinite(a[i])) return 0;
    }
    return 1;
}

static double max_abs_diff(const float *a, const float *b, size_t n)
{
    double m = 0.0;
    for (size_t i = 0; i < n; i++) {
        double d = fabs((double)a[i] - (double)b[i]);
        if (d > m) m = d;
    }
    return m;
}

static double max_abs_value(const float *a, size_t n)
{
    double m = 0.0;
    for (size_t i = 0; i < n; i++) {
        double d = fabs((double)a[i]);
        if (d > m) m = d;
    }
    return m;
}

static void fill_unit_direction(float *dst, size_t dim, unsigned int *state)
{
    double ss = 0.0;
    for (size_t i = 0; i < dim; i++) {
        float v = rng_signed(state);
        dst[i] = v;
        ss += (double)v * (double)v;
    }
    double inv = (ss > 0.0) ? (1.0 / sqrt(ss)) : 0.0;
    for (size_t i = 0; i < dim; i++) dst[i] = (float)((double)dst[i] * inv);
}

static void fill_ball_rows(float *dst, size_t batch, size_t dim,
                           double max_radius, unsigned int *state)
{
    for (size_t b = 0; b < batch; b++) {
        float *row = dst + b * dim;
        fill_unit_direction(row, dim, state);
        double frac = 0.2 + 0.79 * (double)b / (double)(batch - 1u);
        double rad = max_radius * frac;
        for (size_t i = 0; i < dim; i++) row[i] = (float)((double)row[i] * rad);
    }
}

static void test_detect_buffer_bench(void)
{
    WuBuGpuDeviceInfo info;
    WuBuGpuBackendKind kind = wubu_gpu_detect_device(&info);
    CHECK(kind == WUBU_GPU_NONE_CPU || kind == WUBU_GPU_CUDA ||
          kind == WUBU_GPU_HIP);
    CHECK(info.kind == kind);
    CHECK(info.available == (kind != WUBU_GPU_NONE_CPU));
    CHECK(info.name[0] != '\0');
    const char *detect_name = wubu_gpu_backend_name(kind);
    CHECK(detect_name != NULL && detect_name[0] != '\0');
    CHECK(strcmp(detect_name, "cpu") == 0 || strcmp(detect_name, "cuda") == 0 ||
          strcmp(detect_name, "hip") == 0);

    WuBuGpuBuffer buf;
    CHECK(wubu_gpu_buffer_alloc(&buf, 16u * sizeof(float), true) == 0);
    CHECK(buf.data != NULL);
    CHECK(buf.bytes == 16u * sizeof(float));
    float src[16], dst[16];
    for (size_t i = 0; i < 16u; i++) src[i] = (float)i * 0.5f - 3.0f;
    memset(dst, 0, sizeof(dst));
    CHECK(wubu_gpu_buffer_write(&buf, src, sizeof(src)) == 0);
    CHECK(wubu_gpu_buffer_read(dst, &buf, sizeof(dst)) == 0);
    CHECK(memcmp(src, dst, sizeof(src)) == 0);
    CHECK(wubu_gpu_buffer_host_ptr(&buf) != NULL);
    CHECK(wubu_gpu_buffer_free(&buf) == 0);
    CHECK(buf.data == NULL);
    CHECK(wubu_gpu_buffer_free(&buf) == 0);

    WuBuGpuDeviceInfo cpu_info;
    memset(&cpu_info, 0, sizeof(cpu_info));
    CHECK(wubu_gpu_select_backend("cpu", 0, &cpu_info) == 0);
    CHECK(cpu_info.kind == WUBU_GPU_NONE_CPU);
    CHECK(cpu_info.available);

    WuBuGpuBenchConfig bcfg;
    bcfg.batch = 8u;
    bcfg.dim = 32u;
    bcfg.iterations = 4u;
    bcfg.curvature = 1.0f;
    bcfg.max_norm = 1.0f;
    bcfg.domain_eps = 1e-6f;
    bcfg.rmsnorm_eps = 1e-5f;
    bcfg.block_size = 64u;
    WuBuGpuBenchResult res;
    CHECK(wubu_gpu_self_bench(&bcfg, &res) == 0);
    CHECK(res.ok);
    CHECK(res.elapsed_ms > 0.0);
    CHECK(res.gflops > 0.0);
    CHECK(res.elements_per_sec > 0.0);
    CHECK(strcmp(res.backend_name, "cpu") == 0);
    CHECK(isfinite(res.checksum));
    printf("[bench] backend=%s elapsed=%.4f ms gflops=%.4f elements/s=%.3e\n",
           res.backend_name, res.elapsed_ms, res.gflops, res.elements_per_sec);

    /* When a CUDA device exists, run the same bench on the device and leave
     * CUDA active so the numerical parity + dispatch-step suites below really
     * exercise the device rather than comparing the CPU backend to itself. */
    WuBuGpuDeviceInfo cuda_info;
    memset(&cuda_info, 0, sizeof(cuda_info));
    int cuda_rc = wubu_gpu_select_backend("cuda", 0, &cuda_info);
    if (cuda_rc == 0 && cuda_info.kind == WUBU_GPU_CUDA) {
        WuBuGpuBenchResult cres;
        CHECK(wubu_gpu_self_bench(&bcfg, &cres) == 0);
        CHECK(cres.ok);
        CHECK(cres.kind == WUBU_GPU_CUDA);
        CHECK(strcmp(cres.backend_name, "cuda") == 0);
        CHECK(cres.elapsed_ms > 0.0);
        CHECK(cres.gflops > 0.0);
        CHECK(cres.elements_per_sec > 0.0);
        CHECK(isfinite(cres.checksum));
        printf("[bench] backend=%s elapsed=%.4f ms gflops=%.4f elements/s=%.3e\n",
               cres.backend_name, cres.elapsed_ms, cres.gflops, cres.elements_per_sec);
    } else {
        CHECK(cuda_rc == -2);
        printf("[bench] cuda unavailable in this build/host (rc=%d); device paths skipped\n",
               cuda_rc);
        CHECK(wubu_gpu_select_backend("cpu", 0, &cpu_info) == 0);
    }
}

static void test_ball_roundtrip(void)
{
    const float curvatures[3] = {0.1f, 1.0f, 2.5f};
    const size_t dim = 16u;
    const size_t batch = 6u;
    unsigned int state = 4242u;

    for (size_t ci = 0; ci < 3u; ci++) {
        float c = curvatures[ci];
        double sc = sqrt((double)c);
        double radius = 0.99 / sc;
        double max_tan = atanh(0.99) / sc;

        WuBuGpuBallConfig cfg;
        cfg.curvature = c;
        cfg.max_norm = (float)(0.9999 / sc);
        cfg.domain_eps = 1e-6f;
        cfg.block_size = 64u;

        float *x = (float *)calloc(batch * dim, sizeof(float));
        float *tangent = (float *)calloc(batch * dim, sizeof(float));
        float *recon = (float *)calloc(batch * dim, sizeof(float));
        float *v = (float *)calloc(batch * dim, sizeof(float));
        float *ball = (float *)calloc(batch * dim, sizeof(float));
        float *vrec = (float *)calloc(batch * dim, sizeof(float));
        CHECK(x && tangent && recon && v && ball && vrec);

        fill_ball_rows(x, batch, dim, radius, &state);
        CHECK(all_finite(x, batch * dim));

        CHECK(wubu_gpu_logmap0_f32(&cfg, x, tangent, batch, dim) == 0);
        CHECK(all_finite(tangent, batch * dim));
        CHECK(wubu_gpu_expmap0_f32(&cfg, tangent, recon, batch, dim) == 0);
        CHECK(all_finite(recon, batch * dim));
        double e1 = max_abs_diff(recon, x, batch * dim);
        CHECK(e1 < 1e-5);

        fill_ball_rows(v, batch, dim, max_tan, &state);
        CHECK(wubu_gpu_expmap0_f32(&cfg, v, ball, batch, dim) == 0);
        CHECK(all_finite(ball, batch * dim));
        CHECK(wubu_gpu_logmap0_f32(&cfg, ball, vrec, batch, dim) == 0);
        CHECK(all_finite(vrec, batch * dim));
        double e2 = max_abs_diff(vrec, v, batch * dim);
        CHECK(e2 < 1e-5);

        printf("[roundtrip] c=%.2f exp(log(x)) max=%.3e  log(exp(v)) max=%.3e\n",
               (double)c, e1, e2);

        free(x);
        free(tangent);
        free(recon);
        free(v);
        free(ball);
        free(vrec);
    }
}

static void test_mobius_and_distance(void)
{
    const size_t dim = 12u;
    const size_t batch = 8u;
    float c = 1.3f;
    double sc = sqrt((double)c);
    WuBuGpuBallConfig cfg;
    cfg.curvature = c;
    cfg.max_norm = (float)(1.0 / sc);
    cfg.domain_eps = 1e-6f;
    cfg.block_size = 64u;

    unsigned int state = 9876u;
    float *x = (float *)calloc(batch * dim, sizeof(float));
    float *zero = (float *)calloc(batch * dim, sizeof(float));
    float *neg = (float *)calloc(batch * dim, sizeof(float));
    float *out = (float *)calloc(batch * dim, sizeof(float));
    float *a = (float *)calloc(batch * dim, sizeof(float));
    float *b = (float *)calloc(batch * dim, sizeof(float));
    float *d = (float *)calloc(batch * dim, sizeof(float));
    float *dab = (float *)calloc(batch, sizeof(float));
    float *dbd = (float *)calloc(batch, sizeof(float));
    float *dad = (float *)calloc(batch, sizeof(float));
    CHECK(x && zero && neg && out && a && b && d && dab && dbd && dad);

    fill_ball_rows(x, batch, dim, 0.6 / sc, &state);
    for (size_t i = 0; i < batch * dim; i++) neg[i] = -x[i];

    CHECK(wubu_gpu_mobius_add_f32(&cfg, zero, x, out, batch, dim) == 0);
    double e_zero = max_abs_diff(out, x, batch * dim);
    CHECK(e_zero < 1e-6);
    CHECK(all_finite(out, batch * dim));

    CHECK(wubu_gpu_mobius_add_f32(&cfg, neg, x, out, batch, dim) == 0);
    double e_cancel = max_abs_value(out, batch * dim);
    CHECK(e_cancel < 1e-6);
    CHECK(all_finite(out, batch * dim));

    fill_ball_rows(a, batch, dim, 0.6 / sc, &state);
    fill_ball_rows(b, batch, dim, 0.6 / sc, &state);
    fill_ball_rows(d, batch, dim, 0.6 / sc, &state);
    CHECK(wubu_gpu_poincare_dist_f32(&cfg, a, b, dab, batch, dim) == 0);
    CHECK(wubu_gpu_poincare_dist_f32(&cfg, b, d, dbd, batch, dim) == 0);
    CHECK(wubu_gpu_poincare_dist_f32(&cfg, a, d, dad, batch, dim) == 0);
    CHECK(all_finite(dab, batch));
    CHECK(all_finite(dbd, batch));
    CHECK(all_finite(dad, batch));
    int triangle_ok = 1;
    for (size_t i = 0; i < batch; i++) {
        if ((double)dad[i] > (double)dab[i] + (double)dbd[i] + 1e-4) triangle_ok = 0;
    }
    CHECK(triangle_ok);

    printf("[mobius] 0(+)x=%.3e (-x)(+)x=%.3e triangle_ok=%d\n",
           e_zero, e_cancel, triangle_ok);

    free(x);
    free(zero);
    free(neg);
    free(out);
    free(a);
    free(b);
    free(d);
    free(dab);
    free(dbd);
    free(dad);
}

static double grad_check_expmap0(float c, float h)
{
    const size_t dim = 8u;
    float v[8], dy[8], dv[8];
    unsigned int state = 1357u;
    for (size_t i = 0; i < dim; i++) {
        v[i] = 0.3f * rng_signed(&state);
        dy[i] = rng_signed(&state);
    }
    WuBuGpuBallConfig cfg;
    cfg.curvature = c;
    cfg.max_norm = 0.0f;
    cfg.domain_eps = 1e-6f;
    cfg.block_size = 32u;

    CHECK(wubu_gpu_expmap0_bwd_f32(&cfg, v, dy, dv, NULL, 1u, dim) == 0);
    double max_metric = 0.0, max_abs = 0.0;
    for (size_t j = 0; j < dim; j++) {
        float vp[8], vm[8], yp[8], ym[8];
        memcpy(vp, v, sizeof(v));
        memcpy(vm, v, sizeof(v));
        vp[j] += h;
        vm[j] -= h;
        CHECK(wubu_gpu_expmap0_f32(&cfg, vp, yp, 1u, dim) == 0);
        CHECK(wubu_gpu_expmap0_f32(&cfg, vm, ym, 1u, dim) == 0);
        double lp = 0.0, lm = 0.0;
        for (size_t i = 0; i < dim; i++) {
            lp += (double)dy[i] * (double)yp[i];
            lm += (double)dy[i] * (double)ym[i];
        }
        double num = (lp - lm) / (2.0 * (double)h);
        double err = fabs(num - (double)dv[j]);
        double metric = err / fmax(1.0, fabs(num));
        if (metric > max_metric) max_metric = metric;
        if (err > max_abs) max_abs = err;
    }
    printf("[grad] expmap0 c=%.2f max_abs=%.3e max_rel=%.3e\n",
           (double)c, max_abs, max_metric);
    CHECK(max_metric < 1e-4);
    return max_metric;
}

static double grad_check_logmap0(float c, float h)
{
    const size_t dim = 8u;
    float y[8], dy[8], dv[8];
    unsigned int state = 2468u;
    for (size_t i = 0; i < dim; i++) {
        y[i] = 0.25f * rng_signed(&state);
        dy[i] = rng_signed(&state);
    }
    WuBuGpuBallConfig cfg;
    cfg.curvature = c;
    cfg.max_norm = 0.0f;
    cfg.domain_eps = 1e-6f;
    cfg.block_size = 32u;

    CHECK(wubu_gpu_logmap0_bwd_f32(&cfg, y, dy, dv, NULL, 1u, dim) == 0);
    double max_metric = 0.0, max_abs = 0.0;
    for (size_t j = 0; j < dim; j++) {
        float yp[8], ym[8], op[8], om[8];
        memcpy(yp, y, sizeof(y));
        memcpy(ym, y, sizeof(y));
        yp[j] += h;
        ym[j] -= h;
        CHECK(wubu_gpu_logmap0_f32(&cfg, yp, op, 1u, dim) == 0);
        CHECK(wubu_gpu_logmap0_f32(&cfg, ym, om, 1u, dim) == 0);
        double lp = 0.0, lm = 0.0;
        for (size_t i = 0; i < dim; i++) {
            lp += (double)dy[i] * (double)op[i];
            lm += (double)dy[i] * (double)om[i];
        }
        double num = (lp - lm) / (2.0 * (double)h);
        double err = fabs(num - (double)dv[j]);
        double metric = err / fmax(1.0, fabs(num));
        if (metric > max_metric) max_metric = metric;
        if (err > max_abs) max_abs = err;
    }
    printf("[grad] logmap0 c=%.2f max_abs=%.3e max_rel=%.3e\n",
           (double)c, max_abs, max_metric);
    CHECK(max_metric < 1e-4);
    return max_metric;
}

static double grad_check_rmsnorm(float eps, float h)
{
    const size_t dim = 8u;
    float x[8], w[8], rr[1], dy[8], dx[8], dw[8];
    unsigned int state = 3579u;
    for (size_t i = 0; i < dim; i++) {
        x[i] = rng_signed(&state);
        w[i] = 0.5f + rng_unit(&state);
        dy[i] = rng_signed(&state);
        dw[i] = 0.0f;
    }
    WuBuGpuRmsNormConfig cfg;
    cfg.eps = eps;
    cfg.block_size = 32u;

    CHECK(wubu_gpu_rmsnorm_f32(&cfg, x, w, dx, rr, 1u, dim) == 0);
    CHECK(wubu_gpu_rmsnorm_bwd_f32(&cfg, x, w, rr, dy, dx, dw, 1u, dim) == 0);

    double max_metric = 0.0, max_abs = 0.0;
    float yp[8], ym[8];
    for (size_t j = 0; j < dim; j++) {
        float xp[8], xm[8];
        memcpy(xp, x, sizeof(x));
        memcpy(xm, x, sizeof(x));
        xp[j] += h;
        xm[j] -= h;
        CHECK(wubu_gpu_rmsnorm_f32(&cfg, xp, w, yp, NULL, 1u, dim) == 0);
        CHECK(wubu_gpu_rmsnorm_f32(&cfg, xm, w, ym, NULL, 1u, dim) == 0);
        double lp = 0.0, lm = 0.0;
        for (size_t i = 0; i < dim; i++) {
            lp += (double)dy[i] * (double)yp[i];
            lm += (double)dy[i] * (double)ym[i];
        }
        double num = (lp - lm) / (2.0 * (double)h);
        double err = fabs(num - (double)dx[j]);
        double metric = err / fmax(1.0, fabs(num));
        if (metric > max_metric) max_metric = metric;
        if (err > max_abs) max_abs = err;
    }
    for (size_t j = 0; j < dim; j++) {
        float wp[8], wm[8];
        memcpy(wp, w, sizeof(w));
        memcpy(wm, w, sizeof(w));
        wp[j] += h;
        wm[j] -= h;
        CHECK(wubu_gpu_rmsnorm_f32(&cfg, x, wp, yp, NULL, 1u, dim) == 0);
        CHECK(wubu_gpu_rmsnorm_f32(&cfg, x, wm, ym, NULL, 1u, dim) == 0);
        double lp = 0.0, lm = 0.0;
        for (size_t i = 0; i < dim; i++) {
            lp += (double)dy[i] * (double)yp[i];
            lm += (double)dy[i] * (double)ym[i];
        }
        double num = (lp - lm) / (2.0 * (double)h);
        double err = fabs(num - (double)dw[j]);
        double metric = err / fmax(1.0, fabs(num));
        if (metric > max_metric) max_metric = metric;
        if (err > max_abs) max_abs = err;
    }
    printf("[grad] rmsnorm eps=%.1e max_abs=%.3e max_rel=%.3e\n",
           (double)eps, max_abs, max_metric);
    CHECK(max_metric < 1e-4);
    return max_metric;
}

static void test_gradients(void)
{
    (void)grad_check_expmap0(1.0f, 2e-3f);
    (void)grad_check_expmap0(0.1f, 2e-3f);
    (void)grad_check_expmap0(2.5f, 2e-3f);
    (void)grad_check_logmap0(1.0f, 2e-3f);
    (void)grad_check_logmap0(0.1f, 2e-3f);
    (void)grad_check_logmap0(2.5f, 2e-3f);
    (void)grad_check_rmsnorm(1e-5f, 2e-3f);
    (void)grad_check_rmsnorm(1e-3f, 2e-3f);
}

static void run_gemm_case(size_t M, size_t N, size_t K,
                          int trans_a, int trans_b)
{
    size_t lda = (trans_a ? M : K) + 1u;
    size_t ldb = (trans_b ? K : N) + 1u;
    size_t ldc = N + 1u;
    size_t a_rows = trans_a ? K : M;
    size_t b_rows = trans_b ? N : K;

    float *A = (float *)calloc(a_rows * lda, sizeof(float));
    float *B = (float *)calloc(b_rows * ldb, sizeof(float));
    float *C = (float *)calloc(M * ldc, sizeof(float));
    float *C0 = (float *)calloc(M * ldc, sizeof(float));
    CHECK(A && B && C && C0);

    unsigned int state = 5555u + (unsigned int)(M * 17u + N * 13u + K * 7u)
                       + (unsigned int)(trans_a * 2 + trans_b);
    for (size_t i = 0; i < a_rows * lda; i++) A[i] = rng_signed(&state);
    for (size_t i = 0; i < b_rows * ldb; i++) B[i] = rng_signed(&state);
    for (size_t i = 0; i < M * ldc; i++) {
        C[i] = rng_signed(&state);
        C0[i] = C[i];
    }

    WuBuGpuGemmConfig cfg;
    cfg.tile_m = 2u;
    cfg.tile_n = 4u;
    cfg.tile_k = 3u;
    float alpha = 0.75f;
    float beta = 0.5f;
    CHECK(wubu_gpu_gemm_f32(&cfg, alpha, beta, trans_a != 0, trans_b != 0,
                            A, B, C, M, N, K, lda, ldb, ldc) == 0);

    double max_err = 0.0;
    for (size_t i = 0; i < M; i++) {
        for (size_t j = 0; j < N; j++) {
            double acc = 0.0;
            for (size_t k = 0; k < K; k++) {
                double av = trans_a ? (double)A[k * lda + i] : (double)A[i * lda + k];
                double bv = trans_b ? (double)B[j * ldb + k] : (double)B[k * ldb + j];
                acc += av * bv;
            }
            double ref = (double)alpha * acc
                       + (double)beta * (double)C0[i * ldc + j];
            double err = fabs((double)C[i * ldc + j] - ref);
            if (err > max_err) max_err = err;
        }
    }
    CHECK(max_err < 1e-5);
    printf("[gemm] M=%zu N=%zu K=%zu transA=%d transB=%d max_abs=%.3e\n",
           M, N, K, trans_a, trans_b, max_err);

    free(A);
    free(B);
    free(C);
    free(C0);
}

static void test_gemm(void)
{
    run_gemm_case(5u, 7u, 3u, 0, 0);
    run_gemm_case(5u, 7u, 3u, 0, 1);
    run_gemm_case(5u, 7u, 3u, 1, 0);
    run_gemm_case(5u, 7u, 3u, 1, 1);
    run_gemm_case(13u, 9u, 11u, 0, 0);
    run_gemm_case(13u, 9u, 11u, 0, 1);
}

/* ------------------------------------------------------------------------- */
/* Independent CPU reference implementations for dispatch parity              */
/* ------------------------------------------------------------------------- */

static double ref_pos(double v)
{
    return (v > 0.0) ? v : (double)FLT_MIN;
}

static double ref_domain(double eps)
{
    double e = (eps > 0.0) ? eps : (double)FLT_EPSILON;
    double lim = 1.0 - e;
    if (!(lim < 1.0)) lim = 1.0 - (double)FLT_EPSILON;
    return lim;
}

static double ref_tanh_over_u(double u)
{
    double u2 = u * u;
    if (u2 < 1e-6) {
        return 1.0 - u2 / 3.0 + (2.0 / 15.0) * u2 * u2
                   - (17.0 / 315.0) * u2 * u2 * u2;
    }
    return tanh(u) / u;
}

static double ref_tanh_over_u_deriv(double u)
{
    double u2 = u * u;
    if (u2 < 1e-6) {
        return -2.0 * u / 3.0 + (8.0 / 15.0) * u * u2
                   - (102.0 / 315.0) * u * u2 * u2;
    }
    double th = tanh(u);
    return (u * (1.0 - th * th) - th) / u2;
}

static double ref_atanh_over_u(double u)
{
    double u2 = u * u;
    if (u2 < 1e-6) {
        return 1.0 + u2 / 3.0 + u2 * u2 / 5.0 + u2 * u2 * u2 / 7.0;
    }
    return atanh(u) / u;
}

static double ref_atanh_over_u_deriv(double u)
{
    double u2 = u * u;
    if (u2 < 1e-6) {
        return (2.0 / 3.0) * u + (4.0 / 5.0) * u * u2
                   + (6.0 / 7.0) * u * u2 * u2;
    }
    double a = atanh(u);
    return (u / (1.0 - u2) - a) / u2;
}

static void ref_clamp_row(float *row, size_t dim, double max_norm)
{
    if (!(max_norm > 0.0)) return;
    double n2 = 0.0;
    for (size_t i = 0; i < dim; i++) {
        double x = (double)row[i];
        n2 += x * x;
    }
    double lim2 = max_norm * max_norm;
    if (n2 > lim2 && n2 > 0.0) {
        double scale = max_norm / sqrt(n2);
        for (size_t i = 0; i < dim; i++) {
            row[i] = (float)((double)row[i] * scale);
        }
    }
}

static void ref_mobius_add(const WuBuGpuBallConfig *cfg,
                           const float *u, const float *v, float *out,
                           size_t batch, size_t dim)
{
    double c = (double)cfg->curvature;
    for (size_t b = 0; b < batch; b++) {
        const float *ur = u + b * dim;
        const float *vr = v + b * dim;
        float *orow = out + b * dim;
        double uu = 0.0, vv = 0.0, uv = 0.0;
        for (size_t i = 0; i < dim; i++) {
            double x = (double)ur[i];
            double y = (double)vr[i];
            uu += x * x;
            vv += y * y;
            uv += x * y;
        }
        double A = 1.0 + 2.0 * c * uv + c * vv;
        double B = 1.0 - c * uu;
        double D = ref_pos(1.0 + 2.0 * c * uv + c * c * uu * vv);
        for (size_t i = 0; i < dim; i++) {
            orow[i] = (float)((A / D) * (double)ur[i] + (B / D) * (double)vr[i]);
        }
        ref_clamp_row(orow, dim, (double)cfg->max_norm);
    }
}

static void ref_expmap0(const WuBuGpuBallConfig *cfg,
                        const float *v, float *out, size_t batch, size_t dim)
{
    double c = (double)cfg->curvature;
    double sc = sqrt(c);
    for (size_t b = 0; b < batch; b++) {
        const float *vr = v + b * dim;
        float *orow = out + b * dim;
        double n2 = 0.0;
        for (size_t i = 0; i < dim; i++) {
            double x = (double)vr[i];
            n2 += x * x;
        }
        double factor = ref_tanh_over_u(sc * sqrt(n2));
        for (size_t i = 0; i < dim; i++) {
            orow[i] = (float)(factor * (double)vr[i]);
        }
        ref_clamp_row(orow, dim, (double)cfg->max_norm);
    }
}

static void ref_logmap0(const WuBuGpuBallConfig *cfg,
                        const float *y, float *out, size_t batch, size_t dim)
{
    double c = (double)cfg->curvature;
    double sc = sqrt(c);
    double lim = ref_domain((double)cfg->domain_eps);
    for (size_t b = 0; b < batch; b++) {
        const float *yr = y + b * dim;
        float *orow = out + b * dim;
        double n2 = 0.0;
        for (size_t i = 0; i < dim; i++) {
            double x = (double)yr[i];
            n2 += x * x;
        }
        double u = sc * sqrt(n2);
        if (u > lim) u = lim;
        double factor = ref_atanh_over_u(u);
        for (size_t i = 0; i < dim; i++) {
            orow[i] = (float)(factor * (double)yr[i]);
        }
    }
}

static void ref_expmap0_bwd(const WuBuGpuBallConfig *cfg,
                            const float *v, const float *dy, float *dv,
                            size_t batch, size_t dim)
{
    double c = (double)cfg->curvature;
    double sc = sqrt(c);
    for (size_t b = 0; b < batch; b++) {
        const float *vr = v + b * dim;
        const float *dyr = dy + b * dim;
        float *dvr = dv + b * dim;
        double n2 = 0.0, dot = 0.0;
        for (size_t i = 0; i < dim; i++) {
            double x = (double)vr[i];
            double g = (double)dyr[i];
            n2 += x * x;
            dot += g * x;
        }
        double r = sqrt(n2);
        if (r <= 0.0) {
            for (size_t i = 0; i < dim; i++) dvr[i] = (float)((double)dyr[i]);
            continue;
        }
        double u = sc * r;
        double gv = ref_tanh_over_u(u);
        double gp = ref_tanh_over_u_deriv(u);
        double coef = gp * (sc / r) * dot;
        for (size_t i = 0; i < dim; i++) {
            dvr[i] = (float)(gv * (double)dyr[i] + coef * (double)vr[i]);
        }
    }
}

static void ref_logmap0_bwd(const WuBuGpuBallConfig *cfg,
                            const float *y, const float *dy, float *dy_out,
                            size_t batch, size_t dim)
{
    double c = (double)cfg->curvature;
    double sc = sqrt(c);
    double lim = ref_domain((double)cfg->domain_eps);
    for (size_t b = 0; b < batch; b++) {
        const float *yr = y + b * dim;
        const float *dyr = dy + b * dim;
        float *outr = dy_out + b * dim;
        double n2 = 0.0, dot = 0.0;
        for (size_t i = 0; i < dim; i++) {
            double x = (double)yr[i];
            double g = (double)dyr[i];
            n2 += x * x;
            dot += g * x;
        }
        double r = sqrt(n2);
        if (r <= 0.0) {
            for (size_t i = 0; i < dim; i++) outr[i] = (float)((double)dyr[i]);
            continue;
        }
        double u = sc * r;
        if (u > lim) u = lim;
        double h = ref_atanh_over_u(u);
        double hp = ref_atanh_over_u_deriv(u);
        double coef = hp * (sc / r) * dot;
        for (size_t i = 0; i < dim; i++) {
            outr[i] = (float)(h * (double)dyr[i] + coef * (double)yr[i]);
        }
    }
}

static void ref_poincare_dist(const WuBuGpuBallConfig *cfg,
                              const float *x, const float *y, float *out,
                              size_t batch, size_t dim)
{
    double c = (double)cfg->curvature;
    double sc = sqrt(c);
    for (size_t b = 0; b < batch; b++) {
        const float *xr = x + b * dim;
        const float *yr = y + b * dim;
        double xx = 0.0, yy = 0.0, diff2 = 0.0;
        for (size_t i = 0; i < dim; i++) {
            double a = (double)xr[i];
            double bb = (double)yr[i];
            double d = a - bb;
            xx += a * a;
            yy += bb * bb;
            diff2 += d * d;
        }
        double A = ref_pos(1.0 - c * xx);
        double B = ref_pos(1.0 - c * yy);
        double delta = 2.0 * c * diff2 / (A * B);
        double val = (delta > 0.0) ? 2.0 * asinh(sqrt(0.5 * delta)) : 0.0;
        out[b] = (float)(val / sc);
    }
}

static void ref_rmsnorm(const WuBuGpuRmsNormConfig *cfg,
                        const float *x, const float *weight, float *out,
                        size_t batch, size_t dim)
{
    double eps = (cfg->eps > 0.0f) ? (double)cfg->eps : (double)FLT_MIN;
    for (size_t b = 0; b < batch; b++) {
        const float *xr = x + b * dim;
        float *orow = out + b * dim;
        double ss = 0.0;
        for (size_t i = 0; i < dim; i++) {
            double v = (double)xr[i];
            ss += v * v;
        }
        double rr = 1.0 / sqrt(ref_pos(ss / (double)dim + eps));
        for (size_t i = 0; i < dim; i++) {
            orow[i] = (float)((double)xr[i] * rr * (double)weight[i]);
        }
    }
}

static void ref_rmsnorm_bwd(const WuBuGpuRmsNormConfig *cfg,
                            const float *x, const float *weight,
                            const float *dy, float *dx, float *dw,
                            size_t batch, size_t dim)
{
    double eps = (cfg->eps > 0.0f) ? (double)cfg->eps : (double)FLT_MIN;
    for (size_t b = 0; b < batch; b++) {
        const float *xr = x + b * dim;
        const float *dyr = dy + b * dim;
        float *dxr = dx + b * dim;
        double ss = 0.0;
        for (size_t i = 0; i < dim; i++) {
            double v = (double)xr[i];
            ss += v * v;
        }
        double r = 1.0 / sqrt(ref_pos(ss / (double)dim + eps));
        double dot = 0.0;
        for (size_t i = 0; i < dim; i++) {
            dot += (double)dyr[i] * (double)weight[i] * (double)xr[i];
        }
        double scf = r * r * dot / (double)dim;
        for (size_t i = 0; i < dim; i++) {
            double xv = (double)xr[i];
            double g = (double)dyr[i];
            dxr[i] = (float)(r * (g * (double)weight[i] - xv * scf));
            dw[i] = (float)((double)dw[i] + g * xv * r);
        }
    }
}

static double parity_snr_db(const float *ref, const float *got, size_t n)
{
    double sig = 0.0, noise = 0.0;
    for (size_t i = 0; i < n; i++) {
        sig += (double)ref[i] * (double)ref[i];
        double d = (double)got[i] - (double)ref[i];
        noise += d * d;
    }
    if (noise <= 0.0) return INFINITY;
    if (!(sig > 0.0)) return 0.0;
    return 10.0 * log10(sig / noise);
}

static void check_parity(const char *name, const float *ref, const float *got,
                         size_t n, double *worst_err, double *worst_snr)
{
    double err = max_abs_diff(got, ref, n);
    double snr = parity_snr_db(ref, got, n);
    /* The host reference accumulates in f64 then rounds to f32; the device
     * kernels operate in f32 (with f64 coefficients). Allow the device a
     * float32-sized tolerance while keeping the strict f64 gate on CPU. */
    const double err_gate = (wubu_gpu_active_kind() == WUBU_GPU_CUDA) ? 1e-5 : 1e-6;
    CHECK(err < err_gate);
    CHECK(snr >= 60.0);
    if (err > *worst_err) *worst_err = err;
    if (snr < *worst_snr) *worst_snr = snr;
    printf("[parity] %-14s max_abs=%.3e snr=%.2f dB\n", name, err, snr);
}

static void test_numerical_parity(void)
{
    const size_t batch = 4u;
    const size_t dim = 8u;
    const float c = 1.25f;
    const double sc = sqrt((double)c);
    WuBuGpuBallConfig bcfg;
    bcfg.curvature = c;
    bcfg.max_norm = (float)(0.80 / sc);
    bcfg.domain_eps = 1e-6f;
    bcfg.block_size = 32u;
    WuBuGpuRmsNormConfig rcfg;
    rcfg.eps = 1e-5f;
    rcfg.block_size = 32u;
    WuBuGpuGemmConfig gcfg;
    gcfg.tile_m = 2u;
    gcfg.tile_n = 3u;
    gcfg.tile_k = 2u;

    const size_t n = batch * dim;
    unsigned int state = 20261226u;
    float *u = (float *)calloc(n, sizeof(float));
    float *v = (float *)calloc(n, sizeof(float));
    float *out = (float *)calloc(n, sizeof(float));
    float *ref = (float *)calloc(n, sizeof(float));
    float *x = (float *)calloc(n, sizeof(float));
    float *y = (float *)calloc(n, sizeof(float));
    float *dy = (float *)calloc(n, sizeof(float));
    float *dx = (float *)calloc(n, sizeof(float));
    float *dx_ref = (float *)calloc(n, sizeof(float));
    float *w = (float *)calloc(dim, sizeof(float));
    float *dw = (float *)calloc(dim, sizeof(float));
    float *dw_ref = (float *)calloc(dim, sizeof(float));
    float *dist = (float *)calloc(batch, sizeof(float));
    float *dist_ref = (float *)calloc(batch, sizeof(float));
    CHECK(u && v && out && ref && x && y && dy && dx && dx_ref &&
          w && dw && dw_ref && dist && dist_ref);

    fill_ball_rows(u, batch, dim, 0.30 / sc, &state);
    fill_ball_rows(v, batch, dim, 0.30 / sc, &state);
    fill_ball_rows(x, batch, dim, 0.40 / sc, &state);
    fill_ball_rows(y, batch, dim, 0.40 / sc, &state);
    for (size_t i = 0; i < n; i++) dy[i] = rng_signed(&state);
    for (size_t i = 0; i < dim; i++) w[i] = 0.75f + 0.5f * rng_unit(&state);
    memset(dw, 0, dim * sizeof(float));
    memset(dw_ref, 0, dim * sizeof(float));

    double worst_err = 0.0;
    double worst_snr = INFINITY;

    CHECK(wubu_gpu_mobius_add_f32(&bcfg, u, v, out, batch, dim) == 0);
    ref_mobius_add(&bcfg, u, v, ref, batch, dim);
    check_parity("mobius_add", ref, out, n, &worst_err, &worst_snr);

    CHECK(wubu_gpu_expmap0_f32(&bcfg, v, out, batch, dim) == 0);
    ref_expmap0(&bcfg, v, ref, batch, dim);
    check_parity("expmap0", ref, out, n, &worst_err, &worst_snr);

    CHECK(wubu_gpu_logmap0_f32(&bcfg, y, out, batch, dim) == 0);
    ref_logmap0(&bcfg, y, ref, batch, dim);
    check_parity("logmap0", ref, out, n, &worst_err, &worst_snr);

    CHECK(wubu_gpu_expmap0_bwd_f32(&bcfg, v, dy, out, NULL, batch, dim) == 0);
    ref_expmap0_bwd(&bcfg, v, dy, ref, batch, dim);
    check_parity("expmap0_bwd", ref, out, n, &worst_err, &worst_snr);

    CHECK(wubu_gpu_logmap0_bwd_f32(&bcfg, y, dy, out, NULL, batch, dim) == 0);
    ref_logmap0_bwd(&bcfg, y, dy, ref, batch, dim);
    check_parity("logmap0_bwd", ref, out, n, &worst_err, &worst_snr);

    CHECK(wubu_gpu_poincare_dist_f32(&bcfg, x, y, dist, batch, dim) == 0);
    ref_poincare_dist(&bcfg, x, y, dist_ref, batch, dim);
    check_parity("poincare_dist", dist_ref, dist, batch, &worst_err, &worst_snr);

    CHECK(wubu_gpu_rmsnorm_f32(&rcfg, x, w, out, NULL, batch, dim) == 0);
    ref_rmsnorm(&rcfg, x, w, ref, batch, dim);
    check_parity("rmsnorm", ref, out, n, &worst_err, &worst_snr);

    CHECK(wubu_gpu_rmsnorm_bwd_f32(&rcfg, x, w, NULL, dy, dx, dw, batch, dim) == 0);
    ref_rmsnorm_bwd(&rcfg, x, w, dy, dx_ref, dw_ref, batch, dim);
    check_parity("rmsnorm_bwd_x", dx_ref, dx, n, &worst_err, &worst_snr);
    check_parity("rmsnorm_bwd_w", dw_ref, dw, dim, &worst_err, &worst_snr);

    {
        const size_t M = 5u, N = 6u, K = 4u;
        float A[5u * 4u], B[4u * 6u], C[5u * 6u], Cref[5u * 6u];
        for (size_t i = 0; i < M * K; i++) A[i] = rng_signed(&state);
        for (size_t i = 0; i < K * N; i++) B[i] = rng_signed(&state);
        for (size_t i = 0; i < M * N; i++) C[i] = Cref[i] = 0.25f * rng_signed(&state);
        CHECK(wubu_gpu_gemm_f32(&gcfg, 0.75f, 0.5f, false, false,
                                A, B, C, M, N, K, K, N, N) == 0);
        for (size_t i = 0; i < M; i++) {
            for (size_t j = 0; j < N; j++) {
                double acc = 0.0;
                for (size_t k = 0; k < K; k++) {
                    acc += (double)A[i * K + k] * (double)B[k * N + j];
                }
                Cref[i * N + j] = (float)(0.75 * acc + 0.5 * (double)Cref[i * N + j]);
            }
        }
        check_parity("gemm", Cref, C, M * N, &worst_err, &worst_snr);
    }

    const char *gate_text =
        (wubu_gpu_active_kind() == WUBU_GPU_CUDA) ? "1e-5" : "1e-6";
    printf("[parity] backend=%s summary worst_max_abs=%.3e worst_snr=%.2f dB "
           "(gates: <%s, >=60 dB)\n",
           wubu_gpu_backend_name(wubu_gpu_active_kind()), worst_err, worst_snr,
           gate_text);

    free(u);
    free(v);
    free(out);
    free(ref);
    free(x);
    free(y);
    free(dy);
    free(dx);
    free(dx_ref);
    free(w);
    free(dw);
    free(dw_ref);
    free(dist);
    free(dist_ref);
}

static void test_backend_selection_and_step(void)
{
    WuBuGpuDeviceInfo info;
    memset(&info, 0, sizeof(info));
    CHECK(wubu_gpu_select_backend("cpu", 0, &info) == 0);
    CHECK(info.kind == WUBU_GPU_NONE_CPU);
    CHECK(info.available);
    CHECK(wubu_gpu_active_kind() == WUBU_GPU_NONE_CPU);
    CHECK(wubu_gpu_select_backend("bogus", -1, &info) == -1);
    CHECK(wubu_gpu_select_backend("cpu", 1, &info) == -3);
    WuBuGpuDeviceInfo cuda_probe;
    memset(&cuda_probe, 0, sizeof(cuda_probe));
    WuBuGpuBackendKind det_kind = wubu_gpu_detect_device(&cuda_probe);
    bool cuda_rt = (det_kind == WUBU_GPU_CUDA) && cuda_probe.available;
    int cuda_rc = wubu_gpu_select_backend("cuda", 0, &cuda_probe);
    CHECK(cuda_rc == (cuda_rt ? 0 : -2));
#if !defined(WUBU_USE_HIP)
    CHECK(wubu_gpu_select_backend("rocm", 0, &info) == -2);
#endif
    CHECK(wubu_gpu_select_backend("auto", -1, &info) == 0);

    WuBuGpuStepConfig scfg;
    memset(&scfg, 0, sizeof(scfg));
    scfg.batch = 4u;
    scfg.dim = 32u;
    scfg.steps = 4u;
    scfg.curvature = 0.05f;
    scfg.max_norm = 0.5f / sqrtf(scfg.curvature);
    scfg.domain_eps = 1e-6f;
    scfg.rmsnorm_eps = 1e-5f;
    scfg.lr = 3e-3f;
    scfg.input_scale = 0.25f;
    scfg.block_size = 64u;
    scfg.seed = 42ULL;

    WuBuGpuStepResult sres;
    CHECK(wubu_gpu_run_step(&scfg, &sres) == 0);
    CHECK(sres.steps == scfg.steps);
    CHECK(sres.finite);
    CHECK(sres.decreased);
    CHECK(isfinite(sres.initial_loss) && isfinite(sres.final_loss));
    CHECK(sres.initial_loss > 0.0);
    CHECK(sres.final_loss > 0.0);
    CHECK(sres.final_loss < sres.initial_loss);
    CHECK(sres.max_bn2 < 0.8);
    printf("[dispatch-step] backend=%s steps=%zu loss=%.6f->%.6f grad_norm=%.3e max_bn2=%.5f\n",
           wubu_gpu_backend_name(wubu_gpu_active_kind()),
           sres.steps, sres.initial_loss, sres.final_loss, sres.grad_norm, sres.max_bn2);

    CHECK(wubu_gpu_run_step(NULL, &sres) == -1);
    WuBuGpuStepConfig bad = scfg;
    bad.steps = 0u;
    CHECK(wubu_gpu_run_step(&bad, &sres) == -1);
}

int main(void)
{
    CHECK(wubu_gpu_global_init() == 0);
    test_detect_buffer_bench();
    test_ball_roundtrip();
    test_mobius_and_distance();
    test_gradients();
    test_gemm();
    test_numerical_parity();
    test_backend_selection_and_step();
    wubu_gpu_global_shutdown();

    if (g_failures != 0) {
        fprintf(stderr, "test_wubu_gpu_backend: %d failure(s)\n", g_failures);
        return 1;
    }
    printf("test_wubu_gpu_backend: ALL PASS\n");
    return 0;
}
