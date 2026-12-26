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
    CHECK(kind == WUBU_GPU_NONE_CPU);
    CHECK(info.kind == kind);
    CHECK(info.available == false);
    CHECK(info.name[0] != '\0');
    CHECK(strcmp(wubu_gpu_backend_name(kind), "cpu") == 0);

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

int main(void)
{
    CHECK(wubu_gpu_global_init() == 0);
    test_detect_buffer_bench();
    test_ball_roundtrip();
    test_mobius_and_distance();
    test_gradients();
    test_gemm();
    wubu_gpu_global_shutdown();

    if (g_failures != 0) {
        fprintf(stderr, "test_wubu_gpu_backend: %d failure(s)\n", g_failures);
        return 1;
    }
    printf("test_wubu_gpu_backend: ALL PASS\n");
    return 0;
}
