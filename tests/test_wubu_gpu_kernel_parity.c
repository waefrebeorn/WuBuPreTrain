/*
 * test_wubu_gpu_kernel_parity.c -- host parity gate for the device kernel math.
 *
 * The CUDA/HIP launchers cannot be compiled on a host without nvcc/hipcc, so
 * this test exercises the pure math extracted into src/wubu_gpu_kernel_math.h
 * (the exact helpers the .cu/.hip kernels call) and compares it against the
 * CPU reference kernels reached through the public wubu_gpu_*_f32 API.
 *
 * This is NOT a device execution: no CUDA/HIP kernel is launched here.
 * Gates match tests/test_wubu_gpu_backend.c: max_abs < 1e-6, SNR >= 60 dB.
 */
#include "../src/wubu_gpu_backend.h"
#include "../src/wubu_gpu_kernel_math.h"
#include "../include/wubu_model.h"
#include "../include/wubu_hpq.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_failures = 0;
static int g_cases = 0;
static double g_worst_err = 0.0;
static double g_worst_snr = INFINITY;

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
                         size_t n)
{
    double err = max_abs_diff(got, ref, n);
    double snr = parity_snr_db(ref, got, n);
    g_cases++;
    CHECK(all_finite(got, n));
    CHECK(err < 1e-6);
    CHECK(snr >= 60.0);
    if (err > g_worst_err) g_worst_err = err;
    if (snr < g_worst_snr) g_worst_snr = snr;
    printf("[parity] %-18s max_abs=%.3e snr=%.2f dB\n", name, err, snr);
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

static void run_ball_case(float c, size_t batch, size_t dim, double radius_frac,
                          double max_norm_frac, unsigned int seed)
{
    const double sc = sqrt((double)c);
    WuBuGpuBallConfig cfg;
    cfg.curvature = c;
    cfg.max_norm = (float)(max_norm_frac / sc);
    cfg.domain_eps = 1e-6f;
    cfg.block_size = 32u;

    size_t n = batch * dim;
    float *u = (float *)calloc(n, sizeof(float));
    float *v = (float *)calloc(n, sizeof(float));
    float *y = (float *)calloc(n, sizeof(float));
    float *dy = (float *)calloc(n, sizeof(float));
    float *ref = (float *)calloc(n, sizeof(float));
    float *got = (float *)calloc(n, sizeof(float));
    float *dcref = (float *)calloc(batch, sizeof(float));
    float *dcgot = (float *)calloc(batch, sizeof(float));
    float *dref = (float *)calloc(batch, sizeof(float));
    float *dgot = (float *)calloc(batch, sizeof(float));
    CHECK(u && v && y && dy && ref && got && dcref && dcgot && dref && dgot);

    unsigned int state = seed;
    fill_ball_rows(u, batch, dim, radius_frac / sc, &state);
    fill_ball_rows(v, batch, dim, radius_frac / sc, &state);
    fill_ball_rows(y, batch, dim, radius_frac / sc, &state);
    for (size_t i = 0; i < n; i++) dy[i] = rng_signed(&state);

    char label[64];

    CHECK(wubu_gpu_mobius_add_f32(&cfg, u, v, ref, batch, dim) == 0);
    wubu_kmath_host_mobius_add(c, cfg.max_norm, u, v, got, batch, dim);
    snprintf(label, sizeof(label), "mobius_add c=%.2f", (double)c);
    check_parity(label, ref, got, n);

    CHECK(wubu_gpu_expmap0_f32(&cfg, v, ref, batch, dim) == 0);
    wubu_kmath_host_expmap0(c, cfg.max_norm, v, got, batch, dim);
    snprintf(label, sizeof(label), "expmap0 c=%.2f", (double)c);
    check_parity(label, ref, got, n);

    CHECK(wubu_gpu_logmap0_f32(&cfg, y, ref, batch, dim) == 0);
    wubu_kmath_host_logmap0(c, cfg.domain_eps, y, got, batch, dim);
    snprintf(label, sizeof(label), "logmap0 c=%.2f", (double)c);
    check_parity(label, ref, got, n);

    CHECK(wubu_gpu_expmap0_bwd_f32(&cfg, v, dy, ref, dcref, batch, dim) == 0);
    wubu_kmath_host_expmap0_bwd(c, v, dy, got, dcgot, batch, dim);
    snprintf(label, sizeof(label), "expmap0_bwd c=%.2f", (double)c);
    check_parity(label, ref, got, n);
    snprintf(label, sizeof(label), "expmap0_bwd_dc c=%.2f", (double)c);
    check_parity(label, dcref, dcgot, batch);

    CHECK(wubu_gpu_logmap0_bwd_f32(&cfg, y, dy, ref, dcref, batch, dim) == 0);
    wubu_kmath_host_logmap0_bwd(c, cfg.domain_eps, y, dy, got, dcgot, batch, dim);
    snprintf(label, sizeof(label), "logmap0_bwd c=%.2f", (double)c);
    check_parity(label, ref, got, n);
    snprintf(label, sizeof(label), "logmap0_bwd_dc c=%.2f", (double)c);
    check_parity(label, dcref, dcgot, batch);

    CHECK(wubu_gpu_poincare_dist_f32(&cfg, u, v, dref, batch, dim) == 0);
    wubu_kmath_host_poincare_dist(c, u, v, dgot, batch, dim);
    snprintf(label, sizeof(label), "poincare_dist c=%.2f", (double)c);
    check_parity(label, dref, dgot, batch);

    free(u);
    free(v);
    free(y);
    free(dy);
    free(ref);
    free(got);
    free(dcref);
    free(dcgot);
    free(dref);
    free(dgot);
}

static void test_zero_vector_backward(void)
{
    const float c = 1.25f;
    const size_t batch = 2u, dim = 16u;
    WuBuGpuBallConfig cfg;
    cfg.curvature = c;
    cfg.max_norm = 0.0f;
    cfg.domain_eps = 1e-6f;
    cfg.block_size = 32u;

    size_t n = batch * dim;
    float *zero = (float *)calloc(n, sizeof(float));
    float *dy = (float *)calloc(n, sizeof(float));
    float *ref = (float *)calloc(n, sizeof(float));
    float *got = (float *)calloc(n, sizeof(float));
    float *dcref = (float *)calloc(batch, sizeof(float));
    float *dcgot = (float *)calloc(batch, sizeof(float));
    CHECK(zero && dy && ref && got && dcref && dcgot);

    unsigned int state = 77u;
    for (size_t i = 0; i < n; i++) dy[i] = rng_signed(&state);

    CHECK(wubu_gpu_expmap0_bwd_f32(&cfg, zero, dy, ref, dcref, batch, dim) == 0);
    wubu_kmath_host_expmap0_bwd(c, zero, dy, got, dcgot, batch, dim);
    check_parity("expmap0_bwd_zero", ref, got, n);
    check_parity("expmap0_bwd_zero_dc", dcref, dcgot, batch);

    CHECK(wubu_gpu_logmap0_bwd_f32(&cfg, zero, dy, ref, dcref, batch, dim) == 0);
    wubu_kmath_host_logmap0_bwd(c, cfg.domain_eps, zero, dy, got, dcgot, batch, dim);
    check_parity("logmap0_bwd_zero", ref, got, n);
    check_parity("logmap0_bwd_zero_dc", dcref, dcgot, batch);

    free(zero);
    free(dy);
    free(ref);
    free(got);
    free(dcref);
    free(dcgot);
}

static void run_rmsnorm_case(float eps, size_t batch, size_t dim, int use_rrms,
                             unsigned int seed)
{
    WuBuGpuRmsNormConfig cfg;
    cfg.eps = eps;
    cfg.block_size = 32u;

    size_t n = batch * dim;
    float *x = (float *)calloc(n, sizeof(float));
    float *w = (float *)calloc(dim, sizeof(float));
    float *dy = (float *)calloc(n, sizeof(float));
    float *ref = (float *)calloc(n, sizeof(float));
    float *got = (float *)calloc(n, sizeof(float));
    float *ref_dx = (float *)calloc(n, sizeof(float));
    float *got_dx = (float *)calloc(n, sizeof(float));
    float *ref_dw = (float *)calloc(dim, sizeof(float));
    float *got_dw = (float *)calloc(dim, sizeof(float));
    float *rrms = (float *)calloc(batch, sizeof(float));
    float *rrms_got = (float *)calloc(batch, sizeof(float));
    CHECK(x && w && dy && ref && got && ref_dx && got_dx &&
          ref_dw && got_dw && rrms && rrms_got);

    unsigned int state = seed;
    for (size_t i = 0; i < n; i++) x[i] = rng_signed(&state);
    for (size_t i = 0; i < n; i++) dy[i] = rng_signed(&state);
    for (size_t i = 0; i < dim; i++) w[i] = 0.75f + 0.5f * rng_unit(&state);

    char label[64];

    CHECK(wubu_gpu_rmsnorm_f32(&cfg, x, w, ref, rrms, batch, dim) == 0);
    wubu_kmath_host_rmsnorm(eps, x, w, got, rrms_got, batch, dim);
    snprintf(label, sizeof(label), "rmsnorm eps=%.0e", (double)eps);
    check_parity(label, ref, got, n);
    check_parity("rmsnorm_rrms", rrms, rrms_got, batch);

    if (use_rrms) {
        CHECK(wubu_gpu_rmsnorm_bwd_f32(&cfg, x, w, rrms, dy,
                                       ref_dx, ref_dw, batch, dim) == 0);
        wubu_kmath_host_rmsnorm_bwd(eps, x, w, rrms, dy,
                                    got_dx, got_dw, batch, dim);
    } else {
        CHECK(wubu_gpu_rmsnorm_bwd_f32(&cfg, x, w, NULL, dy,
                                       ref_dx, ref_dw, batch, dim) == 0);
        wubu_kmath_host_rmsnorm_bwd(eps, x, w, NULL, dy,
                                    got_dx, got_dw, batch, dim);
    }
    snprintf(label, sizeof(label), "rmsnorm_bwd_x %.0e", (double)eps);
    check_parity(label, ref_dx, got_dx, n);
    snprintf(label, sizeof(label), "rmsnorm_bwd_w %.0e", (double)eps);
    check_parity(label, ref_dw, got_dw, dim);

    free(x);
    free(w);
    free(dy);
    free(ref);
    free(got);
    free(ref_dx);
    free(got_dx);
    free(ref_dw);
    free(got_dw);
    free(rrms);
    free(rrms_got);
}

static void run_gemm_case(size_t M, size_t N, size_t K,
                          int trans_a, int trans_b, float alpha, float beta)
{
    size_t lda = (trans_a ? M : K) + 1u;
    size_t ldb = (trans_b ? K : N) + 1u;
    size_t ldc = N + 1u;
    size_t a_rows = trans_a ? K : M;
    size_t b_rows = trans_b ? N : K;

    float *A = (float *)calloc(a_rows * lda, sizeof(float));
    float *B = (float *)calloc(b_rows * ldb, sizeof(float));
    float *Ccpu = (float *)calloc(M * ldc, sizeof(float));
    float *Cdev = (float *)calloc(M * ldc, sizeof(float));
    CHECK(A && B && Ccpu && Cdev);

    unsigned int state = 9001u + (unsigned int)(M * 17u + N * 13u + K * 7u)
                       + (unsigned int)(trans_a * 2 + trans_b);
    for (size_t i = 0; i < a_rows * lda; i++) A[i] = rng_signed(&state);
    for (size_t i = 0; i < b_rows * ldb; i++) B[i] = rng_signed(&state);
    for (size_t i = 0; i < M * ldc; i++) {
        float cv = 0.25f * rng_signed(&state);
        Ccpu[i] = cv;
        Cdev[i] = cv;
    }

    WuBuGpuGemmConfig cfg;
    cfg.tile_m = 2u;
    cfg.tile_n = 3u;
    cfg.tile_k = 2u;
    CHECK(wubu_gpu_gemm_f32(&cfg, alpha, beta, trans_a != 0, trans_b != 0,
                            A, B, Ccpu, M, N, K, lda, ldb, ldc) == 0);
    wubu_kmath_host_gemm(alpha, beta, trans_a, trans_b,
                         A, B, Cdev, M, N, K, lda, ldb, ldc);

    char label[80];
    snprintf(label, sizeof(label), "gemm %zux%zux%zu t%d%d",
             M, N, K, trans_a, trans_b);
    check_parity(label, Ccpu, Cdev, M * ldc);

    free(A);
    free(B);
    free(Ccpu);
    free(Cdev);
}

static void test_gemm(void)
{
    run_gemm_case(5u, 7u, 4u, 0, 0, 0.75f, 0.5f);
    run_gemm_case(5u, 7u, 4u, 0, 1, 0.75f, 0.5f);
    run_gemm_case(5u, 7u, 4u, 1, 0, 0.75f, 0.5f);
    run_gemm_case(5u, 7u, 4u, 1, 1, 0.75f, 0.5f);
    run_gemm_case(13u, 9u, 11u, 0, 0, 1.0f, 0.0f);
    run_gemm_case(13u, 9u, 11u, 0, 1, -0.5f, 0.25f);
    run_gemm_case(13u, 9u, 11u, 1, 1, 0.5f, -0.25f);
}

static void test_curvature_sweep(void)
{
    const float curvatures[3] = {0.1f, 1.25f, 2.5f};
    for (size_t i = 0; i < 3u; i++) {
        run_ball_case(curvatures[i], 4u, 8u, 0.80, 0.90,
                      20261227u + (unsigned int)i);
    }
    /* Larger rows at moderate curvature: float partial-sum reduction stays
     * inside the 1e-6 contract (at c=0.10 the 1/sqrt(c) scaling of the
     * curvature gradient amplifies float accumulation past 1e-6 by dim=16). */
    run_ball_case(1.25f, 3u, 16u, 0.85, 0.90, 20261300u);
    run_ball_case(2.5f, 3u, 16u, 0.85, 0.90, 20261301u);
}

static void test_clamp_path(void)
{
    run_ball_case(1.25f, 4u, 8u, 0.90, 0.35, 424242u);
}

/* ------------------------------------------------------------------------- */
/* FFN / top-k / attention / delta math parity with the CPU trainer           */
/* ------------------------------------------------------------------------- */

static void test_ffn_act(void)
{
    enum { N = 192 };
    static float g[N], up[N], dm[N], ref[N], got[N];
    static float rg[N], ru[N], gg[N], gu[N];
    unsigned int st = 20261230u;
    for (int i = 0; i < N; i++) {
        g[i] = rng_signed(&st) * 3.0f;
        up[i] = rng_signed(&st) * 2.0f;
        dm[i] = rng_signed(&st);
    }
    for (uint32_t act = 0; act <= 4; act++) {
        int kind = (int)act;
        wubu_ffn_act_fwd(act, g, up, ref, N);
        for (int i = 0; i < N; i++)
            got[i] = (float)wubu_kmath_ffn_act_fwd(kind, (double)g[i],
                                                   (double)up[i]);
        check_parity("ffn-fwd", ref, got, N);
        for (int i = 0; i < N; i++) { rg[i] = dm[i]; ru[i] = 0.0f; }
        wubu_ffn_act_bwd(act, g, up, rg, ru, N);
        for (int i = 0; i < N; i++) {
            double dg = 0.0, du = 0.0;
            wubu_kmath_ffn_act_bwd(kind, (double)g[i], (double)up[i],
                                   (double)dm[i], &dg, &du);
            gg[i] = (float)dg;
            gu[i] = (float)du;
        }
        check_parity("ffn-bwd-gate", rg, gg, N);
        check_parity("ffn-bwd-up", ru, gu, N);
    }
}

static void test_topk_mask(void)
{
    enum { ROWS = 8, COLS = 33 };
    static float m[ROWS * COLS];
    static unsigned char ref[ROWS * COLS], got[ROWS * COLS];
    unsigned int st = 424242u;
    for (size_t i = 0; i < ROWS * COLS; i++) m[i] = rng_signed(&st) * 5.0f;
    m[1 * COLS + 4] = 3.0f;
    m[1 * COLS + 7] = 3.0f;
    for (uint32_t k = 1; k <= 5; k++) {
        size_t ref_kept = wubu_ffn_topk_mask(m, ROWS, COLS, k, ref);
        size_t got_kept = 0;
        for (size_t r = 0; r < ROWS; r++) {
            wubu_kmath_topk_mask_row(m + r * COLS, COLS, k, got + r * COLS);
            for (size_t c = 0; c < COLS; c++)
                got_kept += got[r * COLS + c] ? 1u : 0u;
        }
        CHECK(ref_kept == got_kept);
        static float ref_f[ROWS * COLS], got_f[ROWS * COLS];
        for (size_t i = 0; i < ROWS * COLS; i++) {
            ref_f[i] = ref[i] ? 1.0f : 0.0f;
            got_f[i] = got[i] ? 1.0f : 0.0f;
        }
        check_parity("topk-mask", ref_f, got_f, ROWS * COLS);
    }
}

static void test_attention_math(void)
{
    enum { T = 12, D = 16, H = 2, DH = 8, W = 4 };
    const double c_min = 0.001, c_max = 4.0;
    const double tau = 0.25, rho = 0.5;
    const double meps = 1e-12, deps = 1e-9, bound = 0.998;
    const double log_beta_limit = 20.0;
    unsigned int st = 9911u;
    static float x[T * D], ln[D], wq[D * D], wk[D * D], wv[D * D], wo[D * D];
    static float log_beta[H], out_ref[T * D], out_got[T * D];
    static float xn[T * D], Uq[T * D], Uk[T * D], Uv[T * D], yg[T * D];
    static double q[T * D], k[T * D], v[T * D];
    static double knest[(T - W) * D], vnest[(T - W) * D];
    for (size_t i = 0; i < T * D; i++) x[i] = rng_signed(&st) * 0.5f;
    for (size_t i = 0; i < D; i++) ln[i] = 0.7f + 0.3f * rng_unit(&st);
    for (size_t i = 0; i < D * D; i++) {
        wq[i] = rng_signed(&st) * 0.2f;
        wk[i] = rng_signed(&st) * 0.2f;
        wv[i] = rng_signed(&st) * 0.2f;
        wo[i] = rng_signed(&st) * 0.2f;
    }
    for (size_t h = 0; h < H; h++) log_beta[h] = 0.1f * (float)h - 0.2f;

    WuBuBallAttnCfg cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.attn_window = (uint32_t)W;
    cfg.n_heads = (uint32_t)H;
    cfg.d_head = (uint32_t)DH;
    cfg.d_model = (uint32_t)D;
    cfg.c_min = c_min;
    cfg.c_max = c_max;
    cfg.tangent_beta = tau;
    cfg.nest_decay = rho;
    cfg.euclidean_mode = 0;

    double alpha_c = 0.35;
    float alpha_f = (float)alpha_c;
    double bn2 = 0.0;
    int rc = wubu_ball_attn_forward(&cfg, x, ln, wq, wk, wv, wo, &alpha_f,
                                    log_beta, T, out_ref, &bn2, NULL);
    CHECK(rc == 0);

    double ac = wubu_ball_attn_curvature(c_min, c_max, alpha_c);
    wubu_kmath_host_rmsnorm(1e-5f, x, ln, xn, NULL, T, D);
    wubu_kmath_host_gemm(1.0f, 0.0f, 0, 1, xn, wq, Uq, T, D, D, D, D, D);
    wubu_kmath_host_gemm(1.0f, 0.0f, 0, 1, xn, wk, Uk, T, D, D, D, D, D);
    wubu_kmath_host_gemm(1.0f, 0.0f, 0, 1, xn, wv, Uv, T, D, D, D, D, D);

    for (size_t t = 0; t < T; t++) {
        for (size_t h = 0; h < H; h++) {
            size_t base = t * D + h * DH;
            double u[DH], p[DH];
            for (size_t j = 0; j < DH; j++) u[j] = (double)Uq[base + j];
            wubu_kmath_attn_lift_fwd(ac, tau, u, p, DH, bound);
            for (size_t j = 0; j < DH; j++) q[base + j] = p[j];
            for (size_t j = 0; j < DH; j++) u[j] = (double)Uk[base + j];
            wubu_kmath_attn_lift_fwd(ac, tau, u, p, DH, bound);
            for (size_t j = 0; j < DH; j++) k[base + j] = p[j];
            for (size_t j = 0; j < DH; j++) u[j] = (double)Uv[base + j];
            wubu_kmath_attn_lift_fwd(ac, tau, u, p, DH, bound);
            for (size_t j = 0; j < DH; j++) v[base + j] = p[j];
        }
    }
    {
        double w2[2] = { rho, 1.0 };
        for (size_t e = 0; e < (size_t)(T - W); e++) {
            for (size_t h = 0; h < H; h++) {
                size_t base = e * D + h * DH;
                if (e == 0u) {
                    for (size_t j = 0; j < DH; j++) {
                        knest[base + j] = k[h * DH + j];
                        vnest[base + j] = v[h * DH + j];
                    }
                } else {
                    const double *kpts[2] = { knest + (e - 1u) * D + h * DH,
                                              k + e * D + h * DH };
                    const double *vpts[2] = { vnest + (e - 1u) * D + h * DH,
                                              v + e * D + h * DH };
                    wubu_kmath_attn_midpoint_fwd(ac, kpts, w2, 2,
                                                 knest + base, DH, meps, bound);
                    wubu_kmath_attn_midpoint_fwd(ac, vpts, w2, 2,
                                                 vnest + base, DH, meps, bound);
                }
            }
        }
    }
    for (size_t t = 0; t < T; t++) {
        for (size_t h = 0; h < H; h++) {
            double lb = (double)log_beta[h];
            if (lb > log_beta_limit) lb = log_beta_limit;
            if (lb < -log_beta_limit) lb = -log_beta_limit;
            double beta = exp(lb);
            const double *kp[W + 2];
            const double *vp[W + 2];
            int nslots = 0;
            if (t < W) {
                for (size_t i = 0; i <= t; i++) {
                    kp[nslots] = k + i * D + h * DH;
                    vp[nslots] = v + i * D + h * DH;
                    nslots++;
                }
            } else {
                kp[0] = knest + (t - W) * D + h * DH;
                vp[0] = vnest + (t - W) * D + h * DH;
                nslots = 1;
                for (size_t i = 1; i <= W; i++) {
                    size_t s = t - W + i;
                    kp[nslots] = k + s * D + h * DH;
                    vp[nslots] = v + s * D + h * DH;
                    nslots++;
                }
            }
            double scores[W + 2], mx = -1e30;
            for (int i = 0; i < nslots; i++) {
                scores[i] = wubu_kmath_attn_geo_score_fwd(ac, beta,
                                                          q + t * D + h * DH,
                                                          kp[i], DH, deps);
                if (scores[i] > mx) mx = scores[i];
            }
            double sum = 0.0;
            for (int i = 0; i < nslots; i++) {
                scores[i] = exp(scores[i] - mx);
                sum += scores[i];
            }
            for (int i = 0; i < nslots; i++) scores[i] /= sum;
            double mP[DH], yh[DH];
            wubu_kmath_attn_midpoint_fwd(ac, vp, scores, nslots, mP, DH,
                                         meps, bound);
            wubu_kmath_logmap0_f64(ac, mP, yh, DH);
            for (size_t j = 0; j < DH; j++)
                yg[t * D + h * DH + j] = (float)yh[j];
        }
    }
    wubu_kmath_host_gemm(1.0f, 0.0f, 0, 1, yg, wo, out_got, T, D, D, D, D, D);
    check_parity("attn-forward", out_ref, out_got, T * D);
}

/* Full ball-attention backward pipeline: the CPU reference
 * (wubu_ball_attn_backward) vs a host emulation of the exact CUDA kernel
 * sequence (row bwd, nest bwd, lift bwd, projection GEMMs, rmsnorm bwd,
 * beta/alpha grads). Any missing gradient term shows up in the compared
 * parameter gradients. */
static void test_attention_backward_pipeline(void)
{
    enum { T = 12, D = 16, H = 2, DH = 8, W = 4, NS = W + 1 };
    enum { NNEST = T - W };
    const double c_min = 0.001, c_max = 4.0;
    const double tau = 0.25, rho = 0.5;
    const double meps = 1e-12, deps = 1e-9, bound = 0.998;
    const double log_beta_limit = 20.0;
    const double alpha_c = 0.35;
    unsigned int st = 6611u;
    static float x[T * D], ln[D], wq[D * D], wk[D * D], wv[D * D], wo[D * D];
    static float log_beta[H], out_ref[T * D], dout[T * D];
    static float dx_ref[T * D], dx_got[T * D];
    static float xn[T * D], Uq[T * D], Uk[T * D], Uv[T * D];
    static float probs[T * H * NS], y_got[T * D];
    static float dUq[T * D], dUk[T * D], dUv[T * D], dxn[T * D], dy[T * D];
    static float dwq_ref[D * D], dwk_ref[D * D], dwv_ref[D * D], dwo_ref[D * D];
    static float dwq_got[D * D], dwk_got[D * D], dwv_got[D * D], dwo_got[D * D];
    static double dln_ref[D], dlb_ref[H];
    static float dln_got[D], dlb_got[H];
    static double q[T * D], k[T * D], v[T * D];
    static double knest[NNEST * D], vnest[NNEST * D];
    static double dq[T * D], dk[T * D], dv[T * D];
    static double dkN[NNEST * D], dvN[NNEST * D];
    double dbeta[H], dch[H];
    double da_ref = 0.0, da_got = 0.0;

    for (size_t i = 0; i < (size_t)(T * D); i++)
        x[i] = rng_signed(&st) * 0.5f;
    for (size_t i = 0; i < (size_t)D; i++) ln[i] = 0.7f + 0.3f * rng_unit(&st);
    for (size_t i = 0; i < (size_t)(D * D); i++) {
        wq[i] = rng_signed(&st) * 0.2f;
        wk[i] = rng_signed(&st) * 0.2f;
        wv[i] = rng_signed(&st) * 0.2f;
        wo[i] = rng_signed(&st) * 0.2f;
    }
    for (size_t i = 0; i < (size_t)H; i++) log_beta[i] = 0.1f * (float)i - 0.2f;
    for (size_t i = 0; i < (size_t)(T * D); i++) dout[i] = rng_signed(&st) * 0.3f;

    WuBuBallAttnCfg cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.attn_window = W;
    cfg.n_heads = H;
    cfg.d_head = DH;
    cfg.d_model = D;
    cfg.c_min = c_min;
    cfg.c_max = c_max;
    cfg.tangent_beta = tau;
    cfg.nest_decay = rho;
    cfg.euclidean_mode = 0;

    /* --- CPU reference forward + backward ------------------------------- */
    float alpha_f = (float)alpha_c;
    double bn2 = 0.0;
    WuBuBallAttnCache *cache = NULL;
    CHECK(wubu_ball_attn_forward(&cfg, x, ln, wq, wk, wv, wo, &alpha_f,
                                 log_beta, T, out_ref, &bn2, &cache) == 0);
    CHECK(cache != NULL);
    double dln_d[D], dwq_d[D * D], dwk_d[D * D], dwv_d[D * D], dwo_d[D * D];
    double dlb_d[H];
    memset(dln_d, 0, sizeof(dln_d));
    memset(dwq_d, 0, sizeof(dwq_d));
    memset(dwk_d, 0, sizeof(dwk_d));
    memset(dwv_d, 0, sizeof(dwv_d));
    memset(dwo_d, 0, sizeof(dwo_d));
    memset(dlb_d, 0, sizeof(dlb_d));
    for (size_t i = 0; i < (size_t)(T * D); i++) dx_ref[i] = dout[i];
    wubu_ball_attn_backward(&cfg, cache, dout, T, dx_ref,
                            wq, wk, wv, wo, dln_d, dwq_d, dwk_d, dwv_d,
                            dwo_d, &da_ref, dlb_d);
    wubu_ball_attn_cache_free(cache);
    for (size_t i = 0; i < (size_t)D; i++) dln_ref[i] = dln_d[i];
    for (size_t i = 0; i < (size_t)(D * D); i++) {
        dwq_ref[i] = (float)dwq_d[i];
        dwk_ref[i] = (float)dwk_d[i];
        dwv_ref[i] = (float)dwv_d[i];
        dwo_ref[i] = (float)dwo_d[i];
    }
    for (size_t i = 0; i < (size_t)H; i++) dlb_ref[i] = dlb_d[i];

    /* --- CUDA kernel-sequence emulation --------------------------------- */
    double ac = wubu_ball_attn_curvature(c_min, c_max, alpha_c);
    wubu_kmath_host_rmsnorm(1e-5f, x, ln, xn, NULL, T, D);
    wubu_kmath_host_gemm(1.0f, 0.0f, 0, 1, xn, wq, Uq, T, D, D, D, D, D);
    wubu_kmath_host_gemm(1.0f, 0.0f, 0, 1, xn, wk, Uk, T, D, D, D, D, D);
    wubu_kmath_host_gemm(1.0f, 0.0f, 0, 1, xn, wv, Uv, T, D, D, D, D, D);
    for (size_t t = 0; t < T; t++) {
        for (size_t h = 0; h < H; h++) {
            size_t base = t * D + h * DH;
            double u[DH], p[DH];
            for (size_t j = 0; j < DH; j++) u[j] = (double)Uq[base + j];
            wubu_kmath_attn_lift_fwd(ac, tau, u, p, DH, bound);
            for (size_t j = 0; j < DH; j++) q[base + j] = p[j];
            for (size_t j = 0; j < DH; j++) u[j] = (double)Uk[base + j];
            wubu_kmath_attn_lift_fwd(ac, tau, u, p, DH, bound);
            for (size_t j = 0; j < DH; j++) k[base + j] = p[j];
            for (size_t j = 0; j < DH; j++) u[j] = (double)Uv[base + j];
            wubu_kmath_attn_lift_fwd(ac, tau, u, p, DH, bound);
            for (size_t j = 0; j < DH; j++) v[base + j] = p[j];
        }
    }
    {
        double w2[2] = { rho, 1.0 };
        for (size_t e = 0; e < (size_t)NNEST; e++) {
            for (size_t h = 0; h < H; h++) {
                size_t base = e * D + h * DH;
                if (e == 0u) {
                    for (size_t j = 0; j < DH; j++) {
                        knest[base + j] = k[h * DH + j];
                        vnest[base + j] = v[h * DH + j];
                    }
                } else {
                    const double *kpts[2] = { knest + (e - 1u) * D + h * DH,
                                              k + e * D + h * DH };
                    const double *vpts[2] = { vnest + (e - 1u) * D + h * DH,
                                              v + e * D + h * DH };
                    wubu_kmath_attn_midpoint_fwd(ac, kpts, w2, 2,
                                                 knest + base, DH, meps, bound);
                    wubu_kmath_attn_midpoint_fwd(ac, vpts, w2, 2,
                                                 vnest + base, DH, meps, bound);
                }
            }
        }
    }
    for (size_t t = 0; t < T; t++) {
        for (size_t h = 0; h < H; h++) {
            double lb = (double)log_beta[h];
            if (lb > log_beta_limit) lb = log_beta_limit;
            if (lb < -log_beta_limit) lb = -log_beta_limit;
            double beta = exp(lb);
            const double *kp[NS], *vp[NS];
            int nslots = 0;
            if (t < W) {
                for (size_t i = 0; i <= t; i++) {
                    kp[nslots] = k + i * D + h * DH;
                    vp[nslots] = v + i * D + h * DH;
                    nslots++;
                }
            } else {
                kp[0] = knest + (t - W) * D + h * DH;
                vp[0] = vnest + (t - W) * D + h * DH;
                nslots = 1;
                for (size_t i = 1; i <= W; i++) {
                    size_t s = t - W + i;
                    kp[nslots] = k + s * D + h * DH;
                    vp[nslots] = v + s * D + h * DH;
                    nslots++;
                }
            }
            double scores[NS], mx = -1e30;
            for (int i = 0; i < nslots; i++) {
                scores[i] = wubu_kmath_attn_geo_score_fwd(ac, beta,
                                                          q + t * D + h * DH,
                                                          kp[i], DH, deps);
                if (scores[i] > mx) mx = scores[i];
            }
            double sum = 0.0;
            for (int i = 0; i < nslots; i++) {
                scores[i] = exp(scores[i] - mx);
                sum += scores[i];
            }
            for (int i = 0; i < nslots; i++) scores[i] /= sum;
            float *pstore = probs + (t * H + h) * NS;
            for (int i = 0; i < nslots; i++) pstore[i] = (float)scores[i];
            double mP[DH], yh[DH];
            wubu_kmath_attn_midpoint_fwd(ac, vp, scores, nslots, mP, DH,
                                         meps, bound);
            wubu_kmath_logmap0_f64(ac, mP, yh, DH);
            for (size_t j = 0; j < DH; j++)
                y_got[t * D + h * DH + j] = (float)yh[j];
        }
    }

    /* CUDA backward: out projection, then the kernel sequence in order. */
    memset(dy, 0, sizeof(dy));
    wubu_kmath_host_gemm(1.0f, 0.0f, 0, 0, dout, wo, dy, T, D, D, D, D, D);
    memset(dwo_got, 0, sizeof(dwo_got));
    wubu_kmath_host_gemm(1.0f, 0.0f, 1, 0, dout, y_got, dwo_got, D, D, T,
                         D, D, D);
    memset(dq, 0, sizeof(dq));
    memset(dk, 0, sizeof(dk));
    memset(dv, 0, sizeof(dv));
    memset(dkN, 0, sizeof(dkN));
    memset(dvN, 0, sizeof(dvN));
    for (size_t h = 0; h < H; h++) { dbeta[h] = 0.0; dch[h] = 0.0; }

    for (size_t h = 0; h < H; h++) {
        double lb_h = (double)log_beta[h];
        if (lb_h > log_beta_limit) lb_h = log_beta_limit;
        if (lb_h < -log_beta_limit) lb_h = -log_beta_limit;
        double beta_h = exp(lb_h);
        for (size_t tt = T; tt-- > 0u; ) {
            size_t t = tt;
            const double *kp[NS], *vp[NS];
            double *dkp[NS], *dvp[NS];
            int nslots = 0;
            if (t < W) {
                for (size_t i = 0; i <= t; i++) {
                    size_t s = i;
                    kp[nslots] = k + s * D + h * DH;
                    vp[nslots] = v + s * D + h * DH;
                    dkp[nslots] = dk + s * D + h * DH;
                    dvp[nslots] = dv + s * D + h * DH;
                    nslots++;
                }
            } else {
                kp[0] = knest + (t - W) * D + h * DH;
                vp[0] = vnest + (t - W) * D + h * DH;
                dkp[0] = dkN + (t - W) * D + h * DH;
                dvp[0] = dvN + (t - W) * D + h * DH;
                nslots = 1;
                for (size_t i = 1; i <= W; i++) {
                    size_t s = t - W + i;
                    kp[nslots] = k + s * D + h * DH;
                    vp[nslots] = v + s * D + h * DH;
                    dkp[nslots] = dk + s * D + h * DH;
                    dvp[nslots] = dv + s * D + h * DH;
                    nslots++;
                }
            }
            const double *qt = q + t * D + h * DH;
            double dyt[DH];
            for (size_t j = 0; j < DH; j++) dyt[j] = (double)dy[t * D + h * DH + j];
            const float *pstore = probs + (t * H + h) * NS;
            double pw[NS];
            for (int i = 0; i < nslots; i++) pw[i] = (double)pstore[i];
            double ytmp[DH], mP[DH], dmP[DH];
            for (size_t j = 0; j < DH; j++)
                ytmp[j] = (double)y_got[t * D + h * DH + j];
            wubu_kmath_expmap0_f64(ac, ytmp, mP, DH);
            double dc_log = 0.0;
            wubu_kmath_logmap0_bwd_f64(ac, mP, dyt, dmP, &dc_log, DH);
            dch[h] += dc_log;
            double dp[NS];
            for (int i = 0; i < nslots; i++) dp[i] = 0.0;
            wubu_kmath_attn_midpoint_bwd(ac, vp, pw, nslots, dmP, dvp, dp,
                                         &dch[h], DH, meps);
            double sum_pdp = 0.0;
            for (int i = 0; i < nslots; i++) sum_pdp += pw[i] * dp[i];
            double dqt[DH];
            for (size_t j = 0; j < DH; j++) dqt[j] = 0.0;
            for (int i = 0; i < nslots; i++) {
                double ds = pw[i] * (dp[i] - sum_pdp);
                double dbeta_h = 0.0;
                wubu_kmath_attn_geo_score_bwd(ac, beta_h, qt, kp[i], DH, ds, dqt,
                                              dkp[i], &dch[h], &dbeta_h, deps);
                dbeta[h] += dbeta_h;
            }
            for (size_t j = 0; j < DH; j++)
                dq[t * D + h * DH + j] += dqt[j];
        }
    }
    for (size_t ee = (size_t)NNEST; ee-- > 0u; ) {
        for (size_t h = 0; h < H; h++) {
            double *dkn = dkN + ee * D + h * DH;
            double *dvn = dvN + ee * D + h * DH;
            if (ee == 0u) {
                for (size_t j = 0; j < DH; j++) {
                    dk[h * DH + j] += dkn[j];
                    dv[h * DH + j] += dvn[j];
                }
            } else {
                const double *kpts[2] = { knest + (ee - 1u) * D + h * DH,
                                          k + ee * D + h * DH };
                const double *vpts[2] = { vnest + (ee - 1u) * D + h * DH,
                                          v + ee * D + h * DH };
                double *kdst[2] = { dkN + (ee - 1u) * D + h * DH,
                                    dk + ee * D + h * DH };
                double *vdst[2] = { dvN + (ee - 1u) * D + h * DH,
                                    dv + ee * D + h * DH };
                double w2[2] = { rho, 1.0 };
                wubu_kmath_attn_midpoint_bwd(ac, kpts, w2, 2, dkn, kdst, NULL,
                                             &dch[h], DH, meps);
                wubu_kmath_attn_midpoint_bwd(ac, vpts, w2, 2, dvn, vdst, NULL,
                                             &dch[h], DH, meps);
            }
        }
    }
    for (size_t h = 0; h < H; h++) {
        double dc_acc = 0.0;
        for (size_t t = 0; t < T; t++) {
            size_t base = t * D + h * DH;
            double u[DH], du[DH];
            for (size_t j = 0; j < DH; j++) u[j] = (double)Uq[base + j];
            wubu_kmath_attn_lift_bwd(ac, tau, u, dq + base, du, &dc_acc, DH);
            for (size_t j = 0; j < DH; j++) dUq[base + j] = (float)du[j];
            for (size_t j = 0; j < DH; j++) u[j] = (double)Uk[base + j];
            wubu_kmath_attn_lift_bwd(ac, tau, u, dk + base, du, &dc_acc, DH);
            for (size_t j = 0; j < DH; j++) dUk[base + j] = (float)du[j];
            for (size_t j = 0; j < DH; j++) u[j] = (double)Uv[base + j];
            wubu_kmath_attn_lift_bwd(ac, tau, u, dv + base, du, &dc_acc, DH);
            for (size_t j = 0; j < DH; j++) dUv[base + j] = (float)du[j];
        }
        dch[h] += dc_acc;
    }
    wubu_kmath_host_gemm(1.0f, 0.0f, 1, 0, dUq, xn, dwq_got, D, D, T, D, D, D);
    wubu_kmath_host_gemm(1.0f, 0.0f, 1, 0, dUk, xn, dwk_got, D, D, T, D, D, D);
    wubu_kmath_host_gemm(1.0f, 0.0f, 1, 0, dUv, xn, dwv_got, D, D, T, D, D, D);
    memset(dxn, 0, sizeof(dxn));
    wubu_kmath_host_gemm(1.0f, 0.0f, 0, 0, dUq, wq, dxn, T, D, D, D, D, D);
    wubu_kmath_host_gemm(1.0f, 1.0f, 0, 0, dUk, wk, dxn, T, D, D, D, D, D);
    wubu_kmath_host_gemm(1.0f, 1.0f, 0, 0, dUv, wv, dxn, T, D, D, D, D, D);
    static float dxn_b[T * D];
    memset(dxn_b, 0, sizeof(dxn_b));
    memset(dln_got, 0, sizeof(dln_got));
    wubu_kmath_host_rmsnorm_bwd(1e-5f, x, ln, NULL, dxn, dxn_b, dln_got, T, D);
    for (size_t i = 0; i < (size_t)(T * D); i++) dx_got[i] = dout[i] + dxn_b[i];
    double dsum = 0.0;
    for (size_t h = 0; h < H; h++) dsum += dch[h];
    double sig = 1.0 / (1.0 + exp(-alpha_c));
    da_got = dsum * (c_max - c_min) * sig * (1.0 - sig);
    for (size_t h = 0; h < H; h++) {
        double lb = (double)log_beta[h];
        if (lb > log_beta_limit) lb = log_beta_limit;
        if (lb < -log_beta_limit) lb = -log_beta_limit;
        dlb_got[h] = (float)(dbeta[h] * exp(lb));
    }

    /* --- compare every gradient ---------------------------------------- */
    static float tmp_a[D * D], tmp_b[D * D];
    for (size_t i = 0; i < (size_t)(T * D); i++) { tmp_a[i] = dx_ref[i]; tmp_b[i] = dx_got[i]; }
    check_parity("attn-bwd-dx", tmp_a, tmp_b, T * D);
    for (size_t i = 0; i < (size_t)(D * D); i++) { tmp_a[i] = dwq_ref[i]; tmp_b[i] = dwq_got[i]; }
    check_parity("attn-bwd-dwq", tmp_a, tmp_b, D * D);
    for (size_t i = 0; i < (size_t)(D * D); i++) { tmp_a[i] = dwk_ref[i]; tmp_b[i] = dwk_got[i]; }
    check_parity("attn-bwd-dwk", tmp_a, tmp_b, D * D);
    for (size_t i = 0; i < (size_t)(D * D); i++) { tmp_a[i] = dwv_ref[i]; tmp_b[i] = dwv_got[i]; }
    check_parity("attn-bwd-dwv", tmp_a, tmp_b, D * D);
    for (size_t i = 0; i < (size_t)(D * D); i++) { tmp_a[i] = dwo_ref[i]; tmp_b[i] = dwo_got[i]; }
    check_parity("attn-bwd-dwo", tmp_a, tmp_b, D * D);
    for (size_t i = 0; i < (size_t)D; i++) { tmp_a[i] = (float)dln_ref[i]; tmp_b[i] = dln_got[i]; }
    check_parity("attn-bwd-dln", tmp_a, tmp_b, D);
    for (size_t i = 0; i < (size_t)H; i++) { tmp_a[i] = (float)dlb_ref[i]; tmp_b[i] = dlb_got[i]; }
    check_parity("attn-bwd-dlogbeta", tmp_a, tmp_b, H);
    {
        double da_err = fabs(da_ref - da_got) / (fabs(da_ref) > 1e-6 ? fabs(da_ref) : 1.0);
        printf("[attn-bwd] dalpha rel_err=%.3e (ref=%.6e got=%.6e)\n",
               da_err, da_ref, da_got);
        CHECK(da_err < 1e-4 || fabs(da_ref - da_got) < 1e-6);
    }
}

static double fd_attn_lift_loss(double c, double tau, double bound,
                                const double *u, const double *dp, size_t d,
                                int idx, double eps)
{
    double uu[16], p[16];
    for (size_t j = 0; j < d; j++) uu[j] = u[j];
    uu[idx] += eps;
    wubu_kmath_attn_lift_fwd(c, tau, uu, p, d, bound);
    double lp = 0.0;
    for (size_t j = 0; j < d; j++) lp += dp[j] * p[j];
    uu[idx] -= 2.0 * eps;
    wubu_kmath_attn_lift_fwd(c, tau, uu, p, d, bound);
    double lm = 0.0;
    for (size_t j = 0; j < d; j++) lm += dp[j] * p[j];
    return (lp - lm) / (2.0 * eps);
}

static void test_attention_grads(void)
{
    const double c = 0.3, tau = 0.25, bound = 0.998;
    const size_t d = 8;
    unsigned int st = 771u;
    double u[8], dp[8], du[8], dc = 0.0, num[8];
    for (size_t j = 0; j < d; j++) { u[j] = rng_signed(&st) * 0.4; dp[j] = rng_signed(&st); }
    wubu_kmath_attn_lift_bwd(c, tau, u, dp, du, &dc, d);
    double worst = 0.0;
    for (size_t j = 0; j < d; j++) {
        num[j] = fd_attn_lift_loss(c, tau, bound, u, dp, d, (int)j, 1e-6);
        double e = fabs(num[j] - du[j]);
        if (e > worst) worst = e;
    }
    printf("[parity] attn-lift-bwd      max_abs=%.3e\n", worst);
    CHECK(worst < 1e-5);

    /* geo-score gradient finite difference */
    double q[8], kk[8], dq[8] = {0}, dk[8] = {0}, db = 0.0, dc2 = 0.0;
    for (size_t j = 0; j < d; j++) { q[j] = rng_signed(&st) * 0.3; kk[j] = rng_signed(&st) * 0.3; }
    double ds = 1.0;
    wubu_kmath_attn_geo_score_bwd(c, 1.3, q, kk, d, ds, dq, dk, &dc2, &db, 1e-9);
    double worst2 = 0.0;
    for (size_t j = 0; j < d; j++) {
        double qp[8], km[8];
        for (size_t i = 0; i < d; i++) { qp[i] = q[i]; km[i] = kk[i]; }
        qp[j] += 1e-6;
        double sp = wubu_kmath_attn_geo_score_fwd(c, 1.3, qp, kk, d, 1e-9);
        qp[j] -= 2e-6;
        double sm = wubu_kmath_attn_geo_score_fwd(c, 1.3, qp, kk, d, 1e-9);
        double e = fabs((sp - sm) / 2e-6 - dq[j]);
        if (e > worst2) worst2 = e;
        for (size_t i = 0; i < d; i++) { qp[i] = q[i]; km[i] = kk[i]; }
        km[j] += 1e-6;
        sp = wubu_kmath_attn_geo_score_fwd(c, 1.3, q, km, d, 1e-9);
        km[j] -= 2e-6;
        sm = wubu_kmath_attn_geo_score_fwd(c, 1.3, q, km, d, 1e-9);
        e = fabs((sp - sm) / 2e-6 - dk[j]);
        if (e > worst2) worst2 = e;
    }
    printf("[parity] attn-score-bwd     max_abs=%.3e\n", worst2);
    CHECK(worst2 < 1e-5);
}

/* Attention midpoint forward/backward: finite-difference check of the score
 * path (dp) and the mixture weights (dw). A backward that drops dp (the CUDA
 * row kernel used to pass NULL for dw) fails this check immediately. */
static double attn_midpoint_loss(double c, const double *const *pts,
                                 const double *w, int n, size_t d,
                                 const double *dmP, double meps,
                                 double bound)
{
    double out[16];
    wubu_kmath_attn_midpoint_fwd(c, pts, w, n, out, d, meps, bound);
    double l = 0.0;
    for (size_t j = 0; j < d; j++) l += dmP[j] * out[j];
    return l;
}

static void test_attn_midpoint_grads(void)
{
    enum { N = 4, DH = 8 };
    const double c = 0.3;
    const double meps = 1e-12, bound = 0.998;
    unsigned int st = 8123u;
    double pts_data[N][DH];
    double w[N], dmP[DH];
    const double *pts[N];
    double dpts_data[N][DH];
    double *dpts[N];
    for (int i = 0; i < N; i++) {
        for (size_t j = 0; j < DH; j++)
            pts_data[i][j] = rng_signed(&st) * 0.2;
        pts[i] = pts_data[i];
        dpts[i] = dpts_data[i];
        for (size_t j = 0; j < DH; j++) dpts_data[i][j] = 0.0;
        w[i] = 0.2 + rng_unit(&st);
    }
    for (size_t j = 0; j < DH; j++) dmP[j] = rng_signed(&st);

    double dw[N];
    for (int i = 0; i < N; i++) dw[i] = 0.0;
    double dc = 0.0;
    wubu_kmath_attn_midpoint_bwd(c, pts, w, N, dmP, dpts, dw, &dc, DH, meps);

    double worst = 0.0;
    /* dw finite difference */
    for (int i = 0; i < N; i++) {
        double wp[N], wm[N];
        for (int k = 0; k < N; k++) { wp[k] = w[k]; wm[k] = w[k]; }
        const double h = 1e-6;
        wp[i] += h;
        wm[i] -= h;
        double lp = attn_midpoint_loss(c, pts, wp, N, DH, dmP, meps, bound);
        double lm = attn_midpoint_loss(c, pts, wm, N, DH, dmP, meps, bound);
        double e = fabs((lp - lm) / (2.0 * h) - dw[i]);
        if (e > worst) worst = e;
    }
    /* dpts finite difference on a few coordinates */
    for (int i = 0; i < N; i++) {
        for (size_t j = 0; j < DH; j += 3u) {
            double save = pts_data[i][j];
            const double h = 1e-6;
            pts_data[i][j] = save + h;
            double lp = attn_midpoint_loss(c, pts, w, N, DH, dmP, meps, bound);
            pts_data[i][j] = save - h;
            double lm = attn_midpoint_loss(c, pts, w, N, DH, dmP, meps, bound);
            pts_data[i][j] = save;
            double e = fabs((lp - lm) / (2.0 * h) - dpts_data[i][j]);
            if (e > worst) worst = e;
        }
    }
    printf("[parity] attn-midpoint-bwd  max_abs=%.3e\n", worst);
    CHECK(worst < 1e-5);
}

static double delta_loss(const double *kr, const double *qr, const double *vv,
                         double za, double zb, const float *sp, double *o,
                         const double *dout, size_t R)
{
    float so[64];
    double av = 0.0, bv = 0.0;
    wubu_kmath_delta_step_fwd(kr, qr, vv, za, zb, sp, so, o, &av, &bv, R, 1e-6);
    double l = 0.0;
    for (size_t i = 0; i < R; i++) l += dout[i] * o[i];
    return l;
}

static void test_delta_grads(void)
{
    const size_t R = 8;
    unsigned int st = 5150u;
    double kr[8], qr[8], vv[8], dout[8], o[8];
    for (size_t i = 0; i < R; i++) {
        kr[i] = rng_signed(&st);
        qr[i] = rng_signed(&st);
        vv[i] = rng_signed(&st);
        dout[i] = rng_signed(&st);
    }
    float state[64];
    for (size_t i = 0; i < R * R; i++) state[i] = (float)rng_signed(&st) * 0.1f;
    float state_cur[64];
    double av = 0.0, bv = 0.0;
    wubu_kmath_delta_step_fwd(kr, qr, vv, 0.3, -0.2, state, state_cur,
                              o, &av, &bv, R, 1e-6);
    double G[64 * 64];
    for (size_t i = 0; i < R * R; i++) G[i] = 0.0;
    double dk[8], dq[8], dv[8], dza = 0.0, dzb = 0.0;
    wubu_kmath_delta_step_bwd(kr, qr, vv, av, bv, state, state_cur, dout,
                              dk, dq, dv, &dza, &dzb, G, R, 1e-6);

    double worst = 0.0;
    for (size_t j = 0; j < R; j++) {
        double krp[8], krm[8];
        for (size_t i = 0; i < R; i++) { krp[i] = kr[i]; krm[i] = kr[i]; }
        krp[j] += 1e-6; krm[j] -= 1e-6;
        double lp = delta_loss(krp, qr, vv, 0.3, -0.2, state, o, dout, R);
        double lm = delta_loss(krm, qr, vv, 0.3, -0.2, state, o, dout, R);
        double e = fabs((lp - lm) / 2e-6 - dk[j]);
        if (e > worst) worst = e;

        for (size_t i = 0; i < R; i++) { krp[i] = kr[i]; }
        double qrp[8], qrm[8];
        for (size_t i = 0; i < R; i++) { qrp[i] = qr[i]; qrm[i] = qr[i]; }
        qrp[j] += 1e-6; qrm[j] -= 1e-6;
        lp = delta_loss(kr, qrp, vv, 0.3, -0.2, state, o, dout, R);
        lm = delta_loss(kr, qrm, vv, 0.3, -0.2, state, o, dout, R);
        e = fabs((lp - lm) / 2e-6 - dq[j]);
        if (e > worst) worst = e;

        double vp[8], vm[8];
        for (size_t i = 0; i < R; i++) { vp[i] = vv[i]; vm[i] = vv[i]; }
        vp[j] += 1e-6; vm[j] -= 1e-6;
        lp = delta_loss(kr, qr, vp, 0.3, -0.2, state, o, dout, R);
        lm = delta_loss(kr, qr, vm, 0.3, -0.2, state, o, dout, R);
        e = fabs((lp - lm) / 2e-6 - dv[j]);
        if (e > worst) worst = e;
    }
    {
        double lp = delta_loss(kr, qr, vv, 0.3 + 1e-6, -0.2, state, o, dout, R);
        double lm = delta_loss(kr, qr, vv, 0.3 - 1e-6, -0.2, state, o, dout, R);
        double e = fabs((lp - lm) / 2e-6 - dza);
        if (e > worst) worst = e;
        lp = delta_loss(kr, qr, vv, 0.3, -0.2 + 1e-6, state, o, dout, R);
        lm = delta_loss(kr, qr, vv, 0.3, -0.2 - 1e-6, state, o, dout, R);
        e = fabs((lp - lm) / 2e-6 - dzb);
        if (e > worst) worst = e;
    }
    printf("[parity] delta-step-bwd     max_abs=%.3e\n", worst);
    /* The recurrent state is stored as f32 (matching the CPU trainer), so a
     * central difference with h=1e-6 sees f32 quantisation noise; keep a
     * looser bound that still fails on any sign or missing-term error. */
    CHECK(worst < 8e-3);
}

static double multihop_contract_loss(const double *y, const double *g,
                                     double limit)
{
    double r = sqrt(y[0] * y[0] + y[1] * y[1] + y[2] * y[2]);
    double sc = wubu_kmath_ball_contract_scale(r, limit);
    double sum = 0.0;
    for (size_t i = 0; i < 3u; i++) sum += g[i] * sc * y[i];
    return sum;
}

static void test_multihop_ball_contract_bwd(void)
{
    const double y[3] = { 1.0, 1.3, -0.4 };
    const double g[3] = { 0.3, -0.7, 0.5 };
    const double limit = 1.0;
    double r = sqrt(y[0] * y[0] + y[1] * y[1] + y[2] * y[2]);
    double sc = wubu_kmath_ball_contract_scale(r, limit);
    CHECK(sc < 1.0);
    double udot = 0.0;
    for (size_t i = 0; i < 3u; i++) udot += (y[i] / r) * g[i];
    double worst = 0.0;
    for (size_t i = 0; i < 3u; i++) {
        double analytic = wubu_kmath_ball_contract_bwd(g[i], y[i], r, udot, sc);
        double yp[3], ym[3];
        for (size_t k = 0; k < 3u; k++) { yp[k] = y[k]; ym[k] = y[k]; }
        yp[i] += 1e-6;
        ym[i] -= 1e-6;
        double fd = (multihop_contract_loss(yp, g, limit) -
                     multihop_contract_loss(ym, g, limit)) / 2e-6;
        double e = fabs(fd - analytic);
        if (e > worst) worst = e;
    }
    CHECK(worst < 1e-7);
    double sc_u = wubu_kmath_ball_contract_scale(0.5, limit);
    CHECK(sc_u == 1.0);
    CHECK(wubu_kmath_ball_contract_bwd(g[0], y[0], r, udot, sc_u) == g[0]);
    printf("[parity] multihop-contract-bwd max_abs=%.3e\n", worst);
}

static void test_entail_cone_cap_parity(void)
{
    /* The CUDA/HIP entail-cone kernel caps its pair gradient with
     * wubu_kmath_entail_cone_cap_scale. Verify that shared device math
     * reproduces the CPU capped pair gradient element for element. */
    enum { D = 8 };
    float par[D] = { 0.0063f, -0.0041f, 0.0022f, 0.0055f,
                     -0.0010f, 0.0031f, 0.0061f, -0.0052f };
    float ch[D]  = { 0.0064f, -0.0040f, 0.0023f, 0.0054f,
                     -0.0011f, 0.0030f, 0.0062f, -0.0051f };
    float gp0[D], gq0[D], gp_cap[D], gq_cap[D];
    double loss0 = wubu_entail_cone_pair_loss_grad_capped(
        1.0, 0.5, D, par, ch, gp0, gq0, 0.0);
    double g2 = 0.0;
    for (int i = 0; i < D; i++)
        g2 += (double)gp0[i] * (double)gp0[i] + (double)gq0[i] * (double)gq0[i];
    const double cap = 10.0;
    CHECK(loss0 > 0.0);
    CHECK(g2 > cap * cap);

    double scale = wubu_kmath_entail_cone_cap_scale(g2, cap);
    CHECK(scale < 1.0);
    CHECK(wubu_kmath_entail_cone_cap_scale(g2, 0.0) == 1.0);
    CHECK(wubu_kmath_entail_cone_cap_scale(cap * cap * 0.5, cap) == 1.0);

    (void)wubu_entail_cone_pair_loss_grad_capped(1.0, 0.5, D, par, ch,
                                                 gp_cap, gq_cap, cap);
    float ref[2 * D], got[2 * D];
    for (int i = 0; i < D; i++) {
        ref[i] = gp_cap[i];
        ref[D + i] = gq_cap[i];
        got[i] = (float)((double)gp0[i] * scale);
        got[D + i] = (float)((double)gq0[i] * scale);
    }
    double norm_dev = 0.0;
    for (int i = 0; i < 2 * D; i++) norm_dev += (double)got[i] * (double)got[i];
    CHECK(sqrt(norm_dev) <= cap * (1.0 + 1e-5));
    check_parity("entail_cone_cap", ref, got, 2 * D);
}

static void test_hpq_parity(void)
{
    enum { N = 24, D = 3, L = 4, K = 16 };
    float *pts = (float *)calloc((size_t)N * D, sizeof(float));
    CHECK(pts != NULL);
    unsigned int st = 991u;
    for (int i = 0; i < N * D; i++) pts[i] = rng_unit(&st);

    WuBuHPQ q;
    CHECK(wubu_hpq_build(pts, N, D, L, K, 0.1f, 0.999f, 4, 3u, &q) == 0);
    int *codes_ref = (int *)calloc((size_t)N * L, sizeof(int));
    int *codes_km = (int *)calloc((size_t)N * L, sizeof(int));
    for (int i = 0; i < N; i++)
        CHECK(wubu_hpq_encode(&q, pts + (size_t)i * D,
                              codes_ref + (size_t)i * L) == 0);

    float *rec_ref = (float *)calloc((size_t)N * D, sizeof(float));
    float *rec_km = (float *)calloc((size_t)N * D, sizeof(float));
    for (int i = 0; i < N; i++)
        wubu_hpq_decode(&q, codes_ref + (size_t)i * L, rec_ref + (size_t)i * D);

    /* Device-math parity: wubu_kmath_hpq_* is the exact code the CUDA kernels
     * call, so this comparison is meaningful on a CPU-only host. */
    for (int i = 0; i < N; i++) {
        float resid[8];
        wubu_kmath_hpq_encode(q.codebooks, q.L, q.K, q.D, q.c, q.cap,
                              pts + (size_t)i * D, codes_km + (size_t)i * L,
                              resid);
    }
    int km_same = 1;
    for (int i = 0; i < N * L; i++)
        if (codes_ref[i] != codes_km[i]) km_same = 0;
    CHECK(km_same);
    for (int i = 0; i < N; i++)
        wubu_kmath_hpq_decode(q.codebooks, q.L, q.K, q.D, q.cap,
                              codes_km + (size_t)i * L,
                              rec_km + (size_t)i * D);
    check_parity("hpq_kmath_decode", rec_ref, rec_km, (size_t)N * D);

    /* Backend dispatch is only a parity check when a CUDA kernel actually
     * runs. On a CUDA-less build wubu_gpu_hpq_* falls back to the same CPU
     * functions as *_ref, so comparing them would be tautological. */
    if (wubu_gpu_active_kind() == WUBU_GPU_CUDA) {
        int *codes_gpu = (int *)calloc((size_t)N * L, sizeof(int));
        float *rec_gpu = (float *)calloc((size_t)N * D, sizeof(float));
        WuBuGpuHpqConfig cfg;
        cfg.L = q.L;
        cfg.K = q.K;
        cfg.D = q.D;
        cfg.curvature = q.c;
        cfg.cap = q.cap;
        cfg.codebooks = q.codebooks;
        CHECK(wubu_gpu_hpq_encode_f32(&cfg, pts, N, codes_gpu) == 0);
        int same = 1;
        for (int i = 0; i < N * L; i++)
            if (codes_ref[i] != codes_gpu[i]) same = 0;
        CHECK(same);
        CHECK(wubu_gpu_hpq_decode_f32(&cfg, codes_gpu, N, rec_gpu) == 0);
        check_parity("hpq_decode", rec_ref, rec_gpu, (size_t)N * D);
        free(codes_gpu);
        free(rec_gpu);
    } else {
        printf("[parity] hpq_backend CUDA inactive: backend dispatch parity "
               "skipped (CPU fallback is not a GPU parity check)\n");
    }

    wubu_hpq_free(&q);
    free(pts);
    free(codes_ref);
    free(codes_km);
    free(rec_ref);
    free(rec_km);
}

int main(void)
{
    CHECK(wubu_gpu_global_init() == 0);

    test_curvature_sweep();
    test_clamp_path();
    test_zero_vector_backward();
    run_rmsnorm_case(1e-5f, 4u, 8u, 1, 31337u);
    run_rmsnorm_case(1e-3f, 4u, 16u, 0, 31338u);
    run_rmsnorm_case(1e-1f, 3u, 12u, 1, 31339u);
    test_gemm();
    test_ffn_act();
    test_topk_mask();
    test_attention_math();
    test_attention_backward_pipeline();
    test_attention_grads();
    test_attn_midpoint_grads();
    test_delta_grads();
    test_multihop_ball_contract_bwd();
    test_entail_cone_cap_parity();
    test_hpq_parity();

    wubu_gpu_global_shutdown();

    printf("[parity] summary cases=%d worst_max_abs=%.3e worst_snr=%.2f dB "
           "(gates: <1e-6, >=60 dB)\n", g_cases, g_worst_err, g_worst_snr);

    if (g_failures != 0) {
        fprintf(stderr, "test_wubu_gpu_kernel_parity: %d failure(s)\n", g_failures);
        return 1;
    }
    printf("test_wubu_gpu_kernel_parity: ALL PASS\n");
    return 0;
}
