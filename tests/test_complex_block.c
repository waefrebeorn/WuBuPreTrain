/*
 * tests/test_complex_block.c -- numerical parity of the fused 2x2 complex
 * block GEMM against the explicit real 4x4 control, plus backward FD.
 */
#include "wubu_complex_block.h"
#include "wubu_model.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, fmt, ...)                                               \
    do {                                                                    \
        if (cond) g_pass++;                                                 \
        else { g_fail++; fprintf(stderr, "FAIL [%s:%d]: " fmt "\n",         \
                                 __FILE__, __LINE__, ##__VA_ARGS__); }      \
    } while (0)

static uint32_t rng_state = 0x5EED1234u;
static float rnd(void)
{
    rng_state ^= rng_state << 13; rng_state ^= rng_state >> 17;
    rng_state ^= rng_state << 5;
    return (float)((double)(rng_state & 0xFFFFFFu) / 0x800000u - 1.0);
}

static double now_sec(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

int main(void)
{
    const size_t rows = 7u, N = 16u, K = 12u;
    const size_t n_w = wubu_complex_block_weight_count(N, K);
    CHECK(n_w == (N / 4u) * (K / 4u) * 8u, "weight count %zu", n_w);
    CHECK(n_w * 2u == N * K, "structured is half dense: %zu vs %zu", n_w, N * K);

    float *w = (float *)calloc(n_w, sizeof(float));
    float *x = (float *)calloc(rows * K, sizeof(float));
    float *y = (float *)calloc(rows * N, sizeof(float));
    float *y_ref = (float *)calloc(rows * N, sizeof(float));
    float *dx = (float *)calloc(rows * K, sizeof(float));
    float *dx_ref = (float *)calloc(rows * K, sizeof(float));
    float *dw = (float *)calloc(n_w, sizeof(float));
    float *dw_ref = (float *)calloc(n_w, sizeof(float));
    float *dy = (float *)calloc(rows * N, sizeof(float));
    CHECK(w && x && y && y_ref && dx && dx_ref && dw && dw_ref && dy, "alloc");
    if (!w || !x || !y || !y_ref || !dx || !dx_ref || !dw || !dw_ref || !dy)
        return 1;

    for (size_t i = 0; i < n_w; i++) w[i] = rnd();
    for (size_t i = 0; i < rows * K; i++) x[i] = rnd();
    for (size_t i = 0; i < rows * N; i++) dy[i] = rnd();

    int rc = wubu_complex_block_gemm_rows(rows, N, K, x, K, w, y, N, 0);
    CHECK(rc == 0, "gemm rc %d", rc);

    /* Explicit real 4x4 control: expand each block then run dense GEMM. */
    const size_t nb_out = N / 4u, nb_in = K / 4u;
    double max_fwd_err = 0.0;
    for (size_t r = 0; r < rows; r++) {
        for (size_t ob = 0; ob < nb_out; ob++) {
            for (size_t i = 0; i < 4u; i++) {
                double acc = 0.0;
                for (size_t ib = 0; ib < nb_in; ib++) {
                    float m[16];
                    wubu_complex_block_expand_4x4(w + (ob * nb_in + ib) * 8u, m);
                    for (size_t j = 0; j < 4u; j++)
                        acc += (double)m[i * 4u + j] * (double)x[r * K + ib * 4u + j];
                }
                y_ref[r * N + ob * 4u + i] = (float)acc;
            }
        }
    }
    for (size_t i = 0; i < rows * N; i++) {
        double e = fabs((double)y[i] - (double)y_ref[i]);
        if (e > max_fwd_err) max_fwd_err = e;
    }
    CHECK(max_fwd_err < 1e-4, "forward parity max_abs_err=%.3e", max_fwd_err);

    rc = wubu_complex_block_gemm_backward(rows, N, K, x, K, dy, N, w,
                                          dx, 0, dw, 0);
    CHECK(rc == 0, "backward rc %d", rc);

    /* Dense control backward on the expanded real 4x4 blocks. */
    for (size_t r = 0; r < rows; r++) {
        for (size_t ob = 0; ob < nb_out; ob++) {
            for (size_t ib = 0; ib < nb_in; ib++) {
                float m[16];
                const float *g = w + (ob * nb_in + ib) * 8u;
                wubu_complex_block_expand_4x4(g, m);
                double *dg = (double *)calloc(8u, sizeof(double));
                if (!dg) continue;
                for (size_t i = 0; i < 4u; i++) {
                    double d = (double)dy[r * N + ob * 4u + i];
                    for (size_t j = 0; j < 4u; j++) {
                        double xv = (double)x[r * K + ib * 4u + j];
                        dx_ref[r * K + ib * 4u + j] += (float)(m[i * 4u + j] * d);
                        /* Map real-matrix entry M[i,j] to gate g[k]*sign. */
                        static const int gate_of[4][4] = {
                            {0, 1, 2, 3},
                            {1, 0, 3, 2},
                            {4, 5, 6, 7},
                            {5, 4, 7, 6}
                        };
                        static const double sign_of[4][4] = {
                            { 1.0, -1.0,  1.0, -1.0},
                            { 1.0,  1.0,  1.0,  1.0},
                            { 1.0, -1.0,  1.0, -1.0},
                            { 1.0,  1.0,  1.0,  1.0}
                        };
                        dg[gate_of[i][j]] += sign_of[i][j] * d * xv;
                    }
                }
                for (size_t k = 0; k < 8u; k++)
                    dw_ref[(ob * nb_in + ib) * 8u + k] += (float)dg[k];
                free(dg);
            }
        }
    }
    double max_dx_err = 0.0, max_dw_err = 0.0;
    for (size_t i = 0; i < rows * K; i++) {
        double e = fabs((double)dx[i] - (double)dx_ref[i]);
        if (e > max_dx_err) max_dx_err = e;
    }
    for (size_t i = 0; i < n_w; i++) {
        double e = fabs((double)dw[i] - (double)dw_ref[i]);
        if (e > max_dw_err) max_dw_err = e;
    }
    CHECK(max_dx_err < 1e-4, "dx parity max_abs_err=%.3e", max_dx_err);
    CHECK(max_dw_err < 1e-4, "dw parity max_abs_err=%.3e", max_dw_err);

    /* Finite-difference check of one weight entry. */
    double base = 0.0; float eps = 1e-3f;
    for (size_t i = 0; i < rows * N; i++) base += (double)y[i] * (double)dy[i];
    size_t probe = 3u;
    w[probe] += eps;
    wubu_complex_block_gemm_rows(rows, N, K, x, K, w, y, N, 0);
    double plus = 0.0;
    for (size_t i = 0; i < rows * N; i++) plus += (double)y[i] * (double)dy[i];
    w[probe] -= 2.0f * eps;
    wubu_complex_block_gemm_rows(rows, N, K, x, K, w, y, N, 0);
    double minus = 0.0;
    for (size_t i = 0; i < rows * N; i++) minus += (double)y[i] * (double)dy[i];
    w[probe] += eps;
    double fd = (plus - minus) / (2.0 * (double)eps);
    CHECK(fabs(fd - (double)dw[probe]) < 1e-2,
          "FD dw[%zu] analytic=%.4f fd=%.4f", probe, (double)dw[probe], fd);

    /* Timing: report structural kernel speed vs an unrolled dense control. */
    const size_t big_rows = 2048u, bigN = 64u, bigK = 64u;
    const size_t big_w = wubu_complex_block_weight_count(bigN, bigK);
    float *bw = (float *)calloc(big_w, sizeof(float));
    float *bx = (float *)calloc(big_rows * bigK, sizeof(float));
    float *by = (float *)calloc(big_rows * bigN, sizeof(float));
    float *bw_dense = (float *)calloc(bigN * bigK, sizeof(float));
    if (bw && bx && by && bw_dense) {
        for (size_t i = 0; i < big_w; i++) bw[i] = rnd();
        for (size_t i = 0; i < big_rows * bigK; i++) bx[i] = rnd();
        for (size_t ob = 0; ob < bigN / 4u; ob++)
            for (size_t ib = 0; ib < bigK / 4u; ib++) {
                float m[16];
                wubu_complex_block_expand_4x4(bw + (ob * (bigK / 4u) + ib) * 8u, m);
                for (size_t i = 0; i < 4u; i++)
                    for (size_t j = 0; j < 4u; j++)
                        bw_dense[ob * 4u * bigK + ib * 4u + i * 4u + j] = m[i * 4u + j];
            }
        double t0 = now_sec();
        for (int it = 0; it < 20; it++)
            wubu_complex_block_gemm_rows(big_rows, bigN, bigK, bx, bigK, bw, by, bigN, 0);
        double t_cb = now_sec() - t0;
        t0 = now_sec();
        for (int it = 0; it < 20; it++) {
            for (size_t r = 0; r < big_rows; r++) {
                for (size_t ob = 0; ob < bigN / 4u; ob++)
                    for (size_t ib = 0; ib < bigK / 4u; ib++) {
                        const float *m = bw_dense + ob * 4u * bigK + ib * 4u;
                        const float *v = bx + r * bigK + ib * 4u;
                        float *yr = by + r * bigN + ob * 4u;
                        for (size_t i = 0; i < 4u; i++) {
                            double acc = 0.0;
                            for (size_t j = 0; j < 4u; j++)
                                acc += (double)m[i * 4u + j] * (double)v[j];
                            yr[i] = (float)acc;
                        }
                    }
            }
        }
        double t_dense = now_sec() - t0;
        printf("METRIC complex_block_forward_max_abs_err=%.3e\n", max_fwd_err);
        printf("METRIC complex_block_dx_max_abs_err=%.3e\n", max_dx_err);
        printf("METRIC complex_block_dw_max_abs_err=%.3e\n", max_dw_err);
        printf("METRIC complex_block_latency_complex_sec=%.6f\n", t_cb);
        printf("METRIC complex_block_latency_real4x4_sec=%.6f\n", t_dense);
    } else {
        printf("METRIC complex_block_latency_skipped=1\n");
    }

    free(bw); free(bx); free(by); free(bw_dense);

    /* Live-model wiring: default ON and gradients reach the block. */
    WuBuConfig mcfg = wubu_preset(WUBU_SCALE_TINY);
    mcfg.n_layers = 1u;
    mcfg.d_model = 32u;
    mcfg.n_heads = 4u;
    mcfg.d_ff = 64u;
    mcfg.ctx_len = 8u;
    mcfg.attn_window = 8u;
    mcfg.ssm_mask = 0u;
    mcfg.curv_moe_experts = 0u;
    WuBuModel model;
    memset(&model, 0, sizeof(model));
    int mrc = wubu_init(&model, &mcfg, 0xC0FFEEULL);
    CHECK(mrc == 0, "model init rc %d", mrc);
    CHECK(model.lo_complex_q != SIZE_MAX, "complex-block query block allocated");
    if (mrc == 0 && model.lo_complex_q != SIZE_MAX) {
        double *mgrad = (double *)calloc(model.n_params, sizeof(double));
        uint8_t toks[8];
        for (size_t i = 0; i < 8u; i++) toks[i] = (uint8_t)(1u + i * 7u);
        double mloss = wubu_seq_forward_backward(&model, toks, 8u, mgrad, NULL);
        CHECK(isfinite(mloss), "model loss finite %.6f", mloss);
        double cg = 0.0;
        const size_t ncw = wubu_complex_block_weight_count(32u, 32u);
        for (size_t i = 0; i < ncw; i++)
            cg += fabs(mgrad[model.off_layers + model.lo_complex_q + i]);
        CHECK(cg > 1e-12, "complex-block query receives gradient %.3e", cg);
        free(mgrad);
    }
    wubu_free(&model);

    free(w); free(x); free(y); free(y_ref);
    free(dx); free(dx_ref); free(dw); free(dw_ref); free(dy);
    printf("complex_block gate: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}