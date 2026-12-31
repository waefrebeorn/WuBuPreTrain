#include "wubu_model.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, fmt, ...) do { \
    if (cond) { g_pass++; } \
    else { g_fail++; fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); } \
} while (0)

static double rand_signed(unsigned *state)
{
    *state = (*state) * 1664525u + 1013904223u;
    return ((double)((*state >> 8) & 0xFFFFu) / 32768.0) - 1.0;
}

static double norm_loss(const float *x, const float *w, const float *dy,
                        size_t T, size_t D, double c, double qmax)
{
    float *y = (float *)malloc(T * D * sizeof(float));
    double L = 0.0;
    wubu_hyp_rmsnorm_fwd_f32(x, w, y, NULL, T, D, c, qmax);
    for (size_t i = 0; i < T * D; i++) L += (double)y[i] * (double)dy[i];
    free(y);
    return L;
}

static void test_hyp_rmsnorm_grad(void)
{
    enum { T = 3, D = 8 };
    unsigned st = 12345u;
    float x[T * D], w[D], dy[T * D], dx[T * D], y[T * D], y_euc[T * D];
    double dw[D], dc_acc = 0.0, dc_ref = 0.0;
    for (size_t i = 0; i < (size_t)(T * D); i++) {
        x[i] = (float)(0.7 * rand_signed(&st));
        dy[i] = (float)rand_signed(&st);
    }
    for (size_t j = 0; j < (size_t)D; j++) w[j] = (float)(0.8 + 0.2 * rand_signed(&st));
    memset(dx, 0, sizeof(dx));
    memset(dw, 0, sizeof(dw));

    const double c = 0.35, qmax = 0.95;
    wubu_hyp_rmsnorm_bwd_f32(x, w, dy, dx, dw, T, D, c, qmax, &dc_acc);

    const double h = 1e-3;
    double max_dx_err = 0.0;
    for (size_t i = 0; i < (size_t)(T * D); i++) {
        float xp[T * D], xm[T * D];
        memcpy(xp, x, sizeof(x)); memcpy(xm, x, sizeof(x));
        xp[i] += (float)h; xm[i] -= (float)h;
        double g = (norm_loss(xp, w, dy, T, D, c, qmax) -
                    norm_loss(xm, w, dy, T, D, c, qmax)) / (2.0 * h);
        double err = fabs(g - (double)dx[i]);
        if (err > max_dx_err) max_dx_err = err;
    }
    CHECK(max_dx_err < 4e-4, "hyp rmsnorm dx fd err %.3e", max_dx_err);

    double max_dw_err = 0.0;
    for (size_t j = 0; j < (size_t)D; j++) {
        float wp[D], wm[D];
        memcpy(wp, w, sizeof(w)); memcpy(wm, w, sizeof(w));
        wp[j] += (float)h; wm[j] -= (float)h;
        float yp[T * D], ym[T * D];
        wubu_hyp_rmsnorm_fwd_f32(x, wp, yp, NULL, T, D, c, qmax);
        wubu_hyp_rmsnorm_fwd_f32(x, wm, ym, NULL, T, D, c, qmax);
        double g = 0.0;
        for (size_t i = 0; i < (size_t)(T * D); i++) g += (double)(yp[i] - ym[i]) * (double)dy[i];
        g /= (2.0 * h);
        double err = fabs(g - dw[j]);
        if (err > max_dw_err) max_dw_err = err;
    }
    CHECK(max_dw_err < 4e-4, "hyp rmsnorm dw fd err %.3e", max_dw_err);

    dc_ref = (norm_loss(x, w, dy, T, D, c + h, qmax) -
              norm_loss(x, w, dy, T, D, c - h, qmax)) / (2.0 * h);
    CHECK(fabs(dc_acc - dc_ref) < 4e-4, "hyp rmsnorm dc fd err %.3e (acc=%.6f ref=%.6f)",
          fabs(dc_acc - dc_ref), dc_acc, dc_ref);

    /* c = 0 must collapse to exact Euclidean RMSNorm. */
    wubu_rmsnorm_fwd_f32(x, w, y_euc, NULL, T, D);
    wubu_hyp_rmsnorm_fwd_f32(x, w, y, NULL, T, D, 0.0, qmax);
    double max_euc = 0.0;
    for (size_t i = 0; i < (size_t)(T * D); i++) {
        double d = fabs((double)y[i] - (double)y_euc[i]);
        if (d > max_euc) max_euc = d;
    }
    CHECK(max_euc < 1e-5, "hyp rmsnorm c=0 != euclidean rmsnorm (%.3e)", max_euc);

    /* Conformal scale must be bounded for extremes of c and x. */
    for (size_t i = 0; i < (size_t)(T * D); i++) x[i] = (i & 1u) ? 50.0f : -50.0f;
    wubu_hyp_rmsnorm_fwd_f32(x, w, y, NULL, T, D, 5.0, qmax);
    int finite = 1;
    for (size_t i = 0; i < (size_t)(T * D); i++) if (!isfinite(y[i])) finite = 0;
    CHECK(finite, "hyp rmsnorm produced non-finite output at large radius");

    free(NULL);
}

static double rope_loss(const float *u_in, const float *dy,
                        size_t T, size_t H, size_t DH, double c, double qmax)
{
    float *u = (float *)malloc(T * H * DH * sizeof(float));
    memcpy(u, u_in, T * H * DH * sizeof(float));
    wubu_hyp_rope_fwd_f32(u, T, H, DH, 0u, 10000.0f, 1.0f, c, qmax, 0);
    double L = 0.0;
    for (size_t i = 0; i < T * H * DH; i++) L += (double)u[i] * (double)dy[i];
    free(u);
    return L;
}

static void test_hyp_rope_grad(void)
{
    enum { T = 3, H = 2, DH = 4 };
    const size_t n = (size_t)T * H * DH;
    unsigned st = 9876u;
    float u0[3 * 2 * 4], u_inv[3 * 2 * 4], du[3 * 2 * 4], dy[3 * 2 * 4];
    for (size_t i = 0; i < n; i++) {
        u0[i] = (float)(0.6 * rand_signed(&st));
        dy[i] = (float)rand_signed(&st);
    }
    const double c = 0.4, qmax = 0.95;

    memcpy(u_inv, u0, n * sizeof(float));
    wubu_hyp_rope_fwd_f32(u_inv, T, H, DH, 0u, 10000.0f, 1.0f, c, qmax, 0);
    wubu_hyp_rope_fwd_f32(u_inv, T, H, DH, 0u, 10000.0f, 1.0f, c, qmax, 1);
    double max_inv = 0.0;
    for (size_t i = 0; i < n; i++) {
        double d = fabs((double)u_inv[i] - (double)u0[i]);
        if (d > max_inv) max_inv = d;
    }
    CHECK(max_inv < 1e-5, "hyp rope inverse round-trip err %.3e", max_inv);

    float u_rot[3 * 2 * 4];
    memcpy(u_rot, u0, n * sizeof(float));
    wubu_hyp_rope_fwd_f32(u_rot, T, H, DH, 0u, 10000.0f, 1.0f, c, qmax, 0);
    memcpy(du, dy, n * sizeof(float));
    wubu_hyp_rope_bwd_f32(u_rot, du, T, H, DH, 0u, 10000.0f, 1.0f, c, qmax);

    const double h = 1e-3;
    double max_err = 0.0;
    for (size_t i = 0; i < n; i++) {
        float up[3 * 2 * 4], um[3 * 2 * 4];
        memcpy(up, u0, n * sizeof(float)); memcpy(um, u0, n * sizeof(float));
        up[i] += (float)h; um[i] -= (float)h;
        double g = (rope_loss(up, dy, T, H, DH, c, qmax) -
                    rope_loss(um, dy, T, H, DH, c, qmax)) / (2.0 * h);
        double err = fabs(g - (double)du[i]);
        if (err > max_err) max_err = err;
    }
    CHECK(max_err < 4e-4, "hyp rope du fd err %.3e", max_err);

    /* c = 0 -> unit-frequency rotation of the first pair at pos 0 is identity. */
    float z[2] = {1.0f, 0.5f};
    wubu_hyp_rope_fwd_f32(z, 1u, 1u, 2u, 0u, 10000.0f, 1.0f, 0.0, qmax, 0);
    CHECK(fabs(z[0] - 1.0f) < 1e-6f && fabs(z[1] - 0.5f) < 1e-6f,
          "hyp rope c=0 pos0 not identity (%.6f, %.6f)", z[0], z[1]);
}

static void test_model_wiring_and_ckpt(void)
{
    WuBuConfig cfg = wubu_preset(WUBU_SCALE_TINY);
    cfg.ctx_len = 16u;
    cfg.hyp_rmsnorm = 1u;
    cfg.hyp_rope = 1u;
    WuBuModel m;
    memset(&m, 0, sizeof(m));
    int rc = wubu_init(&m, &cfg, 42u);
    CHECK(rc == 0, "wubu_init with hyp flags failed rc=%d", rc);
    if (rc != 0) return;

    const size_t T = 16;
    uint8_t toks[16];
    for (size_t i = 0; i < T; i++) toks[i] = (uint8_t)(i * 7u + 3u);
    double *grad = (double *)calloc(m.n_params, sizeof(double));
    double max_bn2 = 0.0;
    double loss = wubu_seq_forward_backward(&m, toks, T, grad, &max_bn2);
    CHECK(isfinite(loss) && loss > 0.0, "hyp model loss not finite: %f", loss);
    int grad_finite = 1, grad_nonzero = 0;
    for (size_t i = 0; i < m.n_params; i++) {
        if (!isfinite(grad[i])) grad_finite = 0;
        if (fabs(grad[i]) > 1e-12) grad_nonzero = 1;
    }
    CHECK(grad_finite && grad_nonzero, "hyp model gradients not finite/nonzero");
    CHECK(max_bn2 < 0.95, "hyp model max_bn2 %.4f exceeded 0.95", max_bn2);

    const char *path = "/tmp/wubu_hyp_geom_test.wubu";
    remove(path);
    CHECK(wubu_save(&m, path, false) == 0, "wubu_save failed");
    WuBuModel loaded;
    memset(&loaded, 0, sizeof(loaded));
    CHECK(wubu_load(&loaded, path) == 0, "wubu_load failed");
    CHECK(loaded.cfg.hyp_rmsnorm == 1u && loaded.cfg.hyp_rope == 1u,
          "checkpoint did not preserve hyp flags (%u,%u)",
          loaded.cfg.hyp_rmsnorm, loaded.cfg.hyp_rope);
    remove(path);

    wubu_free(&loaded);
    wubu_free(&m);
    free(grad);
}

int main(void)
{
    test_hyp_rmsnorm_grad();
    test_hyp_rope_grad();
    test_model_wiring_and_ckpt();
    printf("hyp_geom tests: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
