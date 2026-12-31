/*
 * Host parity for the float32 attention/DeltaNet math mirrors that the CUDA
 * kernels call (src/wubu_gpu_kernel_math.h *_f32), against the f64 reference
 * versions of the same helpers. Runs without nvcc or a GPU.
 */
#include <math.h>
#include <stdio.h>
#include <string.h>

#include "wubu_gpu_kernel_math.h"

static int g_fail = 0;

static double rand01(unsigned int *s)
{
    *s = *s * 1664525u + 1013904223u;
    return (double)((*s >> 8) & 0xffffu) / 65535.0;
}

static double rand_signed(unsigned int *s) { return 2.0 * rand01(s) - 1.0; }

static void check(const char *name, double err, double tol)
{
    printf("[attn-math] %-24s max_abs=%.3e tol=%.1e\n", name, err, tol);
    if (!(err <= tol)) {
        printf("[attn-math] FAIL %s\n", name);
        g_fail++;
    }
}

static void test_lift(unsigned int *st)
{
    enum { D = 8 };
    const double c = 0.7, tau = 0.25, bound = 0.998;
    double worst_f = 0.0, worst_b = 0.0, worst_dc = 0.0;
    for (int rep = 0; rep < 32; rep++) {
        double u[D], dp[D], p64[D], pf[D], du64[D], duf[D];
        double dc64 = 0.0, dcf = 0.0;
        float uf[D], dpf[D], pf32[D], du32[D], dc32 = 0.0f;
        for (size_t j = 0; j < D; j++) {
            u[j] = rand_signed(st) * 0.3;
            dp[j] = rand_signed(st);
            uf[j] = (float)u[j];
            dpf[j] = (float)dp[j];
        }
        wubu_kmath_attn_lift_fwd(c, tau, u, p64, D, bound);
        wubu_kmath_attn_lift_fwd_f32((float)c, (float)tau, uf, pf32, D,
                                     (float)bound);
        for (size_t j = 0; j < D; j++) pf[j] = (double)pf32[j];
        for (size_t j = 0; j < D; j++) {
            double e = fabs(pf[j] - p64[j]);
            if (e > worst_f) worst_f = e;
        }
        wubu_kmath_attn_lift_bwd(c, tau, u, dp, du64, &dc64, D);
        wubu_kmath_attn_lift_bwd_f32((float)c, (float)tau, uf, dpf, du32,
                                     &dc32, D);
        for (size_t j = 0; j < D; j++) {
            double e = fabs((double)du32[j] - du64[j]);
            if (e > worst_b) worst_b = e;
        }
        (void)dcf;
        double edc = fabs((double)dc32 - dc64);
        if (edc > worst_dc) worst_dc = edc;
    }
    check("lift-fwd f32 vs f64", worst_f, 1e-5);
    check("lift-bwd f32 vs f64", worst_b, 1e-4);
    check("lift-bwd dc f32 vs f64", worst_dc, 1e-3);
}

static void test_midpoint(unsigned int *st)
{
    enum { N = 4, D = 8 };
    const double c = 0.7, meps = 1e-12, bound = 0.998;
    double worst_f = 0.0, worst_b = 0.0, worst_dc = 0.0, worst_dw = 0.0;
    for (int rep = 0; rep < 32; rep++) {
        double pts_d[N][D], w_d[N], dm_d[D], dout64[N][D], dw64[N];
        double out64[D], dc64 = 0.0;
        const double *pts64[N];
        double *dpts64[N];
        float pts_f[N][D], w_f[N], dm_f[D], dout32[N][D], dw32[N];
        float out32[D], dc32 = 0.0f;
        const float *pts32[N];
        float *dpts32[N];
        for (int i = 0; i < N; i++) {
            for (size_t j = 0; j < D; j++) {
                pts_d[i][j] = rand_signed(st) * 0.2;
                pts_f[i][j] = (float)pts_d[i][j];
                dout64[i][j] = 0.0;
                dout32[i][j] = 0.0f;
            }
            w_d[i] = 0.2 + rand01(st);
            w_f[i] = (float)w_d[i];
            dw64[i] = 0.0;
            dw32[i] = 0.0f;
            pts64[i] = pts_d[i];
            dpts64[i] = dout64[i];
            pts32[i] = pts_f[i];
            dpts32[i] = dout32[i];
        }
        for (size_t j = 0; j < D; j++) {
            dm_d[j] = rand_signed(st);
            dm_f[j] = (float)dm_d[j];
        }
        wubu_kmath_attn_midpoint_fwd(c, pts64, w_d, N, out64, D, meps, bound);
        wubu_kmath_attn_midpoint_fwd_f32((float)c, pts32, w_f, N, out32, D,
                                         (float)meps, (float)bound);
        for (size_t j = 0; j < D; j++) {
            double e = fabs((double)out32[j] - out64[j]);
            if (e > worst_f) worst_f = e;
        }
        wubu_kmath_attn_midpoint_bwd(c, pts64, w_d, N, dm_d, dpts64, dw64,
                                     &dc64, D, meps);
        wubu_kmath_attn_midpoint_bwd_f32((float)c, pts32, w_f, N, dm_f,
                                         dpts32, dw32, &dc32, D,
                                         (float)meps);
        for (int i = 0; i < N; i++) {
            for (size_t j = 0; j < D; j++) {
                double e = fabs((double)dout32[i][j] - dout64[i][j]);
                if (e > worst_b) worst_b = e;
            }
            double e = fabs((double)dw32[i] - dw64[i]);
            if (e > worst_dw) worst_dw = e;
        }
        double edc = fabs((double)dc32 - dc64);
        if (edc > worst_dc) worst_dc = edc;
    }
    check("midpoint-fwd f32 vs f64", worst_f, 1e-5);
    check("midpoint-bwd f32 vs f64", worst_b, 1e-4);
    check("midpoint-dw f32 vs f64", worst_dw, 1e-4);
    check("midpoint-dc f32 vs f64", worst_dc, 1e-3);
}

static void test_geo_score(unsigned int *st)
{
    enum { D = 8 };
    const double c = 0.7, beta = 1.3, deps = 1e-9;
    double worst_f = 0.0, worst_q = 0.0, worst_k = 0.0, worst_dc = 0.0,
           worst_db = 0.0;
    for (int rep = 0; rep < 32; rep++) {
        double q[D], k[D], dq64[D], dk64[D], dc64 = 0.0, db64 = 0.0;
        float qf[D], kf[D], dq32[D], dk32[D], dc32 = 0.0f, db32 = 0.0f;
        for (size_t j = 0; j < D; j++) {
            q[j] = rand_signed(st) * 0.3;
            k[j] = rand_signed(st) * 0.3;
            qf[j] = (float)q[j];
            kf[j] = (float)k[j];
            dq64[j] = 0.0;
            dk64[j] = 0.0;
            dq32[j] = 0.0f;
            dk32[j] = 0.0f;
        }
        double ds = rand_signed(st);
        double s64 = wubu_kmath_attn_geo_score_fwd(c, beta, q, k, D, deps);
        float s32 = wubu_kmath_attn_geo_score_fwd_f32((float)c, (float)beta,
                                                      qf, kf, D, (float)deps);
        double e = fabs((double)s32 - s64);
        if (e > worst_f) worst_f = e;
        wubu_kmath_attn_geo_score_bwd(c, beta, q, k, D, ds, dq64, dk64,
                                      &dc64, &db64, deps);
        wubu_kmath_attn_geo_score_bwd_f32((float)c, (float)beta, qf, kf, D,
                                          (float)ds, dq32, dk32, &dc32,
                                          &db32, (float)deps);
        for (size_t j = 0; j < D; j++) {
            e = fabs((double)dq32[j] - dq64[j]);
            if (e > worst_q) worst_q = e;
            e = fabs((double)dk32[j] - dk64[j]);
            if (e > worst_k) worst_k = e;
        }
        e = fabs((double)dc32 - dc64);
        if (e > worst_dc) worst_dc = e;
        e = fabs((double)db32 - db64);
        if (e > worst_db) worst_db = e;
    }
    check("geo-score-fwd f32 vs f64", worst_f, 1e-5);
    check("geo-score-dq f32 vs f64", worst_q, 1e-4);
    check("geo-score-dk f32 vs f64", worst_k, 1e-4);
    check("geo-score-dc f32 vs f64", worst_dc, 1e-3);
    check("geo-score-dbeta f32 vs f64", worst_db, 1e-4);
}

static void test_delta_step(unsigned int *st)
{
    enum { R = 8 };
    double worst_dk = 0.0, worst_dq = 0.0, worst_dv = 0.0, worst_da = 0.0,
           worst_db = 0.0;
    for (int rep = 0; rep < 32; rep++) {
        double kr[R], qr[R], v[R], dout[R];
        double dkr64[R], dqr64[R], dv64[R], dkr32[R], dqr32[R], dv32[R];
        double sp64[R * R], sc64[R * R], sp32[R * R], sc32[R * R];
        float krf[R], qrf[R], vf[R], doutf[R], dkr32f[R], dqr32f[R], dv32f[R];
        double G64[64 * 64];
        float G32[64 * 64];
        for (size_t j = 0; j < R; j++) {
            kr[j] = rand_signed(st);
            qr[j] = rand_signed(st);
            v[j] = rand_signed(st);
            dout[j] = rand_signed(st);
            krf[j] = (float)kr[j];
            qrf[j] = (float)qr[j];
            vf[j] = (float)v[j];
            doutf[j] = (float)dout[j];
        }
        for (size_t j = 0; j < (size_t)(R * R); j++) {
            sp64[j] = rand_signed(st) * 0.3;
            sc64[j] = rand_signed(st) * 0.3;
            sp32[j] = sp64[j];
            sc32[j] = sc64[j];
        }
        float sp32f[R * R], sc32f[R * R];
        for (size_t j = 0; j < (size_t)(R * R); j++) {
            sp32f[j] = (float)sp32[j];
            sc32f[j] = (float)sc32[j];
        }
        double alpha = 0.7, beta = 0.4, dza64 = 0.0, dzb64 = 0.0;
        float alpha_f = (float)alpha, beta_f = (float)beta;
        float dza32 = 0.0f, dzb32 = 0.0f;
        memset(G64, 0, sizeof(G64));
        memset(G32, 0, sizeof(G32));
        wubu_kmath_delta_step_bwd(kr, qr, v, alpha, beta, sp32f, sc32f, dout,
                                  dkr64, dqr64, dv64, &dza64, &dzb64, G64,
                                  R, 1e-6);
        wubu_kmath_delta_step_bwd_f32(krf, qrf, vf, alpha_f, beta_f, sp32f,
                                      sc32f, doutf, dkr32f, dqr32f, dv32f,
                                      &dza32, &dzb32, G32, R, 1e-6f);
        for (size_t j = 0; j < R; j++) {
            double e = fabs((double)dkr32f[j] - dkr64[j]);
            if (e > worst_dk) worst_dk = e;
            e = fabs((double)dqr32f[j] - dqr64[j]);
            if (e > worst_dq) worst_dq = e;
            e = fabs((double)dv32f[j] - dv64[j]);
            if (e > worst_dv) worst_dv = e;
        }
        double e = fabs((double)dza32 - dza64);
        if (e > worst_da) worst_da = e;
        e = fabs((double)dzb32 - dzb64);
        if (e > worst_db) worst_db = e;
    }
    check("delta-dk f32 vs f64", worst_dk, 1e-4);
    check("delta-dq f32 vs f64", worst_dq, 1e-4);
    check("delta-dv f32 vs f64", worst_dv, 1e-4);
    check("delta-dza f32 vs f64", worst_da, 1e-3);
    check("delta-dzb f32 vs f64", worst_db, 1e-3);
}

int main(void)
{
    unsigned int st = 20261231u;
    test_lift(&st);
    test_midpoint(&st);
    test_geo_score(&st);
    test_delta_step(&st);
    if (g_fail == 0) {
        printf("test_wubu_gpu_attn_math_host: ALL PASS\n");
        return 0;
    }
    printf("test_wubu_gpu_attn_math_host: %d FAIL\n", g_fail);
    return 1;
}
