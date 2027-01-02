/*
 * test_wubu_space.c -- Deterministic numeric regression tests for src/wubu_space.c.
 * Pure C11 (-O2 -Wall -Wextra -Werror).
 *
 * Covers three confirmed weaknesses fixed in this lane:
 *   1. Curvature reparameterization inverse roundtrip at extreme alpha
 *      (wubu_raw_from_curvature used to clamp at 1e-6, capping inverse alpha
 *      at ~ -13.8 and returning 54% relative error at alpha = -30).
 *   2. SPD inverse square root (wubu_matrix_inv_sqrt_sym) used to run the
 *      naive scaled Newton-Schulz iteration, which is numerically unstable for
 *      ill-conditioned SPD matrices: ||A Y^2 - I||_inf = 0.25 at cond=1e4,
 *      overflow/NaN by 28 iterations. Replaced by a Jacobi eigendecomposition.
 *   3. wubu_exp_map_zero_bounded tiny-curvature branch returned elementwise
 *      tanh(v) instead of v when sqrt(c) < 1e-12.
 */
#include "wubu_space.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, fmt, ...)                                                  \
    do {                                                                       \
        if (cond) {                                                            \
            g_pass++;                                                          \
        } else {                                                               \
            g_fail++;                                                          \
            fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__,     \
                    ##__VA_ARGS__);                                            \
        }                                                                      \
    } while (0)

static double max_abs_diff(const double *a, const double *b, size_t n)
{
    double m = 0.0;
    for (size_t i = 0; i < n; i++) {
        double e = fabs(a[i] - b[i]);
        if (!isfinite(e)) return INFINITY;
        if (e > m) m = e;
    }
    return m;
}

static void test_curvature_roundtrip(void)
{
    printf("[1] curvature reparameterization roundtrip\n");

    double max_rel_c0 = 0.0;
    for (int i = 0; i < 1000; i++) {
        /* Default configured alpha range (wubu_space_config_default): raw
         * alpha is clamped to [-60, 60] by the config-driven reparameterization. */
        double alpha = -60.0 + 120.0 * ((double)i / 999.0);
        double c = wubu_curvature_from_raw(alpha, 0.0);
        double back = wubu_raw_from_curvature(c, 0.0);
        double denom = fabs(alpha) > 1.0 ? fabs(alpha) : 1.0;
        double rel = fabs(back - alpha) / denom;
        if (rel > max_rel_c0) max_rel_c0 = rel;
    }
    printf("    c_min=0  alpha in [-60,60] max roundtrip rel err = %.3e\n", max_rel_c0);
    CHECK(max_rel_c0 < 1e-12, "curvature roundtrip (c_min=0) max rel err %.3e < 1e-12", max_rel_c0);

    /* Out-of-range raw alpha is clamped rather than producing extreme curvature. */
    double c_hi = wubu_curvature_from_raw(300.0, 0.0);
    double c_edge = wubu_curvature_from_raw(60.0, 0.0);
    CHECK(fabs(c_hi - c_edge) <= 1e-12, "out-of-range alpha clamped to configured max");

    /* Realistic c_min=0.05 (the model default): subtraction rounding bounds
     * the recoverable range to alpha >= ~ -8. */
    double max_rel_cmin = 0.0;
    for (int i = 0; i < 200; i++) {
        double alpha = -8.0 + 48.0 * ((double)i / 199.0);
        double c = wubu_curvature_from_raw(alpha, 0.05);
        double back = wubu_raw_from_curvature(c, 0.05);
        double denom = fabs(alpha) > 1.0 ? fabs(alpha) : 1.0;
        double rel = fabs(back - alpha) / denom;
        if (rel > max_rel_cmin) max_rel_cmin = rel;
    }
    printf("    c_min=0.05 alpha in [-8,40]  max roundtrip rel err = %.3e\n", max_rel_cmin);
    CHECK(max_rel_cmin < 1e-12, "curvature roundtrip (c_min=0.05) max rel err %.3e < 1e-12", max_rel_cmin);

    /* Derivative oracle: wubu_curvature_d_raw vs central FD. */
    const double alphas[7] = { -25.0, -10.0, -1.0, 0.0, 1.0, 10.0, 25.0 };
    double max_deriv_err = 0.0;
    for (int i = 0; i < 7; i++) {
        double a = alphas[i];
        double h = 1e-6 * (fabs(a) > 1.0 ? fabs(a) : 1.0);
        double fd = (wubu_curvature_from_raw(a + h, 0.0) -
                     wubu_curvature_from_raw(a - h, 0.0)) / (2.0 * h);
        double ana = wubu_curvature_d_raw(a);
        double rel = fabs(fd - ana) / (fabs(ana) > 1e-12 ? fabs(ana) : 1.0);
        if (rel > max_deriv_err) max_deriv_err = rel;
    }
    printf("    curvature derivative max FD rel err = %.3e\n", max_deriv_err);
    CHECK(max_deriv_err < 1e-5, "curvature_d_raw FD rel err %.3e < 1e-5", max_deriv_err);
}

static void test_bounded_expmap_tiny_c(void)
{
    printf("[2] bounded origin exp-map at tiny curvature\n");
    const double c = 1e-26; /* sqrt(c) = 1e-13 < 1e-12 */
    const double v[4] = { 0.3, -0.7, 1.1, 0.2 };
    double out[4] = { 0.0, 0.0, 0.0, 0.0 };
    wubu_exp_map_zero_bounded(c, v, out, 4u);
    double err = max_abs_diff(out, v, 4u);
    printf("    |exp_0^c(v) - v| at c=1e-26 = %.3e\n", err);
    CHECK(err < 1e-12, "tiny-c bounded expmap identity err %.3e < 1e-12", err);

    /* Moderate curvature: clamped map stays inside the ball and agrees with
     * the unbounded map whenever the result is already interior. */
    const double c2 = 0.8;
    const double v2[5] = { 0.10, -0.15, 0.05, 0.12, -0.03 };
    double o2[5], ref[5];
    wubu_exp_map_zero_bounded(c2, v2, o2, 5u);
    wubu_exp_map_zero(c2, v2, ref, 5u);
    double d2 = max_abs_diff(o2, ref, 5u);
    CHECK(wubu_ball_contains(c2, o2, 5u) && d2 < 1e-12,
          "moderate-c bounded expmap parity err %.3e < 1e-12", d2);

    const double big[5] = { 3.0, -2.0, 1.5, 4.0, -1.0 };
    double ob[5];
    wubu_exp_map_zero_bounded(c2, big, ob, 5u);
    CHECK(wubu_ball_contains(c2, ob, 5u) &&
          c2 * wubu_vec_norm_sq(ob, 5u) <= 1.0,
          "bounded expmap stays inside Poincare ball");
}

/* Deterministic orthogonal Q via Cayley, then A = Q diag(lambda) Q^T. */
static void build_spd(double *A, size_t d, double cond)
{
    double P[256], Q[256];
    for (size_t i = 0; i < d * d; i++) P[i] = 0.3 * sin((double)(i * 7u + 3u));
    wubu_cayley_so_forward(P, Q, d);
    for (size_t i = 0; i < d; i++) {
        for (size_t j = 0; j < d; j++) {
            double s = 0.0;
            for (size_t k = 0; k < d; k++) {
                double lam = (k == 0u) ? 1.0 : pow(cond, -(double)k / (double)(d - 1u));
                s += Q[i * d + k] * lam * Q[j * d + k];
            }
            A[i * d + j] = s;
        }
    }
}

static double inv_sqrt_residual(const double *A, const double *Y, size_t d)
{
    double Y2[256], worst = 0.0;
    for (size_t i = 0; i < d; i++) {
        for (size_t j = 0; j < d; j++) {
            double s = 0.0;
            for (size_t k = 0; k < d; k++) s += Y[i * d + k] * Y[k * d + j];
            Y2[i * d + j] = s;
        }
    }
    for (size_t i = 0; i < d; i++) {
        for (size_t j = 0; j < d; j++) {
            double s = 0.0;
            for (size_t k = 0; k < d; k++) s += A[i * d + k] * Y2[k * d + j];
            double err = fabs(s - ((i == j) ? 1.0 : 0.0));
            if (!isfinite(err)) return INFINITY;
            if (err > worst) worst = err;
        }
    }
    return worst;
}

static void test_inv_sqrt_spd(void)
{
    printf("[3] SPD inverse square root & Jacobi eigensolver\n");
    const size_t dims[3] = { 4u, 8u, 16u };
    const double conds[4] = { 1e2, 1e4, 1e6, 1e8 };

    double max_res = 0.0;
    double max_eig_res = 0.0;
    double max_ortho = 0.0;
    int all_ok = 1;

    for (int di = 0; di < 3; di++) {
        size_t d = dims[di];
        for (int ci = 0; ci < 4; ci++) {
            double A[256], Y[256], V[256], w[16];
            build_spd(A, d, conds[ci]);

            int rc = wubu_matrix_inv_sqrt_sym(A, Y, d, 0);
            if (rc != 0) { all_ok = 0; continue; }
            double res = inv_sqrt_residual(A, Y, d);
            if (!(res < 1e-8)) all_ok = 0;
            if (res > max_res) max_res = res;

            double sym_err = 0.0;
            for (size_t i = 0; i < d; i++)
                for (size_t j = 0; j < d; j++) {
                    double e = fabs(Y[i * d + j] - Y[j * d + i]);
                    if (e > sym_err) sym_err = e;
                }
            if (!(sym_err < 1e-10)) all_ok = 0;

            int jrc = wubu_jacobi_eigh_sym(A, V, w, d);
            if (jrc != 0) { all_ok = 0; continue; }
            double eig_res = 0.0, ortho = 0.0;
            for (size_t i = 0; i < d; i++) {
                for (size_t j = 0; j < d; j++) {
                    double s = 0.0;
                    for (size_t k = 0; k < d; k++) s += A[i * d + k] * V[k * d + j];
                    double e = fabs(s - V[i * d + j] * w[j]);
                    if (e > eig_res) eig_res = e;
                    double o = 0.0;
                    for (size_t k = 0; k < d; k++) o += V[k * d + i] * V[k * d + j];
                    double oe = fabs(o - ((i == j) ? 1.0 : 0.0));
                    if (oe > ortho) ortho = oe;
                }
            }
            if (!(eig_res < 1e-9) || !(ortho < 1e-9)) all_ok = 0;
            if (eig_res > max_eig_res) max_eig_res = eig_res;
            if (ortho > max_ortho) max_ortho = ortho;
        }
    }
    printf("    max ||A Y^2 - I||_inf = %.3e (d<=16, cond<=1e8)\n", max_res);
    printf("    max Jacobi eig residual = %.3e, max orthogonality err = %.3e\n",
           max_eig_res, max_ortho);
    CHECK(all_ok && max_res < 1e-8,
          "SPD inv-sqrt residual %.3e < 1e-8 across cond<=1e8", max_res);
    CHECK(max_eig_res < 1e-9 && max_ortho < 1e-9,
          "Jacobi eigh residual %.3e ortho %.3e < 1e-9", max_eig_res, max_ortho);

    /* Non-SPD must be rejected with -3 instead of returning NaNs. */
    double bad[4] = { 1.0, 0.0, 0.0, -1.0 };
    double bad_out[4];
    int brc = wubu_matrix_inv_sqrt_sym(bad, bad_out, 2u, 0);
    CHECK(brc == -3, "non-SPD matrix rejected with -3 (got %d)", brc);
}

static void test_curvature_transport(void)
{
    printf("[4] layer-to-layer curvature transport\n");

    const double c1 = 0.10, c2 = 0.17;
    const size_t dims[2] = {8u, 64u};
    double max_roundtrip = 0.0, max_iso = 0.0;
    for (size_t di = 0u; di < 2u; di++) {
        const size_t d = dims[di];
        double x[64], y[64], z[64];
        for (int pass = 0; pass < 5; pass++) {
            double n2 = 0.0;
            for (size_t i = 0u; i < d; i++) {
                x[i] = cos(0.37 * (double)(i + 1u) + 0.91 * (double)pass);
                n2 += x[i] * x[i];
            }
            double target = (0.15 + 0.12 * (double)pass) / sqrt(c1);
            double s = target / sqrt(n2);
            for (size_t i = 0u; i < d; i++) x[i] *= s;

            int rc1 = wubu_curvature_transport_fwd(c1, c2, x, y, 1.0 - 1e-3, d);
            int rc2 = wubu_curvature_transport_fwd(c2, c1, y, z, 1.0 - 1e-3, d);
            CHECK(rc1 == 0 && rc2 == 0, "transport rc %d/%d", rc1, rc2);
            double rt = max_abs_diff(x, z, d);
            if (rt > max_roundtrip) max_roundtrip = rt;

            double ratio = sqrt(c1 / c2);
            double iso = 0.0;
            for (size_t i = 0u; i < d; i++) {
                double e = fabs(y[i] - ratio * x[i]);
                if (e > iso) iso = e;
            }
            if (iso > max_iso) max_iso = iso;
        }
    }
    printf("    transport+inverse max abs err = %.3e (d=8,64)\n", max_roundtrip);
    printf("    isometry ||T(x) - sqrt(c1/c2) x||_inf = %.3e\n", max_iso);
    CHECK(max_roundtrip < 1e-12, "transport+inverse roundtrip %.3e < 1e-12", max_roundtrip);
    CHECK(max_iso < 1e-12, "transport is exact isometry %.3e < 1e-12", max_iso);

    /* Norm guard: a near-boundary source point must be clamped inside the
     * target ball's configured radius. */
    {
        const size_t d = 16u;
        double x[16], y[16];
        double n2 = 0.0;
        for (size_t i = 0u; i < d; i++) { x[i] = 1.0 + 0.1 * (double)i; n2 += x[i] * x[i]; }
        double s = (0.999 / sqrt(c1)) / sqrt(n2);
        for (size_t i = 0u; i < d; i++) x[i] *= s;
        double lim = 0.5;
        int rc = wubu_curvature_transport_fwd(c1, c2, x, y, lim, d);
        double bn2 = 0.0;
        for (size_t i = 0u; i < d; i++) bn2 += y[i] * y[i];
        bn2 *= c2;
        printf("    guarded target c*bn2 = %.6f (limit %.3f, rc=%d)\n", bn2, lim, rc);
        CHECK(rc == 0 && bn2 <= lim + 1e-12, "norm guard enforces %.3f <= %.3f", bn2, lim);

        /* Differentiate through the active guard (radial clamp Jacobian). */
        double dy[16], dx[16], dcf = 0.0, dct = 0.0;
        for (size_t i = 0u; i < d; i++) dy[i] = 0.2 * sin(0.3 * (double)(i + 1u)) + 0.01;
        rc = wubu_curvature_transport_bwd(c1, c2, x, dy, dx, &dcf, &dct, lim, d);
        double eps = 1e-6, max_gerr = 0.0;
        for (size_t i = 0u; i < d; i++) {
            double xp[16], xm[16], yp[16], ym[16];
            memcpy(xp, x, d * sizeof(double));
            memcpy(xm, x, d * sizeof(double));
            xp[i] += eps; xm[i] -= eps;
            wubu_curvature_transport_fwd(c1, c2, xp, yp, lim, d);
            wubu_curvature_transport_fwd(c1, c2, xm, ym, lim, d);
            double num = 0.0;
            for (size_t j = 0u; j < d; j++) num += dy[j] * (yp[j] - ym[j]);
            num /= (2.0 * eps);
            double e = fabs(num - dx[i]);
            if (e > max_gerr) max_gerr = e;
        }
        double yp[16], ym[16], num_c1 = 0.0, num_c2 = 0.0;
        wubu_curvature_transport_fwd(c1 + eps, c2, x, yp, lim, d);
        wubu_curvature_transport_fwd(c1 - eps, c2, x, ym, lim, d);
        for (size_t j = 0u; j < d; j++) num_c1 += dy[j] * (yp[j] - ym[j]);
        wubu_curvature_transport_fwd(c1, c2 + eps, x, yp, lim, d);
        wubu_curvature_transport_fwd(c1, c2 - eps, x, ym, lim, d);
        for (size_t j = 0u; j < d; j++) num_c2 += dy[j] * (yp[j] - ym[j]);
        num_c1 /= (2.0 * eps);
        num_c2 /= (2.0 * eps);
        printf("    guarded bwd FD max err dx=%.3e dc_from=%.3e dc_to=%.3e\n",
               max_gerr, fabs(num_c1 - dcf), fabs(num_c2 - dct));
        CHECK(max_gerr < 1e-5 && fabs(num_c1 - dcf) < 1e-4 && fabs(num_c2 - dct) < 1e-4,
              "guarded transport bwd FD dx=%.3e dc=%.3e/%.3e", max_gerr,
              fabs(num_c1 - dcf), fabs(num_c2 - dct));
    }

    /* Documented default: max_bn2 <= 0 uses 1 - 1e-6 (not a disabled guard). */
    {
        const size_t d = 16u;
        double x[16], y[16];
        double n2 = 0.0;
        for (size_t i = 0u; i < d; i++) { x[i] = 0.4 + 0.07 * (double)i; n2 += x[i] * x[i]; }
        double s = sqrt((1.0 - 5e-7) / (c1 * n2));
        for (size_t i = 0u; i < d; i++) x[i] *= s;
        int rc = wubu_curvature_transport_fwd(c1, c2, x, y, 0.0, d);
        double bn2 = 0.0;
        for (size_t i = 0u; i < d; i++) bn2 += y[i] * y[i];
        bn2 *= c2;
        printf("    default guard max_bn2=0: c*bn2 = %.9f (<= %.9f)\n", bn2, 1.0 - 1e-6);
        CHECK(rc == 0 && bn2 <= (1.0 - 1e-6) + 1e-12,
              "default guard (max_bn2=0) enforces c*bn2=%.9f <= 1-1e-6", bn2);
    }

    /* Out-of-ball source streams (all-on residual streams exceed the ball) are
     * compacted to the source boundary before the log map, and the backward
     * must differentiate that compaction exactly. */
    {
        const size_t d = 16u;
        double x[16], y[16], dy[16], dx[16];
        double n2 = 0.0;
        for (size_t i = 0u; i < d; i++) { x[i] = 1.0 + 0.2 * (double)i; n2 += x[i] * x[i]; }
        double s = sqrt((20.0 / c1) / n2);
        for (size_t i = 0u; i < d; i++) x[i] *= s;
        double lim = 1.0 - 1e-3;
        int rc = wubu_curvature_transport_fwd(c1, c2, x, y, lim, d);
        double bn2 = 0.0;
        for (size_t i = 0u; i < d; i++) bn2 += y[i] * y[i];
        bn2 *= c2;
        CHECK(rc == 0 && bn2 <= lim + 1e-12,
              "out-of-ball source compacted (c*bn2=%.6f <= %.3f, rc=%d)", bn2, lim, rc);
        for (size_t i = 0u; i < d; i++) dy[i] = 0.2 * cos(0.31 * (double)(i + 1u)) - 0.05;
        double dcf2 = 0.0, dct2 = 0.0;
        rc = wubu_curvature_transport_bwd(c1, c2, x, dy, dx, &dcf2, &dct2, lim, d);
        CHECK(rc == 0, "out-of-ball transport bwd rc=%d", rc);
        double eps = 1e-5, max_err = 0.0;
        for (size_t i = 0u; i < d; i++) {
            double xp[16], xm[16], yp[16], ym[16];
            memcpy(xp, x, d * sizeof(double));
            memcpy(xm, x, d * sizeof(double));
            xp[i] += eps; xm[i] -= eps;
            wubu_curvature_transport_fwd(c1, c2, xp, yp, lim, d);
            wubu_curvature_transport_fwd(c1, c2, xm, ym, lim, d);
            double num = 0.0;
            for (size_t j = 0u; j < d; j++) num += dy[j] * (yp[j] - ym[j]);
            num /= (2.0 * eps);
            double e = fabs(num - dx[i]);
            if (e > max_err) max_err = e;
        }
        double yp[16], ym[16], num_c1 = 0.0, num_c2 = 0.0;
        wubu_curvature_transport_fwd(c1 + eps, c2, x, yp, lim, d);
        wubu_curvature_transport_fwd(c1 - eps, c2, x, ym, lim, d);
        for (size_t j = 0u; j < d; j++) num_c1 += dy[j] * (yp[j] - ym[j]);
        wubu_curvature_transport_fwd(c1, c2 + eps, x, yp, lim, d);
        wubu_curvature_transport_fwd(c1, c2 - eps, x, ym, lim, d);
        for (size_t j = 0u; j < d; j++) num_c2 += dy[j] * (yp[j] - ym[j]);
        num_c1 /= (2.0 * eps);
        num_c2 /= (2.0 * eps);
        printf("    out-of-ball transport bwd FD max err dx=%.3e dc_from=%.3e dc_to=%.3e\n",
               max_err, fabs(num_c1 - dcf2), fabs(num_c2 - dct2));
        CHECK(max_err < 1e-5 && fabs(num_c1 - dcf2) < 1e-4 && fabs(num_c2 - dct2) < 1e-4,
              "out-of-ball transport bwd FD dx=%.3e dc=%.3e/%.3e", max_err,
              fabs(num_c1 - dcf2), fabs(num_c2 - dct2));
    }

    /* Analytical backward vs central finite differences for x, c_from, c_to. */
    {
        const size_t d = 6u;
        double x[6], dy[6];
        for (size_t i = 0u; i < d; i++) {
            x[i] = 0.05 * (double)(i + 1u) - 0.11;
            dy[i] = 0.3 * cos(0.7 * (double)i);
        }
        double dx[6], dcf = 0.0, dct = 0.0;
        int rc = wubu_curvature_transport_bwd(c1, c2, x, dy, dx, &dcf, &dct,
                                              1.0 - 1e-3, d);
        CHECK(rc == 0, "transport bwd rc=%d", rc);
        double eps = 1e-6, max_err = 0.0;
        for (size_t i = 0u; i < d; i++) {
            double xp[6], xm[6], yp[6], ym[6];
            memcpy(xp, x, d * sizeof(double));
            memcpy(xm, x, d * sizeof(double));
            xp[i] += eps; xm[i] -= eps;
            wubu_curvature_transport_fwd(c1, c2, xp, yp, 1.0 - 1e-3, d);
            wubu_curvature_transport_fwd(c1, c2, xm, ym, 1.0 - 1e-3, d);
            double num = 0.0;
            for (size_t j = 0u; j < d; j++) num += dy[j] * (yp[j] - ym[j]);
            num /= (2.0 * eps);
            double e = fabs(num - dx[i]);
            if (e > max_err) max_err = e;
        }
        double yp[6], ym[6];
        wubu_curvature_transport_fwd(c1 + eps, c2, x, yp, 1.0 - 1e-3, d);
        wubu_curvature_transport_fwd(c1 - eps, c2, x, ym, 1.0 - 1e-3, d);
        double num_c1 = 0.0, num_c2 = 0.0;
        for (size_t j = 0u; j < d; j++) num_c1 += dy[j] * (yp[j] - ym[j]);
        wubu_curvature_transport_fwd(c1, c2 + eps, x, yp, 1.0 - 1e-3, d);
        wubu_curvature_transport_fwd(c1, c2 - eps, x, ym, 1.0 - 1e-3, d);
        for (size_t j = 0u; j < d; j++) num_c2 += dy[j] * (yp[j] - ym[j]);
        num_c1 /= (2.0 * eps);
        num_c2 /= (2.0 * eps);
        double ec1 = fabs(num_c1 - dcf), ec2 = fabs(num_c2 - dct);
        printf("    transport bwd FD max err dx=%.3e dc_from=%.3e dc_to=%.3e\n",
               max_err, ec1, ec2);
        CHECK(max_err < 1e-6, "transport dx FD err %.3e < 1e-6", max_err);
        CHECK(ec1 < 1e-5, "transport dc_from FD err %.3e < 1e-5", ec1);
        CHECK(ec2 < 1e-5, "transport dc_to FD err %.3e < 1e-5", ec2);
    }
}

static void test_einstein_midpoint_curvature(void)
{
    printf("[5] Einstein midpoint backward: head, weight, and curvature gradients\n");
    const double c = 0.4;
    const size_t H = 4u, DH = 4u;
    double heads[16] = {
        0.10, -0.20,  0.15,  0.05,
       -0.20,  0.10,  0.05, -0.15,
        0.25,  0.05, -0.10,  0.20,
       -0.10, -0.15,  0.20,  0.10
    };
    double w[4] = { 0.2, 0.3, 0.15, 0.35 };
    double d_out[4] = { 0.5, -0.3, 0.8, -0.2 };
    double out[4], dh[16] = {0}, dw[4] = {0}, dc_an = 0.0;
    wubu_einstein_midpoint_heads(c, heads, w, H, DH, out);
    wubu_einstein_midpoint_heads_bwd(c, heads, w, d_out, H, DH, dh, dw, &dc_an);
    const double eps = 1e-6;
    double max_eh = 0.0, max_ew = 0.0;
    for (size_t i = 0u; i < 16u; i++) {
        double hp[16], hm[16], op[4], om[4];
        memcpy(hp, heads, sizeof(heads));
        memcpy(hm, heads, sizeof(heads));
        hp[i] += eps;
        hm[i] -= eps;
        wubu_einstein_midpoint_heads(c, hp, w, H, DH, op);
        wubu_einstein_midpoint_heads(c, hm, w, H, DH, om);
        double lp = 0.0, lm = 0.0;
        for (size_t j = 0u; j < DH; j++) { lp += op[j] * d_out[j]; lm += om[j] * d_out[j]; }
        double e = fabs((lp - lm) / (2.0 * eps) - dh[i]);
        if (e > max_eh) max_eh = e;
    }
    for (size_t h = 0u; h < H; h++) {
        double wp[4], wm[4], op[4], om[4];
        memcpy(wp, w, sizeof(w));
        memcpy(wm, w, sizeof(w));
        wp[h] += eps;
        wm[h] -= eps;
        wubu_einstein_midpoint_heads(c, heads, wp, H, DH, op);
        wubu_einstein_midpoint_heads(c, heads, wm, H, DH, om);
        double lp = 0.0, lm = 0.0;
        for (size_t j = 0u; j < DH; j++) { lp += op[j] * d_out[j]; lm += om[j] * d_out[j]; }
        double e = fabs((lp - lm) / (2.0 * eps) - dw[h]);
        if (e > max_ew) max_ew = e;
    }
    double op[4], om[4];
    wubu_einstein_midpoint_heads(c + eps, heads, w, H, DH, op);
    wubu_einstein_midpoint_heads(c - eps, heads, w, H, DH, om);
    double lp = 0.0, lm = 0.0;
    for (size_t j = 0u; j < DH; j++) { lp += op[j] * d_out[j]; lm += om[j] * d_out[j]; }
    double max_ec = fabs((lp - lm) / (2.0 * eps) - dc_an);
    printf("    FD err: heads=%.3e weights=%.3e curvature=%.3e\n",
           max_eh, max_ew, max_ec);
    CHECK(max_eh < 1e-6, "Einstein head gradient FD err %.3e < 1e-6", max_eh);
    CHECK(max_ew < 1e-6, "Einstein weight gradient FD err %.3e < 1e-6", max_ew);
    CHECK(max_ec < 1e-6, "Einstein curvature gradient FD err %.3e < 1e-6", max_ec);
}

int main(void)
{
    test_curvature_roundtrip();
    test_bounded_expmap_tiny_c();
    test_inv_sqrt_spd();
    test_curvature_transport();
    test_einstein_midpoint_curvature();

    printf("[summary] pass=%d fail=%d total=%d\n", g_pass, g_fail, g_pass + g_fail);
    return (g_fail == 0) ? 0 : 1;
}
