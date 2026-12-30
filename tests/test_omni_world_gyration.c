/*
 * test_omni_world_gyration.c -- Strict numeric regression for the OMNI-070
 * Thomas-gyration cross-modal composition identity.
 *
 * For Möbius addition on the Poincare ball,
 *   a (+) (b (+) c) = (a (+) b) (+) gyr[a, b] c
 * and the gyro-composition of three modalities must satisfy that law.
 * Before the fix, wubu_world_gyro_compose returned a (+) (b (+) gyr[a, b] c),
 * which deviates from the gyroassociative law by ~8.2e-3 (dim=2, c=1).
 * The hard gate below requires max error < 1e-12.
 */
#include "wubu_omni_world.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg)                                                       \
    do {                                                                       \
        if (cond) {                                                            \
            g_pass++;                                                          \
        } else {                                                               \
            g_fail++;                                                          \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, msg);      \
        }                                                                      \
    } while (0)

#define CHECK_NEAR(actual, expected, tol, msg)                                 \
    do {                                                                       \
        double a_ = (actual);                                                  \
        double e_ = (expected);                                                \
        if (fabs(a_ - e_) <= (tol)) {                                          \
            g_pass++;                                                          \
        } else {                                                               \
            g_fail++;                                                          \
            fprintf(stderr, "FAIL %s:%d: %s (actual=%.12g expected=%.12g)\n",  \
                    __FILE__, __LINE__, msg, a_, e_);                          \
        }                                                                      \
    } while (0)

static double max_abs_diff(const double *x, const double *y, size_t dim)
{
    double worst = 0.0;
    for (size_t i = 0; i < dim; i++) {
        double d = fabs(x[i] - y[i]);
        if (d > worst) worst = d;
    }
    return worst;
}

/* Geodesic scaling from the origin: exp_0(beta * log_0(x)). */
static void geodesic_scale(double c, double beta, const double *x,
                           double *out, size_t dim)
{
    double *tangent = (double *)malloc(dim * sizeof(double));
    if (!tangent) {
        memset(out, 0, dim * sizeof(double));
        return;
    }
    wubu_world_log_zero(c, x, tangent, dim);
    for (size_t i = 0; i < dim; i++) tangent[i] *= beta;
    wubu_world_exp_zero(c, tangent, out, dim);
    free(tangent);
}

/* Strict left gyroassociative law: a (+) (b (+) c) = (a (+) b) (+) gyr[a,b]c. */
static void test_gyroassociative_law(void)
{
    const size_t dim = 4;
    const double curvatures[3] = {0.5, 1.0, 2.0};
    const double a[4] = {0.30, -0.12, 0.05, 0.02};
    const double b[4] = {0.20, 0.10, -0.08, 0.04};
    const double c_pt[4] = {0.0, 0.20, 0.15, -0.10};
    double worst = 0.0;

    for (size_t ci = 0; ci < 3; ci++) {
        double c = curvatures[ci];
        double ab[4], bc[4], gyr[4], lhs[4], rhs[4];
        wubu_world_mobius_add(c, a, b, ab, dim);
        wubu_world_mobius_add(c, b, c_pt, bc, dim);
        wubu_world_gyration(c, a, b, c_pt, gyr, dim);
        wubu_world_mobius_add(c, ab, gyr, lhs, dim);
        wubu_world_mobius_add(c, a, bc, rhs, dim);
        double err = max_abs_diff(lhs, rhs, dim);
        if (err > worst) worst = err;
        CHECK(err < 1e-12, "left gyroassociative law holds to 1e-12");
    }
    printf("[metric] gyroassociative max_err=%.3e\n", worst);
}

/* The composed output must be the canonical three-way gyro-sum. */
static void test_gyro_compose_identity(void)
{
    const size_t dim = 4;
    const double a[4] = {0.30, 0.0, -0.05, 0.02};
    const double b[4] = {0.20, 0.10, 0.0, -0.03};
    const double t[4] = {0.0, 0.20, 0.10, 0.04};
    const double curvatures[3] = {0.5, 1.0, 2.0};
    double worst = 0.0;

    for (size_t ci = 0; ci < 3; ci++) {
        double c = curvatures[ci];
        double ab[4], bc[4], gyr[4], expected[4], actual[4];
        wubu_world_mobius_add(c, a, b, ab, dim);
        wubu_world_gyration(c, a, b, t, gyr, dim);
        wubu_world_mobius_add(c, ab, gyr, expected, dim);
        wubu_world_mobius_add(c, b, t, bc, dim);
        double rhs[4];
        wubu_world_mobius_add(c, a, bc, rhs, dim);
        double identity_err = max_abs_diff(expected, rhs, dim);
        CHECK(identity_err < 1e-12,
              "expected equals a (+) (b (+) c) to 1e-12");

        CHECK(wubu_world_gyro_compose(c, a, b, t, 1.0, 1.0, 1.0, dim,
                                      actual) == 0,
              "gyro_compose succeeds on unit gates");
        double err = max_abs_diff(actual, expected, dim);
        if (err > worst) worst = err;
        CHECK(err < 1e-12,
              "gyro_compose matches left gyroassociative composition");

        double bn2 = c * wubu_world_norm_sq(actual, dim);
        CHECK(bn2 < 1.0 && isfinite(bn2), "gyro_compose output stays inside ball");
    }
    printf("[metric] gyro_compose max_err=%.3e\n", worst);
}

/* Gated inputs must compose as if each modality were geodesically scaled. */
static void test_gyro_compose_gated(void)
{
    const size_t dim = 4;
    const double c = 1.0;
    const double a[4] = {0.25, -0.10, 0.02, 0.0};
    const double b[4] = {0.10, 0.20, -0.04, 0.03};
    const double t[4] = {0.0, 0.15, 0.12, -0.06};
    const double ga = 0.25, gb = 1.5, gt = -0.75;

    double a_s[4], b_s[4], t_s[4], ab[4], gyr[4], expected[4], actual[4];
    geodesic_scale(c, ga, a, a_s, dim);
    geodesic_scale(c, gb, b, b_s, dim);
    geodesic_scale(c, gt, t, t_s, dim);
    wubu_world_mobius_add(c, a_s, b_s, ab, dim);
    wubu_world_gyration(c, a_s, b_s, t_s, gyr, dim);
    wubu_world_mobius_add(c, ab, gyr, expected, dim);

    CHECK(wubu_world_gyro_compose(c, a, b, t, ga, gb, gt, dim, actual) == 0,
          "gated gyro_compose succeeds");
    double err = max_abs_diff(actual, expected, dim);
    CHECK(err < 1e-12, "gated gyro_compose matches scaled left gyro-sum");
    for (size_t i = 0; i < dim; i++) {
        CHECK(isfinite(actual[i]), "gated gyro_compose output finite");
    }
    printf("[metric] gyro_compose gated_err=%.3e\n", err);
}

/* Non-commutativity must remain (composition order is meaningful). */
static void test_non_commutative(void)
{
    const size_t dim = 2;
    const double c = 1.0;
    const double a[2] = {0.30, 0.0};
    const double b[2] = {0.20, 0.10};
    const double zero[2] = {0.0, 0.0};
    double ab[2], ba[2];
    CHECK(wubu_world_gyro_compose(c, a, b, zero, 1.0, 1.0, 1.0, dim, ab) == 0,
          "order a,b composes");
    CHECK(wubu_world_gyro_compose(c, b, a, zero, 1.0, 1.0, 1.0, dim, ba) == 0,
          "order b,a composes");
    CHECK(max_abs_diff(ab, ba, dim) > 1e-6,
          "mobius gyro-composition remains non-commutative");
}

int main(void)
{
    test_gyroassociative_law();
    test_gyro_compose_identity();
    test_gyro_compose_gated();
    test_non_commutative();

    printf("[test_omni_world_gyration] pass=%d fail=%d total=%d\n",
           g_pass, g_fail, g_pass + g_fail);
    return g_fail == 0 ? 0 : 1;
}
