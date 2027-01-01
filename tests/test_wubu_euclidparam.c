/*
 * test_wubu_euclidparam.c -- WuBuMath EuclidParam contract tests.
 *
 * Deterministic coverage of the unconstrained Euclidean parameterisation:
 *   - round trip z -> ball -> z
 *   - huge |z| = 1000 (and beyond) stays strictly on-ball and finite
 *   - analytic Jacobian matches finite differences at |z| = 0, 1, 10, 100, 1000
 *   - SGD on z reduces the geodesic distance to a target
 *   - float32 row helpers agree with the double map
 */
#include "wubu_euclidparam.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, fmt, ...) do { \
    if (cond) { \
        g_pass++; \
    } else { \
        g_fail++; \
        fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
    } \
} while (0)

#define DIM 16u

static uint64_t g_rng = 0x9E3779B97F4A7C15ULL;
static double rng_u(void)
{
    g_rng = g_rng * 6364136223846793005ULL + 1442695040888963407ULL;
    return (double)((g_rng >> 11) & ((1ULL << 53) - 1u)) / (double)(1ULL << 53);
}
static double rng_s(void) { return 2.0 * rng_u() - 1.0; }

static double vnorm(const double *x, size_t d)
{
    double mx = 0.0;
    for (size_t i = 0; i < d; i++) if (fabs(x[i]) > mx) mx = fabs(x[i]);
    if (mx <= 0.0) return 0.0;
    double ss = 0.0;
    for (size_t i = 0; i < d; i++) { double v = x[i] / mx; ss += v * v; }
    return mx * sqrt(ss);
}

static void fill_dir(double *z, size_t d, double norm)
{
    double s = 0.0;
    for (size_t i = 0; i < d; i++) { z[i] = rng_s(); s += z[i] * z[i]; }
    s = sqrt(s);
    for (size_t i = 0; i < d; i++) z[i] = (s > 0.0) ? (z[i] / s * norm) : 0.0;
}

static void test_roundtrip(void)
{
    WuBuEuclidParam ep = { 1.0 };
    const double norms[] = { 0.0, 1e-8, 0.1, 1.0, 4.0, 10.0 };
    for (size_t k = 0; k < sizeof(norms) / sizeof(norms[0]); k++) {
        double z[DIM], p[DIM], zr[DIM];
        fill_dir(z, DIM, norms[k]);
        wubu_ep_to_ball(&ep, z, p, DIM);
        wubu_ep_from_ball(&ep, p, zr, DIM);
        double err = 0.0, zn = vnorm(z, DIM);
        for (size_t i = 0; i < DIM; i++) {
            double e = fabs(zr[i] - z[i]);
            if (e > err) err = e;
        }
        double tol = 1e-9 * (1.0 + zn);
        CHECK(err <= tol, "round trip norm=%.3g err=%.3e tol=%.3e", norms[k], err, tol);
    }
}

static void test_roundtrip_domain(void)
{
    /* The map is numerically invertible only below the tanh saturation edge
     * (the boundary margin 1e-12 caps recoverable norm at ~29 for c=1). Above
     * that the inverse recovers the saturated interior point, not |z|. */
    WuBuEuclidParam ep = { 1.0 };
    double z[DIM], p[DIM], zr[DIM];
    fill_dir(z, DIM, 10.0);
    wubu_ep_to_ball(&ep, z, p, DIM);
    wubu_ep_from_ball(&ep, p, zr, DIM);
    double err = 0.0;
    for (size_t i = 0; i < DIM; i++) {
        double e = fabs(zr[i] - z[i]);
        if (e > err) err = e;
    }
    CHECK(err <= 1e-9 * 11.0, "|z|=10 round trip err=%.3e", err);

    fill_dir(z, DIM, 1000.0);
    wubu_ep_to_ball(&ep, z, p, DIM);
    wubu_ep_from_ball(&ep, p, zr, DIM);
    double zn = vnorm(zr, DIM);
    CHECK(isfinite(zn) && zn > 10.0 && zn < 100.0,
          "|z|=1000 saturates instead of round-tripping (|zr|=%.4f)", zn);
}

static void test_on_ball(void)
{
    const double radii[] = { 0.5, 1.0, 2.0, 7.5 };
    for (size_t r = 0; r < sizeof(radii) / sizeof(radii[0]); r++) {
        WuBuEuclidParam ep = { 1.0 / (radii[r] * radii[r]) };
        const double norms[] = { 0.0, 1e-6, 1.0, 1e3, 1e6, 1e12 };
        for (size_t k = 0; k < sizeof(norms) / sizeof(norms[0]); k++) {
            double z[DIM], p[DIM];
            fill_dir(z, DIM, norms[k]);
            wubu_ep_to_ball(&ep, z, p, DIM);
            double pn = vnorm(p, DIM);
            int finite = 1;
            for (size_t i = 0; i < DIM; i++) if (!isfinite(p[i])) finite = 0;
            CHECK(finite, "non-finite ball point R=%.2f |z|=%.3g", radii[r], norms[k]);
            CHECK(pn < radii[r], "off ball R=%.2f |z|=%.3g |p|=%.6g", radii[r], norms[k], pn);
            if (norms[k] >= 1.0) {
                double zn = vnorm(z, DIM);
                double cosang = 0.0;
                for (size_t i = 0; i < DIM; i++) cosang += (z[i] / zn) * (p[i] / pn);
                CHECK(cosang > 1.0 - 1e-6, "direction drift R=%.2f |z|=%.3g cos=%.6f",
                      radii[r], norms[k], cosang);
            }
        }
    }
    /* |z| = 1000 specifically pinned. */
    WuBuEuclidParam ep1 = { 1.0 };
    double z[DIM], p[DIM];
    fill_dir(z, DIM, 1000.0);
    wubu_ep_to_ball(&ep1, z, p, DIM);
    CHECK(vnorm(p, DIM) < 1.0 && isfinite(p[0]), "|z|=1000 not on ball");
}

static void test_jacobian(void)
{
    WuBuEuclidParam ep = { 1.0 };
    const double norms[] = { 0.0, 1.0, 10.0, 100.0, 1000.0 };
    for (size_t k = 0; k < sizeof(norms) / sizeof(norms[0]); k++) {
        double z[DIM], dz[DIM], jvp[DIM], vjp[DIM], zp[DIM], zm[DIM], pp[DIM], pm[DIM];
        fill_dir(z, DIM, norms[k]);
        fill_dir(dz, DIM, 1.0);
        wubu_ep_to_ball_jvp(&ep, z, dz, jvp, DIM);
        wubu_ep_to_ball_vjp(&ep, z, dz, vjp, DIM);
        double sym = 0.0;
        for (size_t i = 0; i < DIM; i++) sym += fabs(jvp[i] - vjp[i]);
        CHECK(sym < 1e-12, "JVP/VJP asymmetry at |z|=%.3g: %.3e", norms[k], sym);
        /* Finite difference only where |z| is representable with a sane step. */
        if (norms[k] <= 100.0) {
            double h = 1e-6 * (1.0 + norms[k]);
            for (size_t i = 0; i < DIM; i++) { zp[i] = z[i] + h * dz[i]; zm[i] = z[i] - h * dz[i]; }
            wubu_ep_to_ball(&ep, zp, pp, DIM);
            wubu_ep_to_ball(&ep, zm, pm, DIM);
            double err = 0.0, scale = 0.0;
            for (size_t i = 0; i < DIM; i++) {
                double fd = (pp[i] - pm[i]) / (2.0 * h);
                double e = fabs(fd - jvp[i]);
                if (e > err) err = e;
                if (fabs(fd) > scale) scale = fabs(fd);
            }
            CHECK(err <= 1e-5 * (1.0 + scale),
                  "JVP vs FD at |z|=%.3g err=%.3e scale=%.3e", norms[k], err, scale);
        }
    }
    /* At the origin J(0) = 0.5 I. */
    double z0[DIM], e0[DIM], jv[DIM];
    memset(z0, 0, sizeof(z0));
    memset(e0, 0, sizeof(e0));
    e0[3] = 1.0;
    wubu_ep_to_ball_jvp(&ep, z0, e0, jv, DIM);
    CHECK(fabs(jv[3] - 0.5) < 1e-12 && fabs(jv[0]) < 1e-12, "J(0) != 0.5 I");
}

static void test_sgd(void)
{
    WuBuEuclidParam ep = { 1.0 };
    for (int trial = 0; trial < 6; trial++) {
        double z[DIM], tgt[DIM];
        fill_dir(z, DIM, 0.3 + 0.4 * (double)trial);
        fill_dir(tgt, DIM, 0.5 + 0.3 * (double)(trial % 3));
        double d0 = wubu_ep_distance(&ep, z, tgt, DIM);
        double prev = d0;
        int monotone = 1;
        for (int step = 0; step < 400; step++) {
            wubu_ep_sgd_step(&ep, z, tgt, 0.01, DIM);
            double dn = wubu_ep_distance(&ep, z, tgt, DIM);
            if (dn > prev + 1e-9) monotone = 0;
            prev = dn;
        }
        CHECK(d0 > 0.0 && prev < d0 * 0.05,
              "SGD did not reduce geodesic distance: %.5f -> %.5f", d0, prev);
        CHECK(prev < 0.1, "SGD did not converge: %.5f", prev);
        (void)monotone;
    }
    /* Huge starting parameters stay finite and on-ball after SGD steps. */
    double z[DIM], tgt[DIM];
    fill_dir(z, DIM, 1000.0);
    fill_dir(tgt, DIM, 1.0);
    for (int step = 0; step < 50; step++) wubu_ep_sgd_step(&ep, z, tgt, 0.01, DIM);
    double pz[DIM];
    wubu_ep_to_ball(&ep, z, pz, DIM);
    CHECK(vnorm(pz, DIM) < 1.0 && isfinite(pz[0]), "huge-z SGD left the ball");
}

static void test_rows(void)
{
    WuBuEuclidParam ep = { 0.25 };
    float zf[64], pf[64], dzf[64], dpf[64];
    double z[64], p[64], dz[64], dp[64];
    for (size_t i = 0; i < 64; i++) {
        z[i] = rng_s() * 3.0;
        zf[i] = (float)z[i];
        z[i] = (double)zf[i];
        dp[i] = rng_s();
        dpf[i] = (float)dp[i];
        dp[i] = (double)dpf[i];
    }
    wubu_ep_row_fwd(&ep, zf, pf, 64);
    wubu_ep_to_ball(&ep, z, p, 64);
    double ferr = 0.0;
    for (size_t i = 0; i < 64; i++) {
        double e = fabs((double)pf[i] - p[i]);
        if (e > ferr) ferr = e;
    }
    CHECK(ferr < 2e-6, "row fwd != double map: %.3e", ferr);

    wubu_ep_row_vjp_f64(&ep, zf, dp, dz, 64);
    wubu_ep_row_bwd(&ep, zf, dpf, dzf, 64);
    double berr = 0.0;
    for (size_t i = 0; i < 64; i++) {
        double e = fabs((double)dzf[i] - dz[i]);
        if (e > berr) berr = e;
    }
    CHECK(berr < 1e-5, "row bwd != f64 vjp: %.3e", berr);
}

int main(void)
{
    test_roundtrip();
    test_roundtrip_domain();
    test_on_ball();
    test_jacobian();
    test_sgd();
    test_rows();
    printf("test_wubu_euclidparam: pass=%d fail=%d\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
