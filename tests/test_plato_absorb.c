/*
 * test_plato_absorb.c -- Regression and numerical-correctness tests for the
 * Plato's Key Manifold Absorption & Multi-Teacher Hyperbolic Distillation
 * engine (include/wubu_plato_absorb.h).
 */
#include "wubu_plato_absorb.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, fmt, ...) do { \
    if (cond) { g_pass++; } \
    else { \
        g_fail++; \
        fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
    } \
} while (0)

static double filled_sin(size_t i, uint32_t j, double a, double b)
{
    return 0.25 * sin(a * (double)(i + 1u) + b * (double)(j + 1u));
}

/* ---------------- Test 1: origin exp/log + clamp ---------------- */
static void test_geometry_exp_log(void)
{
    printf("[Test 1] exp0 / log0 roundtrip, clamping and invalid args\n");
    const uint32_t D = 8u;
    const double c = 0.75;
    const double ratio = 0.85;
    const double eps = 1e-12;
    double v[D], x[D], vb[D];
    for (uint32_t j = 0u; j < D; j++) v[j] = 0.3 * sin(0.7 * (double)(j + 1u));

    CHECK(wubu_absorb_exp0(v, D, c, ratio, eps, x) == 0, "exp0 success");
    double bn2 = c * 0.0;
    for (uint32_t j = 0u; j < D; j++) bn2 += c * x[j] * x[j];
    CHECK(bn2 < ratio * ratio + 1e-12, "exp0 interior bn2=%.6f < %.6f", bn2, ratio * ratio);
    CHECK(wubu_absorb_log0(x, D, c, eps, vb) == 0, "log0 success");
    double max_err = 0.0;
    for (uint32_t j = 0u; j < D; j++) {
        double e = fabs(vb[j] - v[j]);
        if (e > max_err) max_err = e;
    }
    CHECK(max_err < 1e-10, "exp0/log0 roundtrip max_err=%.3e", max_err);

    /* Huge tangent vectors must be clamped inside the ball. */
    double big[D];
    for (uint32_t j = 0u; j < D; j++) big[j] = 100.0 * (double)(j + 1u);
    CHECK(wubu_absorb_exp0(big, D, c, ratio, eps, x) == 0, "exp0 huge input");
    bn2 = 0.0;
    for (uint32_t j = 0u; j < D; j++) bn2 += c * x[j] * x[j];
    CHECK(bn2 <= ratio * ratio + 1e-9, "exp0 clamped huge bn2=%.6f", bn2);

    /* Clamp preserves direction and reduces out-of-ball vectors. */
    double z[D], zorig[D];
    for (uint32_t j = 0u; j < D; j++) {
        z[j] = 5.0 * (double)(j + 1u);
        zorig[j] = z[j];
    }
    double zn = 0.0, n0 = 0.0;
    for (uint32_t j = 0u; j < D; j++) n0 += zorig[j] * zorig[j];
    n0 = sqrt(n0);
    CHECK(wubu_absorb_clamp(z, D, c, ratio, eps) == 0, "clamp success");
    for (uint32_t j = 0u; j < D; j++) zn += z[j] * z[j];
    zn = sqrt(zn);
    CHECK(fabs(sqrt(c) * zn - ratio) < 1e-9, "clamp radius=%.9f", sqrt(c) * zn);
    double dot = 0.0;
    for (uint32_t j = 0u; j < D; j++) dot += z[j] * zorig[j];
    CHECK(fabs(dot - zn * n0) < 1e-6, "clamp preserves direction");

    /* Invalid arguments. */
    CHECK(wubu_absorb_exp0(NULL, D, c, ratio, eps, x) == -1, "exp0 NULL input");
    CHECK(wubu_absorb_exp0(v, 0u, c, ratio, eps, x) == -1, "exp0 zero dim");
    CHECK(wubu_absorb_exp0(v, D, 0.0, ratio, eps, x) == -1, "exp0 zero curvature");
    CHECK(wubu_absorb_exp0(v, D, c, 1.5, eps, x) == -1, "exp0 ratio >= 1");
    CHECK(wubu_absorb_log0(x, D, c, 0.0, vb) == -1, "log0 zero eps");
    double nanv[D];
    for (uint32_t j = 0u; j < D; j++) nanv[j] = 0.1;
    nanv[3] = NAN;
    CHECK(wubu_absorb_exp0(nanv, D, c, ratio, eps, x) == -1, "exp0 rejects NaN");
}

/* ---------------- Test 2: geodesic distance + gradient ---------------- */
static void test_geometry_dist_grad(void)
{
    printf("[Test 2] geodesic distance symmetry and analytical gradient\n");
    const uint32_t D = 6u;
    const double ratio = 0.85;
    const double eps = 1e-12;

    for (int ci = 0; ci < 3; ci++) {
        double c = (ci == 0) ? 0.25 : (ci == 1) ? 1.0 : 2.5;
        double a[D], b[D], ga[D];
        for (uint32_t j = 0u; j < D; j++) {
            a[j] = 0.2 * sin(0.4 * (double)(j + 1u));
            b[j] = 0.2 * cos(0.6 * (double)(j + 1u));
        }
        double dab = wubu_absorb_dist(a, b, D, c, eps);
        double dba = wubu_absorb_dist(b, a, D, c, eps);
        double daa = wubu_absorb_dist(a, a, D, c, eps);
        CHECK(dab >= 0.0 && fabs(dab - dba) < 1e-12, "dist symmetry c=%.2f", c);
        CHECK(fabs(daa) < 1e-12, "dist self zero c=%.2f", c);

        double d0 = wubu_absorb_dist_grad(a, b, D, c, eps, ga);
        CHECK(fabs(d0 - dab) < 1e-12, "dist_grad returns distance c=%.2f", c);

        double h = 1e-6;
        double max_err = 0.0;
        for (uint32_t j = 0u; j < D; j++) {
            double ap[D], am[D];
            memcpy(ap, a, sizeof(ap));
            memcpy(am, a, sizeof(am));
            ap[j] += h;
            am[j] -= h;
            double fd = (wubu_absorb_dist(ap, b, D, c, eps) -
                         wubu_absorb_dist(am, b, D, c, eps)) / (2.0 * h);
            double e = fabs(fd - ga[j]);
            if (e > max_err) max_err = e;
        }
        CHECK(max_err < 1e-6, "dist_grad finite-diff c=%.2f err=%.3e < 1e-6", c, max_err);
        (void)ratio;
    }

    double a[D], b[D];
    for (uint32_t j = 0u; j < D; j++) { a[j] = 0.0; b[j] = 0.0; }
    CHECK(wubu_absorb_dist(NULL, b, D, 1.0, eps) == -1.0, "dist NULL rejected");
    CHECK(wubu_absorb_dist(a, b, D, 0.0, eps) == -1.0, "dist zero curvature rejected");
}

/* ---------------- Test 3: Mobius addition ---------------- */
static void test_geometry_mobius(void)
{
    printf("[Test 3] Mobius addition inverse, clamp and aliasing\n");
    const uint32_t D = 5u;
    const double c = 1.0;
    const double ratio = 0.85;
    const double eps = 1e-12;
    double x[D], nx[D], out[D];
    for (uint32_t j = 0u; j < D; j++) {
        x[j] = 0.25 * cos(0.5 * (double)(j + 1u));
        nx[j] = -x[j];
    }
    CHECK(wubu_absorb_mobius_add(x, nx, D, c, ratio, eps, out) == 0,
          "mobius_add inverse succeeds");
    double max_abs = 0.0;
    for (uint32_t j = 0u; j < D; j++) {
        if (fabs(out[j]) > max_abs) max_abs = fabs(out[j]);
    }
    CHECK(max_abs < 1e-10, "x (+) (-x) = 0 max=%.3e", max_abs);

    /* Left cancellation: (-x) (+) (x (+) y) == y. */
    double y[D], o1[D], o2[D];
    for (uint32_t j = 0u; j < D; j++) y[j] = 0.25 * sin(0.3 * (double)(j + 1u));
    CHECK(wubu_absorb_mobius_add(x, y, D, c, ratio, eps, o1) == 0, "moby x+y");
    CHECK(wubu_absorb_mobius_add(nx, o1, D, c, ratio, eps, o2) == 0,
          "moby (-x)+(x+y)");
    double diff = 0.0;
    for (uint32_t j = 0u; j < D; j++) diff += fabs(o2[j] - y[j]);
    CHECK(diff < 1e-9, "mobius_add left cancellation diff=%.3e", diff);

    /* Aliasing out == x must be safe. */
    double alias[D];
    memcpy(alias, x, sizeof(alias));
    CHECK(wubu_absorb_mobius_add(alias, y, D, c, ratio, eps, alias) == 0,
          "mobius_add aliased output");
    double adiff = 0.0;
    for (uint32_t j = 0u; j < D; j++) adiff += fabs(alias[j] - o1[j]);
    CHECK(adiff < 1e-12, "mobius_add aliasing matches");

    /* Result remains interior. */
    double bn2 = 0.0;
    for (uint32_t j = 0u; j < D; j++) bn2 += c * o1[j] * o1[j];
    CHECK(bn2 <= ratio * ratio + 1e-12, "mobius_add interior bn2=%.6f", bn2);
}

/* ---------------- Test 4: Frechet mean ---------------- */
static void test_geometry_frechet(void)
{
    printf("[Test 4] hyperbolic Frechet mean convergence\n");
    const uint32_t D = 4u;
    const double c = 1.0;
    const double eps = 1e-12;
    const size_t N = 5u;

    double pts[N * D];
    for (size_t i = 0u; i < N; i++) {
        double v[D];
        for (uint32_t j = 0u; j < D; j++) {
            v[j] = 0.05 * (double)(i + 1u) * ((j % 2u == 0u) ? 1.0 : -1.0);
        }
        CHECK(wubu_absorb_exp0(v, D, c, 0.85, eps, pts + i * D) == 0,
              "frechet point lift %zu", i);
    }
    double mean[D];
    CHECK(wubu_absorb_frechet_mean(pts, N, D, c, eps, 64u, mean) == 0,
          "frechet mean succeeds");
    double bn2 = 0.0;
    for (uint32_t j = 0u; j < D; j++) bn2 += c * mean[j] * mean[j];
    CHECK(bn2 < 0.85 * 0.85, "frechet mean interior bn2=%.6f", bn2);

    /* The Karcher mean must not increase total squared geodesic distance. */
    double total_before = 0.0, total_after = 0.0;
    for (size_t i = 0u; i < N; i++) {
        double d0 = wubu_absorb_dist(pts + i * D, pts, D, c, eps);
        double dm = wubu_absorb_dist(pts + i * D, mean, D, c, eps);
        total_before += d0 * d0;
        total_after += dm * dm;
    }
    CHECK(total_after <= total_before + 1e-9,
          "frechet reduces dispersion before=%.6f after=%.6f",
          total_before, total_after);

    /* Duplicate points collapse onto that point. */
    double dup[2 * D];
    memcpy(dup, pts, (size_t)D * sizeof(double));
    memcpy(dup + D, pts, (size_t)D * sizeof(double));
    double m2[D];
    CHECK(wubu_absorb_frechet_mean(dup, 2u, D, c, eps, 32u, m2) == 0, "dup mean");
    double derr = 0.0;
    for (uint32_t j = 0u; j < D; j++) derr += fabs(m2[j] - pts[j]);
    CHECK(derr < 1e-8, "frechet duplicate point err=%.3e", derr);

    CHECK(wubu_absorb_frechet_mean(pts, 0u, D, c, eps, 4u, mean) == -1,
          "frechet zero n rejected");
    CHECK(wubu_absorb_frechet_mean(pts, N, D, c, eps, 0u, mean) == -1,
          "frechet zero iterations rejected");
}

/* Build a synthetic alignment problem and exercise align/apply. */
static void build_alignment_fixture(size_t n, uint32_t dim, double c_target,
                                    double ratio, double eps,
                                    double *teacher, double *student,
                                    const double *r_true, double s_true,
                                    const double *offset)
{
    for (size_t i = 0u; i < n; i++) {
        for (uint32_t j = 0u; j < dim; j++) {
            double val = filled_sin(i, j, 0.7, 1.1);
            teacher[i * dim + j] = val + (offset ? offset[j] : 0.0);
        }
        double v[dim];
        for (uint32_t b = 0u; b < dim; b++) {
            double acc = 0.0;
            for (uint32_t a = 0u; a < dim; a++) {
                acc += (teacher[i * dim + a] - (offset ? offset[a] : 0.0)) *
                       r_true[(size_t)a * dim + b];
            }
            v[b] = s_true * acc;
        }
        (void)wubu_absorb_exp0(v, dim, c_target, ratio, eps, student + i * dim);
    }
}

static void make_rotation(uint32_t dim, double *r_true)
{
    for (uint32_t i = 0u; i < dim; i++) {
        for (uint32_t j = 0u; j < dim; j++) {
            r_true[(size_t)i * dim + j] = (i == j) ? 1.0 : 0.0;
        }
    }
    for (uint32_t p = 0u; p + 1u < dim; p++) {
        double ang = 0.2 + 0.31 * (double)p;
        double cs = cos(ang), sn = sin(ang);
        for (uint32_t k = 0u; k < dim; k++) {
            /* rotate rows p and p+1 */
            double a = r_true[(size_t)p * dim + k];
            double b = r_true[(size_t)(p + 1u) * dim + k];
            r_true[(size_t)p * dim + k] = cs * a - sn * b;
            r_true[(size_t)(p + 1u) * dim + k] = sn * a + cs * b;
        }
    }
}

/* ---------------- Test 5: alignment + apply ---------------- */
static void test_align_and_apply(void)
{
    printf("[Test 5] Riemannian Procrustes alignment, diagnostics and apply\n");
    const size_t N = 16u;
    const uint32_t D = 6u;
    const double ratio = 0.85;

    WuBuAbsorbAlignCfg cfg;
    wubu_absorb_align_default_cfg(&cfg);
    cfg.target_curvature = 0.9;
    cfg.student_curvature = 0.9;
    cfg.max_norm_ratio = ratio;
    cfg.eps = 1e-12;

    double r_true[D * D], offset[D];
    make_rotation(D, r_true);
    for (uint32_t j = 0u; j < D; j++) offset[j] = 0.1 * sin(0.4 * (double)(j + 1u));
    double teacher[N * D], student[N * D], aligned[N * D];
    double s_true = 0.6;
    build_alignment_fixture(N, D, cfg.target_curvature, ratio, cfg.eps,
                            teacher, student, r_true, s_true, offset);

    double rfit[D * D], tmean[D], smean[D];
    WuBuAbsorbAlignReport rep;
    int rc = wubu_absorb_align(&cfg, N, D, teacher, student, rfit, aligned,
                               tmean, smean, &rep);
    CHECK(rc == 0, "align succeeds");
    CHECK(rep.ortho_err < 1e-8, "ortho_err=%.3e < 1e-8", rep.ortho_err);
    CHECK(rep.used_qr, "QR re-orthogonalization ran");
    CHECK(rep.max_bn2 < ratio * ratio + 1e-9, "max_bn2=%.6f interior", rep.max_bn2);
    CHECK(rep.cka_after > 0.999, "cka_after=%.6f > 0.999", rep.cka_after);
    double geo_align = wubu_absorb_cka(N, aligned, D, cfg.target_curvature,
                                       student, D, cfg.target_curvature,
                                       true, 1.0, cfg.eps);
    CHECK(geo_align > 0.99, "geodesic alignment %.6f > 0.99", geo_align);
    printf("[metric] geodesic_alignment=%.6f\n", geo_align);
    CHECK(rep.cka_before >= -0.001 && rep.cka_before <= 1.0001,
          "cka_before=%.6f in range", rep.cka_before);
    CHECK(fabs(rep.scale - s_true) < 0.05, "fitted scale=%.4f vs %.4f",
          rep.scale, s_true);
    CHECK(rep.mean_geodesic_err < 5e-2, "mean_geodesic_err=%.4e",
          rep.mean_geodesic_err);
    CHECK(rep.min_singular >= 0.0 && rep.max_singular >= rep.min_singular,
          "singular range [%.4f, %.4f]", rep.min_singular, rep.max_singular);
    CHECK(isfinite(rep.condition_number) && rep.condition_number >= 1.0,
          "condition_number=%.4f", rep.condition_number);
    CHECK(rep.teacher_mean_norm > 0.0 && rep.student_mean_norm > 0.0,
          "centered means recorded (%.4f, %.4f)",
          rep.teacher_mean_norm, rep.student_mean_norm);

    /* apply() must reproduce align()'s aligned points. */
    double reapplied[N * D];
    CHECK(wubu_absorb_apply(&cfg, N, D, teacher, rfit, rep.scale,
                            tmean, smean, reapplied) == 0, "apply succeeds");
    double amax = 0.0;
    for (size_t i = 0u; i < N * D; i++) {
        double e = fabs(reapplied[i] - aligned[i]);
        if (e > amax) amax = e;
    }
    CHECK(amax < 1e-10, "apply matches align max_diff=%.3e", amax);

    /* Euclidean teacher + Euclidean student variant, no centering, no QR. */
    WuBuAbsorbAlignCfg euc;
    wubu_absorb_align_default_cfg(&euc);
    euc.teacher_is_ball = false;
    euc.student_is_ball = false;
    euc.center_tangent = false;
    euc.refine_qr = false;
    euc.fit_scale = false;
    double et[N * D], es[N * D], ea[N * D];
    build_alignment_fixture(N, D, euc.target_curvature, ratio, euc.eps,
                            et, es, r_true, 1.0, NULL);
    WuBuAbsorbAlignReport erep;
    CHECK(wubu_absorb_align(&euc, N, D, et, es, NULL, ea, NULL, NULL,
                            &erep) == 0, "euclidean align succeeds");
    CHECK(!erep.used_qr && fabs(erep.scale - 1.0) < 1e-12,
          "no QR / fixed scale honored");
    CHECK(erep.cka_after > 0.99, "euclidean cka_after=%.6f", erep.cka_after);

    /* Ball teacher with different curvature log-mapped before alignment. */
    WuBuAbsorbAlignCfg ballcfg;
    wubu_absorb_align_default_cfg(&ballcfg);
    ballcfg.teacher_is_ball = true;
    ballcfg.teacher_curvature = 0.5;
    ballcfg.student_is_ball = true;
    ballcfg.student_curvature = 1.4;
    ballcfg.target_curvature = 1.0;
    double btang[N * D], teacher_ball[N * D], student_ball[N * D];
    for (size_t i = 0u; i < N * D; i++) btang[i] = et[i];
    for (size_t i = 0u; i < N; i++) {
        CHECK(wubu_absorb_exp0(btang + i * D, D, 0.5, ratio, ballcfg.eps,
                               teacher_ball + i * D) == 0, "teacher ball lift");
        CHECK(wubu_absorb_exp0(btang + i * D, D, 1.4, ratio, ballcfg.eps,
                               student_ball + i * D) == 0, "student ball lift");
    }
    double ball_aligned[N * D];
    WuBuAbsorbAlignReport brep;
    CHECK(wubu_absorb_align(&ballcfg, N, D, teacher_ball, student_ball,
                            NULL, ball_aligned, NULL, NULL, &brep) == 0,
          "mixed-curvature ball align succeeds");
    CHECK(brep.cka_after > 0.999, "mixed-curvature cka_after=%.6f",
          brep.cka_after);

    /* Invalid align args. */
    CHECK(wubu_absorb_align(NULL, N, D, teacher, student, NULL, aligned,
                            NULL, NULL, NULL) == -1, "align NULL cfg");
    WuBuAbsorbAlignCfg bad = cfg;
    bad.target_curvature = 0.0;
    CHECK(wubu_absorb_align(&bad, N, D, teacher, student, NULL, aligned,
                            NULL, NULL, NULL) == -1, "align zero curvature");
    bad = cfg;
    bad.max_norm_ratio = 1.0;
    CHECK(wubu_absorb_align(&bad, N, D, teacher, student, NULL, aligned,
                            NULL, NULL, NULL) == -1, "align ratio 1 rejected");
    bad = cfg;
    bad.teacher_is_ball = true;
    bad.teacher_curvature = 0.0;
    CHECK(wubu_absorb_align(&bad, N, D, teacher, student, NULL, aligned,
                            NULL, NULL, NULL) == -1, "ball teacher needs curvature");
}

/* ---------------- Test 6: CKA ---------------- */
static void test_cka(void)
{
    printf("[Test 6] linear and geodesic-RBF CKA\n");
    const size_t N = 12u;
    const uint32_t D = 5u;
    const double eps = 1e-12;
    double x[N * D], y[N * D], ball[N * D];

    for (size_t i = 0u; i < N; i++) {
        for (uint32_t j = 0u; j < D; j++) {
            x[i * D + j] = filled_sin(i, j, 0.9, 0.5);
            y[i * D + j] = x[i * D + j] * 1.3 + 0.05 * (double)(j + 1u);
        }
        CHECK(wubu_absorb_exp0(x + i * D, D, 1.0, 0.85, eps,
                               ball + i * D) == 0, "cka ball lift");
    }
    double cka_self = wubu_absorb_cka(N, x, D, 0.0, x, D, 0.0, false, 1.0, eps);
    CHECK(fabs(cka_self - 1.0) < 1e-9, "linear CKA self=%.9f", cka_self);
    double cka_lin = wubu_absorb_cka(N, x, D, 0.0, y, D, 0.0, false, 1.0, eps);
    CHECK(cka_lin > 0.99 && cka_lin <= 1.0, "linear CKA x,y=%.6f", cka_lin);
    double cka_geo = wubu_absorb_cka(N, ball, D, 1.0, ball, D, 1.0, true, 0.5, eps);
    CHECK(fabs(cka_geo - 1.0) < 1e-9, "geodesic CKA self=%.9f", cka_geo);
    double cka_ball = wubu_absorb_cka(N, ball, D, 1.0, ball, D, 1.0, false, 1.0, eps);
    CHECK(fabs(cka_ball - 1.0) < 1e-9, "ball linear CKA self=%.9f", cka_ball);

    /* Independent columns should give near-zero linear CKA. */
    double z[N * D];
    for (size_t i = 0u; i < N; i++) {
        for (uint32_t j = 0u; j < D; j++) z[i * D + j] = cos(3.1 * (double)(i + 1u));
    }
    double cka_ind = wubu_absorb_cka(N, x, D, 0.0, z, D, 0.0, false, 1.0, eps);
    CHECK(cka_ind < 0.25, "independent CKA=%.6f < 0.25", cka_ind);

    CHECK(wubu_absorb_cka(1u, x, D, 0.0, y, D, 0.0, false, 1.0, eps) == -1.0,
          "CKA n<2 rejected");
    CHECK(wubu_absorb_cka(N, x, D, 0.0, y, D, 0.0, true, 0.0, eps) == -1.0,
          "geodesic CKA sigma<=0 rejected");
}

/* ---------------- Test 7: curvature-adaptive gate ---------------- */
static void test_gate(void)
{
    printf("[Test 7] multi-teacher curvature-adaptive gating\n");
    const double eps = 1e-12;
    double curv[4] = { 0.5, 1.0, 2.0, 0.75 };
    double err[4]  = { 0.1, 0.5, 0.2, 0.9 };
    double prior[4] = { 1.0, 2.0, 1.0, 0.5 };
    WuBuAbsorbGateCfg cfg = { 4u, prior, curv, err, 1.0, 1.0, eps };
    double w[4], ent = 0.0, eff = 0.0;
    CHECK(wubu_absorb_gate(&cfg, w, &ent, &eff) == 0, "gate succeeds");
    double s = 0.0;
    for (size_t k = 0u; k < 4u; k++) {
        CHECK(w[k] > 0.0 && w[k] < 1.0, "weight[%zu]=%.6f in (0,1)", k, w[k]);
        s += w[k];
    }
    CHECK(fabs(s - 1.0) < 1e-12, "weights sum=%.12f", s);
    CHECK(ent >= 0.0 && ent <= log(4.0) + 1e-9, "entropy=%.6f bounded", ent);
    CHECK(eff >= 1.0 && eff <= 4.0 + 1e-9, "effective_count=%.6f bounded", eff);
    CHECK(fabs(eff - exp(ent)) < 1e-12, "effective_count == exp(entropy)");

    /* Higher penalty must reduce weight on a high curvature-error teacher. */
    double w_hard[4], w_soft[4];
    WuBuAbsorbGateCfg hard = cfg;
    hard.gate_beta = 0.0;
    CHECK(wubu_absorb_gate(&hard, w_hard, NULL, NULL) == 0, "gate beta=0");
    CHECK(wubu_absorb_gate(&cfg, w_soft, NULL, NULL) == 0, "gate beta=1");
    CHECK(w_soft[3] < w_hard[3], "penalty lowers high-error teacher weight (%.6f < %.6f)",
          w_soft[3], w_hard[3]);

    /* NULL prior is uniform prior. */
    WuBuAbsorbGateCfg noprior = cfg;
    noprior.prior_weight = NULL;
    CHECK(wubu_absorb_gate(&noprior, w, NULL, NULL) == 0, "gate NULL prior");

    WuBuAbsorbGateCfg bad = cfg;
    bad.gate_temperature = 0.0;
    CHECK(wubu_absorb_gate(&bad, w, NULL, NULL) == -1, "gate zero temperature");
    bad = cfg;
    bad.n_teachers = 0u;
    CHECK(wubu_absorb_gate(&bad, w, NULL, NULL) == -1, "gate zero teachers");
    double bad_curv[4] = { 0.5, -1.0, 2.0, 0.75 };
    bad = cfg;
    bad.curvature = bad_curv;
    CHECK(wubu_absorb_gate(&bad, w, NULL, NULL) == -1, "gate negative curvature");
}

/* ---------------- Test 8: distillation + gradients ---------------- */
static double distill_ball_only_loss(const WuBuAbsorbDistillCfg *cfg,
                                     size_t n, uint32_t dim,
                                     const double *student,
                                     const double *teacher)
{
    WuBuAbsorbDistillTeacher t = { teacher, NULL };
    return wubu_absorb_distill_grad(cfg, n, dim, 1u, student, NULL,
                                    &t, NULL, 1u, NULL, NULL, NULL, NULL);
}

static double distill_kl_only_loss(const WuBuAbsorbDistillCfg *cfg,
                                   size_t n, uint32_t vocab,
                                   const double *logits_s,
                                   const double *logits_t)
{
    WuBuAbsorbDistillTeacher t = { NULL, logits_t };
    return wubu_absorb_distill_grad(cfg, n, 1u, vocab, NULL, logits_s,
                                    &t, NULL, 1u, NULL, NULL, NULL, NULL);
}

static void test_distill(void)
{
    printf("[Test 8] multi-teacher hyperbolic distillation and gradients\n");
    const size_t N = 5u;
    const uint32_t D = 4u;
    const uint32_t V = 6u;
    const double eps = 1e-12;
    const double c = 1.0;

    double student[N * D], teacher[N * D];
    for (size_t i = 0u; i < N; i++) {
        for (uint32_t j = 0u; j < D; j++) {
            student[i * D + j] = 0.15 * cos(0.5 * (double)(i + 1u) +
                                            0.3 * (double)(j + 1u));
            teacher[i * D + j] = 0.15 * sin(0.4 * (double)(i + 1u) +
                                            0.6 * (double)(j + 1u));
        }
    }
    /* Re-lift student/teacher properly into ball with direct component tests. */
    for (size_t i = 0u; i < N; i++) {
        double vs[D], vt[D];
        for (uint32_t j = 0u; j < D; j++) {
            vs[j] = student[i * D + j];
            vt[j] = teacher[i * D + j];
        }
        CHECK(wubu_absorb_exp0(vs, D, c, 0.85, eps, student + i * D) == 0,
              "distill student lift");
        CHECK(wubu_absorb_exp0(vt, D, c, 0.85, eps, teacher + i * D) == 0,
              "distill teacher lift");
    }

    WuBuAbsorbDistillCfg rcfg;
    wubu_absorb_distill_default_cfg(&rcfg);
    rcfg.curvature = c;
    rcfg.alpha_repr = 1.0;
    rcfg.alpha_kl = 0.0;

    double grad[N * D], lr = 0.0, lk = 0.0;
    double loss = wubu_absorb_distill_grad(&rcfg, N, D, 1u, student, NULL,
                                           &(WuBuAbsorbDistillTeacher){ teacher, NULL },
                                           NULL, 1u, grad, NULL, &lr, &lk);
    CHECK(loss >= 0.0 && fabs(loss - lr) < 1e-12 && lk == 0.0,
          "repr-only loss=%.6f lr=%.6f", loss, lr);

    /* Finite-difference verification of representation gradient. */
    double h = 1e-6;
    double max_err = 0.0;
    for (size_t i = 0u; i < N; i++) {
        for (uint32_t j = 0u; j < D; j++) {
            double sp[N * D], sm[N * D];
            memcpy(sp, student, sizeof(sp));
            memcpy(sm, student, sizeof(sm));
            sp[i * D + j] += h;
            sm[i * D + j] -= h;
            double fd = (distill_ball_only_loss(&rcfg, N, D, sp, teacher) -
                         distill_ball_only_loss(&rcfg, N, D, sm, teacher)) / (2.0 * h);
            double e = fabs(fd - grad[i * D + j]);
            if (e > max_err) max_err = e;
        }
    }
    CHECK(max_err < 1e-6, "distill repr gradient finite-diff err=%.3e < 1e-6", max_err);

    /* Grad clipping caps the global norm without changing the loss. */
    WuBuAbsorbDistillCfg clipcfg = rcfg;
    clipcfg.grad_clip_norm = 0.1;
    double gclip[N * D];
    double lclip = wubu_absorb_distill_grad(&clipcfg, N, D, 1u, student, NULL,
                                            &(WuBuAbsorbDistillTeacher){ teacher, NULL },
                                            NULL, 1u, gclip, NULL, NULL, NULL);
    double gn2 = 0.0;
    for (size_t i = 0u; i < N * D; i++) gn2 += gclip[i] * gclip[i];
    CHECK(fabs(lclip - loss) < 1e-12, "grad clip preserves loss");
    CHECK(sqrt(gn2) <= 0.1 + 1e-9, "clipped grad norm=%.6f <= 0.1", sqrt(gn2));

    /* KL gradients. */
    double zs[N * V], zt[N * V], gz[N * V];
    for (size_t i = 0u; i < N; i++) {
        for (uint32_t j = 0u; j < V; j++) {
            zs[i * V + j] = 0.4 * sin(0.5 * (double)(i + 1u) + 0.7 * (double)(j + 1u));
            zt[i * V + j] = 0.6 * cos(0.3 * (double)(i + 1u) + 0.9 * (double)(j + 1u));
        }
    }
    WuBuAbsorbDistillCfg kcfg;
    wubu_absorb_distill_default_cfg(&kcfg);
    kcfg.temperature = 2.0;
    kcfg.alpha_repr = 0.0;
    kcfg.alpha_kl = 1.0;
    double kl = wubu_absorb_distill_grad(&kcfg, N, 1u, V, NULL, zs,
                                         &(WuBuAbsorbDistillTeacher){ NULL, zt },
                                         NULL, 1u, NULL, gz, &lr, &lk);
    CHECK(lr == 0.0 && lk >= 0.0 && fabs(kl - lk) < 1e-12,
          "KL-only loss=%.6f lk=%.6f", kl, lk);
    CHECK(kl > 0.0, "KL positive for differing logits");

    max_err = 0.0;
    for (size_t i = 0u; i < N; i++) {
        for (uint32_t j = 0u; j < V; j++) {
            double zp[N * V], zm[N * V];
            memcpy(zp, zs, sizeof(zp));
            memcpy(zm, zs, sizeof(zm));
            zp[i * V + j] += h;
            zm[i * V + j] -= h;
            double fd = (distill_kl_only_loss(&kcfg, N, V, zp, zt) -
                         distill_kl_only_loss(&kcfg, N, V, zm, zt)) / (2.0 * h);
            double e = fabs(fd - gz[i * V + j]);
            if (e > max_err) max_err = e;
        }
    }
    CHECK(max_err < 1e-6, "distill KL gradient finite-diff err=%.3e < 1e-6", max_err);

    /* Multi-teacher weight normalization and curvature re-lifting. */
    double teacher_b[2 * N * D];
    for (size_t i = 0u; i < N * D; i++) {
        teacher_b[i] = teacher[i];
        teacher_b[N * D + i] = 0.5 * teacher[i];
    }
    WuBuAbsorbDistillTeacher two[2] = {
        { teacher, NULL },
        { teacher_b + N * D, NULL }
    };
    double tw[2] = { 2.0, 2.0 };
    double gw[2] = { 1.0, 1.0 };
    double lmix = wubu_absorb_distill_grad(&rcfg, N, D, 1u, student, NULL,
                                           two, NULL, 2u, NULL, NULL, NULL, NULL);
    double lw = wubu_absorb_distill_grad(&rcfg, N, D, 1u, student, NULL,
                                         two, tw, 2u, NULL, NULL, NULL, NULL);
    (void)gw;
    CHECK(lmix >= 0.0 && fabs(lmix - lw) < 1e-9,
          "uniform == normalized equal weights (%.6f vs %.6f)", lmix, lw);

    WuBuAbsorbDistillCfg relcfg = rcfg;
    relcfg.curvature = 1.0;
    relcfg.teacher_curvature = 0.5;
    relcfg.max_norm_ratio = 0.85;
    double tball[N * D];
    for (size_t i = 0u; i < N; i++) {
        double v[D];
        for (uint32_t j = 0u; j < D; j++) v[j] = 0.1 * sin(0.3 * (double)(i + 1u) +
                                                         0.2 * (double)(j + 1u));
        CHECK(wubu_absorb_exp0(v, D, 0.5, 0.85, eps, tball + i * D) == 0,
              "teacher ball 0.5 lift");
    }
    double lrel = wubu_absorb_distill_grad(&relcfg, N, D, 1u, student, NULL,
                                           &(WuBuAbsorbDistillTeacher){ tball, NULL },
                                           NULL, 1u, NULL, NULL, NULL, NULL);
    CHECK(lrel >= 0.0 && isfinite(lrel), "teacher curvature re-lift loss=%.6f", lrel);

    /* Post-absorption KL: gradient-descent student logits toward a teacher
     * distribution and require the residual KL divergence < 0.01. */
    {
        double za[N * V], zt_abs[N * V], gza[N * V];
        memset(za, 0, sizeof(za));
        for (size_t i = 0u; i < N; i++) {
            for (uint32_t j = 0u; j < V; j++) {
                zt_abs[i * V + j] = 0.6 * cos(0.3 * (double)(i + 1u) +
                                              0.9 * (double)(j + 1u));
            }
        }
        WuBuAbsorbDistillCfg acfg;
        wubu_absorb_distill_default_cfg(&acfg);
        acfg.temperature = 1.0;
        acfg.alpha_repr = 0.0;
        acfg.alpha_kl = 1.0;
        acfg.eps = eps;
        double kl_before = 0.0, kl_after = 0.0;
        double l0 = wubu_absorb_distill_grad(&acfg, N, 1u, V, NULL, za,
                                             &(WuBuAbsorbDistillTeacher){ NULL, zt_abs },
                                             NULL, 1u, NULL, gza, NULL, &kl_before);
        CHECK(l0 >= 0.0, "absorption initial loss finite");
        for (int it = 0; it < 500; it++) {
            double l = wubu_absorb_distill_grad(&acfg, N, 1u, V, NULL, za,
                                                &(WuBuAbsorbDistillTeacher){ NULL, zt_abs },
                                                NULL, 1u, NULL, gza, NULL, &kl_after);
            if (l < 0.0) break;
            for (size_t i = 0u; i < N * V; i++) za[i] -= 0.5 * gza[i];
        }
        double lf = wubu_absorb_distill_grad(&acfg, N, 1u, V, NULL, za,
                                             &(WuBuAbsorbDistillTeacher){ NULL, zt_abs },
                                             NULL, 1u, NULL, gza, NULL, &kl_after);
        CHECK(lf >= 0.0, "absorption final loss finite");
        CHECK(kl_before > 0.01, "pre-absorption KL %.6f > 0.01", kl_before);
        CHECK(kl_after < 0.01, "post-absorption KL %.6e < 0.01", kl_after);
        printf("[metric] post_absorption_kl before=%.6f after=%.6e\n",
               kl_before, kl_after);
    }

    CHECK(wubu_absorb_distill_grad(NULL, N, D, 1u, student, NULL, two, NULL,
                                   2u, NULL, NULL, NULL, NULL) < 0.0,
          "distill NULL cfg rejected");
    WuBuAbsorbDistillCfg bad = rcfg;
    bad.temperature = 0.0;
    CHECK(wubu_absorb_distill_grad(&bad, N, D, 1u, student, NULL, two, NULL,
                                   2u, NULL, NULL, NULL, NULL) < 0.0,
          "distill zero temperature rejected");
    double badw[2] = { -1.0, 1.0 };
    CHECK(wubu_absorb_distill_grad(&rcfg, N, D, 1u, student, NULL, two, badw,
                                   2u, NULL, NULL, NULL, NULL) < 0.0,
          "distill negative teacher weight rejected");
}

/* ---------------- Test 9: contrastive InfoNCE ---------------- */
static double infonce_loss_only(const WuBuAbsorbContrastCfg *cfg,
                                size_t n, uint32_t dim, double c,
                                const double *student,
                                const double *positive,
                                const double *negative, size_t n_neg)
{
    return wubu_absorb_infonce_grad(cfg, n, dim, c, student, positive,
                                    negative, n_neg, NULL);
}

static void test_infonce(void)
{
    printf("[Test 9] hyperbolic InfoNCE loss and analytical gradients\n");
    const size_t N = 4u;
    const uint32_t D = 3u;
    const size_t NNE = 2u;
    const double eps = 1e-12;
    const double c = 0.8;

    double student[N * D], positive[N * D], negative[N * NNE * D];
    for (size_t i = 0u; i < N; i++) {
        double v[D];
        for (uint32_t j = 0u; j < D; j++) {
            v[j] = 0.1 * sin(0.4 * (double)(i + 1u) + 0.3 * (double)(j + 1u));
        }
        CHECK(wubu_absorb_exp0(v, D, c, 0.85, eps, student + i * D) == 0,
              "infonce student lift");
        for (uint32_t j = 0u; j < D; j++) {
            v[j] += 0.05;
        }
        CHECK(wubu_absorb_exp0(v, D, c, 0.85, eps, positive + i * D) == 0,
              "infonce positive lift");
        for (size_t q = 0u; q < NNE; q++) {
            double nv[D];
            for (uint32_t j = 0u; j < D; j++) {
                nv[j] = 0.1 * cos(0.5 * (double)(i + 1u) +
                                  0.4 * (double)(q + 1u) +
                                  0.2 * (double)(j + 1u));
            }
            CHECK(wubu_absorb_exp0(nv, D, c, 0.85, eps,
                                   negative + (i * NNE + q) * D) == 0,
                  "infonce negative lift");
        }
    }

    WuBuAbsorbContrastCfg cfg;
    wubu_absorb_contrast_default_cfg(&cfg);
    cfg.temperature = 0.5;
    cfg.eps = eps;

    double grad[N * D];
    double loss = wubu_absorb_infonce_grad(&cfg, N, D, c, student, positive,
                                           negative, NNE, grad);
    CHECK(loss >= 0.0 && isfinite(loss), "infonce loss=%.6f", loss);

    double h = 1e-6;
    double max_err = 0.0;
    for (size_t i = 0u; i < N; i++) {
        for (uint32_t j = 0u; j < D; j++) {
            double sp[N * D], sm[N * D];
            memcpy(sp, student, sizeof(sp));
            memcpy(sm, student, sizeof(sm));
            sp[i * D + j] += h;
            sm[i * D + j] -= h;
            double fd = (infonce_loss_only(&cfg, N, D, c, sp, positive,
                                           negative, NNE) -
                         infonce_loss_only(&cfg, N, D, c, sm, positive,
                                           negative, NNE)) / (2.0 * h);
            double e = fabs(fd - grad[i * D + j]);
            if (e > max_err) max_err = e;
        }
    }
    CHECK(max_err < 1e-6, "infonce gradient finite-diff err=%.3e < 1e-6", max_err);

    /* Zero negatives is a degenerate but valid uniform target. */
    double g0[N * D];
    double l0 = wubu_absorb_infonce_grad(&cfg, N, D, c, student, positive,
                                         NULL, 0u, g0);
    CHECK(l0 >= 0.0 && isfinite(l0), "infonce zero negatives loss=%.6f", l0);

    CHECK(wubu_absorb_infonce_grad(&cfg, N, D, c, student, positive,
                                   negative, NNE, NULL) >= 0.0,
          "infonce optional NULL gradient buffer");
    WuBuAbsorbContrastCfg bad = cfg;
    bad.temperature = 0.0;
    CHECK(wubu_absorb_infonce_grad(&bad, N, D, c, student, positive,
                                   negative, NNE, grad) == -1.0,
          "infonce zero temperature rejected");
}

/* ---------------- Test 10: relational distance stress ---------------- */
static double relational_loss_only(size_t n, uint32_t dim, double c, double eps,
                                   const double *student, const double *teacher,
                                   double *scratch)
{
    return wubu_absorb_relational_grad(n, dim, c, eps, student, teacher,
                                       scratch, NULL);
}

static void test_relational(void)
{
    printf("[Test 10] relational distance-preservation stress\n");
    const size_t N = 4u;
    const uint32_t D = 3u;
    const double eps = 1e-12;
    const double c = 1.0;

    double student[N * D], teacher[N * D];
    for (size_t i = 0u; i < N; i++) {
        double vs[D], vt[D];
        for (uint32_t j = 0u; j < D; j++) {
            vs[j] = 0.08 * sin(0.5 * (double)(i + 1u) + 0.4 * (double)(j + 1u));
            vt[j] = 0.08 * cos(0.3 * (double)(i + 1u) + 0.7 * (double)(j + 1u));
        }
        CHECK(wubu_absorb_exp0(vs, D, c, 0.85, eps, student + i * D) == 0,
              "relational student lift");
        CHECK(wubu_absorb_exp0(vt, D, c, 0.85, eps, teacher + i * D) == 0,
              "relational teacher lift");
    }

    double grad[N * D];
    double stress = 0.0;
    double loss = wubu_absorb_relational_grad(N, D, c, eps, student, teacher,
                                              grad, &stress);
    CHECK(loss >= 0.0 && isfinite(loss), "relational loss=%.6f", loss);
    CHECK(stress >= 0.0 && isfinite(stress), "normalized stress=%.6f", stress);

    double h = 1e-6;
    double max_err = 0.0;
    double ftmp[N * D];
    for (size_t i = 0u; i < N; i++) {
        for (uint32_t j = 0u; j < D; j++) {
            double sp[N * D], sm[N * D];
            memcpy(sp, student, sizeof(sp));
            memcpy(sm, student, sizeof(sm));
            sp[i * D + j] += h;
            sm[i * D + j] -= h;
            double fd = (relational_loss_only(N, D, c, eps, sp, teacher, ftmp) -
                         relational_loss_only(N, D, c, eps, sm, teacher, ftmp)) / (2.0 * h);
            double e = fabs(fd - grad[i * D + j]);
            if (e > max_err) max_err = e;
        }
    }
    CHECK(max_err < 1e-6, "relational gradient finite-diff err=%.3e < 1e-6", max_err);

    /* Identical configurations should have zero loss and zero stress. */
    double s0 = 0.0;
    double l0 = wubu_absorb_relational_grad(N, D, c, eps, student, student,
                                            grad, &s0);
    CHECK(fabs(l0) < 1e-15 && fabs(s0) < 1e-15, "relational zero loss/stress");

    /* n == 1 is valid and trivially zero. */
    double g1[D];
    double l1 = wubu_absorb_relational_grad(1u, D, c, eps, student, teacher,
                                            g1, NULL);
    CHECK(l1 == 0.0, "relational n=1 zero");
    CHECK(wubu_absorb_relational_grad(0u, D, c, eps, student, teacher,
                                      grad, NULL) == -1.0,
          "relational n=0 rejected");
}

/* ---------------- Test 11: progressive graft ---------------- */
static double weight_mean_loss(const double *w, size_t n)
{
    double s = 0.0;
    for (size_t i = 0u; i < n; i++) s += w[i];
    return s;
}

static void test_graft(void)
{
    printf("[Test 11] progressive ball-grafting schedule, replay and guard\n");
    const size_t N = 8u;
    const uint32_t D = 4u;
    const double eps = 1e-12;

    WuBuAbsorbGraftCfg cfg;
    wubu_absorb_graft_default_cfg(&cfg);
    cfg.c_start = 0.5;
    cfg.c_end = 1.5;
    cfg.warmup_steps = 4u;
    cfg.total_steps = 8u;
    cfg.replay_fraction = 0.5;
    cfg.lr = 0.2;
    cfg.forget_tol = 1e-3;
    cfg.max_norm_ratio = 0.85;
    cfg.eps = eps;
    cfg.seed = 12345u;

    double c0 = 0.0, r0 = 0.0, c4 = 0.0, r4 = 0.0, c8 = 0.0, r8 = 0.0;
    CHECK(wubu_absorb_graft_schedule(&cfg, 0u, &c0, &r0) == 0, "schedule step 0");
    CHECK(wubu_absorb_graft_schedule(&cfg, 4u, &c4, &r4) == 0, "schedule step 4");
    CHECK(wubu_absorb_graft_schedule(&cfg, 8u, &c8, &r8) == 0, "schedule step 8");
    CHECK(fabs(c0 - cfg.c_start) < 1e-12, "c(0)=%.6f", c0);
    CHECK(fabs(c8 - cfg.c_end) < 1e-9, "c(end)=%.6f", c8);
    CHECK(c4 > c0 && c4 < c8, "geometric curvature monotonic c4=%.6f", c4);
    CHECK(r0 > 0.0 && r0 < r4 && fabs(r4 - 1.0) < 1e-12,
          "radius warmup ramp r0=%.4f r4=%.4f", r0, r4);
    CHECK(r8 == 1.0, "radius stays at 1");

    /* Zero warmup returns full radius from step zero. */
    WuBuAbsorbGraftCfg now = cfg;
    now.warmup_steps = 0u;
    double nw_c = 0.0, nw_r = 0.0;
    CHECK(wubu_absorb_graft_schedule(&now, 0u, &nw_c, &nw_r) == 0 &&
          nw_r == 1.0, "warmup=0 => radius=1");

    double anchors[N * D], student[N * D];
    for (size_t i = 0u; i < N; i++) {
        double v[D], w[D];
        for (uint32_t j = 0u; j < D; j++) {
            v[j] = 0.1 * sin(0.4 * (double)(i + 1u) + 0.2 * (double)(j + 1u));
            w[j] = v[j] + 0.02 * cos(0.3 * (double)(i + 1u));
        }
        CHECK(wubu_absorb_exp0(v, D, cfg.c_start, cfg.max_norm_ratio, eps,
                               anchors + i * D) == 0, "graft anchor lift");
        CHECK(wubu_absorb_exp0(w, D, cfg.c_start, cfg.max_norm_ratio, eps,
                               student + i * D) == 0, "graft student lift");
    }

    WuBuAbsorbGraftState st;
    CHECK(wubu_absorb_graft_init(&st, N, D, anchors, student, &cfg) == 0,
          "graft init succeeds");
    CHECK(st.n_anchors == N && st.dim == D && st.step == 0u,
          "graft state initialized");
    CHECK(st.replay_weights != NULL, "replay weights allocated");
    CHECK(weight_mean_loss(st.replay_weights, N) > 0.0,
          "replay weights positive");

    /* Deterministic replay: exactly ceil(fraction*N)=4 anchors positive. */
    size_t nonzero = 0u;
    for (size_t i = 0u; i < N; i++) {
        if (st.replay_weights[i] > 0.0) nonzero++;
    }
    CHECK(nonzero == 4u, "replay subset size=%zu (expected 4)", nonzero);

    double init_loss = wubu_absorb_anchor_loss(st.student, st.anchors,
                                               st.replay_weights, N, D,
                                               cfg.c_start, eps, 0u);
    CHECK(fabs(init_loss - st.anchor_loss) < 1e-12, "init anchor loss stored");

    /* Step with targets equal to anchors should be accepted. */
    bool accepted = false;
    double lb = 0.0, la = 0.0;
    CHECK(wubu_absorb_graft_step(&st, &cfg, anchors, N, &accepted, &lb, &la) == 0,
          "graft step succeeds");
    CHECK(accepted && st.accepted_steps == 1u && st.rejected_steps == 0u,
          "improving graft accepted (%.6f -> %.6f)", lb, la);
    CHECK(la <= lb + cfg.forget_tol, "accepted loss within tolerance");
    CHECK(st.step == 1u, "step counter advanced");
    CHECK(st.best_anchor_loss <= st.anchor_loss + 1e-15, "best loss tracked");

    /* Step with far-away targets should be rejected and rolled back. */
    WuBuAbsorbGraftCfg fullcfg = cfg;
    fullcfg.replay_fraction = 1.0;
    fullcfg.lr = 1.0;
    fullcfg.forget_tol = 0.0;
    WuBuAbsorbGraftState fst;
    CHECK(wubu_absorb_graft_init(&fst, N, D, anchors, student, &fullcfg) == 0,
          "full-replay graft init succeeds");
    double far[N * D];
    for (size_t i = 0u; i < N * D; i++) far[i] = 0.0;
    for (size_t i = 0u; i < N; i++) {
        double v[D];
        for (uint32_t j = 0u; j < D; j++) v[j] = 0.95;
        (void)wubu_absorb_exp0(v, D, fst.curvature, fullcfg.max_norm_ratio, eps,
                               far + i * D);
    }
    double before_student[N * D];
    memcpy(before_student, fst.student, sizeof(before_student));
    bool accepted2 = true;
    CHECK(wubu_absorb_graft_step(&fst, &fullcfg, far, N, &accepted2, &lb, &la) == 0,
          "far graft step succeeds");
    CHECK(!accepted2 && fst.rejected_steps == 1u,
          "regressing graft rejected (%.6f -> %.6f)", lb, la);
    CHECK(fabs(la - lb) < 1e-12, "rejected step reports rollback loss");
    double restore_diff = 0.0;
    for (size_t i = 0u; i < N * D; i++) {
        double d = fabs(fst.student[i] - before_student[i]);
        if (d > restore_diff) restore_diff = d;
    }
    CHECK(restore_diff < 1e-12, "rejected step restores student");
    wubu_absorb_graft_free(&fst);

    /* Anchor loss: zero when student == anchors, with shifted weights. */
    double zl = wubu_absorb_anchor_loss(anchors, anchors, st.replay_weights,
                                        N, D, cfg.c_start, eps, 3u);
    CHECK(fabs(zl) < 1e-15, "anchor loss zero for identical points");

    wubu_absorb_graft_free(&st);
    CHECK(st.anchors == NULL && st.student == NULL && st.replay_weights == NULL,
          "graft free clears state");

    WuBuAbsorbGraftCfg bad = cfg;
    bad.total_steps = 0u;
    CHECK(wubu_absorb_graft_schedule(&bad, 0u, &c0, &r0) == -1,
          "schedule total_steps=0 rejected");
    bad = cfg;
    bad.replay_fraction = 0.0;
    CHECK(wubu_absorb_graft_init(&st, N, D, anchors, student, &bad) == -1,
          "graft replay_fraction=0 rejected");
}

/* ---------------- Test 12: built-in selftest + invariants ---------------- */
static void test_selftest_and_invariants(void)
{
    printf("[Test 12] built-in selftest and invalid-argument invariants\n");
    CHECK(wubu_absorb_selftest() == 0, "wubu_absorb_selftest passes");
}

int main(void)
{
    test_geometry_exp_log();
    test_geometry_dist_grad();
    test_geometry_mobius();
    test_geometry_frechet();
    test_align_and_apply();
    test_cka();
    test_gate();
    test_distill();
    test_infonce();
    test_relational();
    test_graft();
    test_selftest_and_invariants();

    printf("\n=== Plato Absorb Test Summary: %d passed, %d failed ===\n",
           g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
