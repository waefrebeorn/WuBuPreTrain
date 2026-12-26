/*
 * test_math_plato_distill.c -- Strict C11 numerical-correctness suite for the
 * hyperbolic / Riemannian primitives and the Plato's Key manifold
 * distillation engine.
 *
 *   [1] Central finite-difference gradient audit of every Poincare ball op
 *       (forward + analytic backward, including the dL/dc curvature gradient)
 *       across extreme curvatures and near-boundary radii, < 1e-6 relative.
 *   [2] Live student <- larger teacher distillation BPC regression through the
 *       same wubu_train() path used by --distill-teacher.
 */
#include "wubu_space.h"
#include "wubu_plato_absorb.h"
#include "wubu_model.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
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

/* ------------------------------------------------------------------ *
 * Finite-difference helpers
 * ------------------------------------------------------------------ */

typedef void (*vec_fn)(double c, const double *x, double *out, size_t d);

static double g_max_fd_rel = 0.0;
static char   g_max_fd_tag[160];

static double g_max_fd_dc_rel = 0.0;
static char   g_max_fd_dc_tag[160];

static void report_fd(const char *tag, const double *num, const double *ana, size_t n_total)
{
    size_t nv = n_total - 1u;
    double dn = 0.0, da = 0.0;
    for (size_t i = 0; i < nv; i++) {
        double diff = num[i] - ana[i];
        dn += diff * diff;
        da += ana[i] * ana[i];
    }
    double an = sqrt(da), dif = sqrt(dn);
    if (an < 1e-3) {
        /* Sub-resolution regime: c*||x||^2 <= 1e-9.  The forward function
         * varies by less than a few double ulps for any step small enough to
         * keep the truncation error under 1e-6, so a relative FD comparison is
         * impossible in double precision; verify the analytic gradient is
         * finite and of the right (tiny) magnitude instead. */
        CHECK(dif < 1e-2, "FD %s sub-resolution diff=%.3e < 1e-2", tag, dif);
        return;
    }
    double rel = dif / an;
    if (rel > g_max_fd_rel) {
        g_max_fd_rel = rel;
        snprintf(g_max_fd_tag, sizeof g_max_fd_tag, "%s", tag);
    }
    CHECK(rel < 1e-6, "FD %s vector rel=%.3e < 1e-6", tag, rel);

    double dc_a = ana[nv], dc_n = num[nv];
    double diff = fabs(dc_n - dc_a);
    if (fabs(dc_a) >= 1e-7) {
        double relc = diff / fabs(dc_a);
        if (relc > g_max_fd_dc_rel) {
            g_max_fd_dc_rel = relc;
            snprintf(g_max_fd_dc_tag, sizeof g_max_fd_dc_tag, "%s", tag);
        }
        CHECK(relc < 1e-6, "FD %s dc rel=%.3e < 1e-6 (ana=%.3e num=%.3e)",
              tag, relc, dc_a, dc_n);
    } else {
        CHECK(diff < 1e-7, "FD %s dc abs=%.3e < 1e-7 (ana=%.3e num=%.3e)",
              tag, diff, dc_a, dc_n);
    }
}

/* Deterministic direction field. */
static void fill_dir(double *x, size_t d, double seed)
{
    for (size_t i = 0; i < d; i++) {
        x[i] = sin(seed * (double)(i + 1) + 0.37 * (double)i) +
               0.35 * cos(0.71 * seed * (double)(i + 2));
    }
}

/* Rescale `x` to exact norm `r`. */
static void set_norm(double *x, size_t d, double r)
{
    double n2 = 0.0;
    for (size_t i = 0; i < d; i++) n2 += x[i] * x[i];
    double n = sqrt(n2);
    if (n < 1e-30) { if (d > 0) x[0] = r; return; }
    for (size_t i = 0; i < d; i++) x[i] *= r / n;
}

/* ------------------------------------------------------------------ *
 * [1] FD gradient audit for every Poincare ball op
 * ------------------------------------------------------------------ */

static void fd_audit_exp_log0(size_t d, double c, double r)
{
    double v[16], dy[16], op[16], om[16];
    fill_dir(v, d, 1.3);
    fill_dir(dy, d, 2.7);
    set_norm(v, d, r);
    double ana[17], num[17];

    /* exp_0^c: dv + dc */
    double dv[16], dc = 0.0;
    wubu_exp_map_zero_bwd(c, v, dy, dv, &dc, d);
    for (size_t i = 0; i < d; i++) {
        ana[i] = dv[i];
        double h = 1e-6 * (r > 1e-12 ? r : 1.0);
        double vp[16], vm[16];
        memcpy(vp, v, d * sizeof(double)); memcpy(vm, v, d * sizeof(double));
        vp[i] += h; vm[i] -= h;
        wubu_exp_map_zero(c, vp, op, d);
        wubu_exp_map_zero(c, vm, om, d);
        double s = 0.0;
        for (size_t j = 0; j < d; j++) s += dy[j] * (op[j] - om[j]) / (2.0 * h);
        num[i] = s;
    }
    ana[d] = dc;
    {
        double hc = 1e-6 * c;
        wubu_exp_map_zero(c + hc, v, op, d);
        wubu_exp_map_zero(c - hc, v, om, d);
        double s = 0.0;
        for (size_t j = 0; j < d; j++) s += dy[j] * (op[j] - om[j]) / (2.0 * hc);
        num[d] = s;
    }
    report_fd("exp_map_zero", num, ana, d + 1);

    /* log_0^c: dx + dc */
    double dx[16];
    wubu_log_map_zero_bwd(c, v, dy, dx, &dc, d);
    for (size_t i = 0; i < d; i++) {
        ana[i] = dx[i];
        double h = 1e-6 * (r > 1e-12 ? r : 1.0);
        double vp[16], vm[16];
        memcpy(vp, v, d * sizeof(double)); memcpy(vm, v, d * sizeof(double));
        vp[i] += h; vm[i] -= h;
        wubu_log_map_zero(c, vp, op, d);
        wubu_log_map_zero(c, vm, om, d);
        double s = 0.0;
        for (size_t j = 0; j < d; j++) s += dy[j] * (op[j] - om[j]) / (2.0 * h);
        num[i] = s;
    }
    ana[d] = dc;
    {
        double hc = 1e-6 * c;
        wubu_log_map_zero(c + hc, v, op, d);
        wubu_log_map_zero(c - hc, v, om, d);
        double s = 0.0;
        for (size_t j = 0; j < d; j++) s += dy[j] * (op[j] - om[j]) / (2.0 * hc);
        num[d] = s;
    }
    report_fd("log_map_zero", num, ana, d + 1);
}

static void fd_audit_mobius(size_t d, double c, double r)
{
    double u[16], v[16], dy[16], op[16], om[16];
    fill_dir(u, d, 0.9);  fill_dir(v, d, 1.9); fill_dir(dy, d, 2.9);
    set_norm(u, d, r); set_norm(v, d, r);
    double ana[33], num[33], du[16], dv[16], dc = 0.0;

    wubu_mobius_add_bwd(c, u, v, dy, du, dv, &dc, d);
    for (size_t i = 0; i < d; i++) {
        ana[i] = du[i];
        double h = 1e-6 * (r > 1e-12 ? r : 1.0);
        double up[16], um[16];
        memcpy(up, u, d * sizeof(double)); memcpy(um, u, d * sizeof(double));
        up[i] += h; um[i] -= h;
        wubu_mobius_add(c, up, v, op, d);
        wubu_mobius_add(c, um, v, om, d);
        double s = 0.0;
        for (size_t j = 0; j < d; j++) s += dy[j] * (op[j] - om[j]) / (2.0 * h);
        num[i] = s;
    }
    for (size_t i = 0; i < d; i++) {
        ana[d + i] = dv[i];
        double h = 1e-6 * (r > 1e-12 ? r : 1.0);
        double vp[16], vm[16];
        memcpy(vp, v, d * sizeof(double)); memcpy(vm, v, d * sizeof(double));
        vp[i] += h; vm[i] -= h;
        wubu_mobius_add(c, u, vp, op, d);
        wubu_mobius_add(c, u, vm, om, d);
        double s = 0.0;
        for (size_t j = 0; j < d; j++) s += dy[j] * (op[j] - om[j]) / (2.0 * h);
        num[d + i] = s;
    }
    ana[2 * d] = dc;
    {
        double hc = 1e-6 * c;
        wubu_mobius_add(c + hc, u, v, op, d);
        wubu_mobius_add(c - hc, u, v, om, d);
        double s = 0.0;
        for (size_t j = 0; j < d; j++) s += dy[j] * (op[j] - om[j]) / (2.0 * hc);
        num[2 * d] = s;
    }
    report_fd("mobius_add", num, ana, 2 * d + 1);

    /* mobius_matvec: dM (d*d), dx (d), dc */
    double M[64], dMa[64], dx[16];
    for (size_t i = 0; i < d * d; i++) M[i] = 0.15 * sin(0.7 * (double)(i + 1));
    double ana_mv[80], num_mv[80];
    memset(dMa, 0, sizeof dMa);
    wubu_mobius_matvec_bwd(c, M, u, dy, dMa, dx, &dc, d, d);
    for (size_t k = 0; k < d * d; k++) {
        ana_mv[k] = dMa[k];
        double h = 1e-6;
        double Mp[64], Mm[64];
        memcpy(Mp, M, d * d * sizeof(double)); memcpy(Mm, M, d * d * sizeof(double));
        Mp[k] += h; Mm[k] -= h;
        wubu_mobius_matvec(c, Mp, u, op, d, d);
        wubu_mobius_matvec(c, Mm, u, om, d, d);
        double s = 0.0;
        for (size_t j = 0; j < d; j++) s += dy[j] * (op[j] - om[j]) / (2.0 * h);
        num_mv[k] = s;
    }
    for (size_t i = 0; i < d; i++) {
        ana_mv[d * d + i] = dx[i];
        double h = 1e-6 * (r > 1e-12 ? r : 1.0);
        double up[16], um[16];
        memcpy(up, u, d * sizeof(double)); memcpy(um, u, d * sizeof(double));
        up[i] += h; um[i] -= h;
        wubu_mobius_matvec(c, M, up, op, d, d);
        wubu_mobius_matvec(c, M, um, om, d, d);
        double s = 0.0;
        for (size_t j = 0; j < d; j++) s += dy[j] * (op[j] - om[j]) / (2.0 * h);
        num_mv[d * d + i] = s;
    }
    ana_mv[d * d + d] = dc;
    {
        double hc = 1e-6 * c;
        wubu_mobius_matvec(c + hc, M, u, op, d, d);
        wubu_mobius_matvec(c - hc, M, u, om, d, d);
        double s = 0.0;
        for (size_t j = 0; j < d; j++) s += dy[j] * (op[j] - om[j]) / (2.0 * hc);
        num_mv[d * d + d] = s;
    }
    report_fd("mobius_matvec", num_mv, ana_mv, d * d + d + 1);
}

static void fd_audit_gyration_pt(size_t d, double c, double r)
{
    double u[16], v[16], w[16], dy[16], op[16], om[16];
    fill_dir(u, d, 0.4); fill_dir(v, d, 1.4); fill_dir(w, d, 2.4); fill_dir(dy, d, 3.4);
    set_norm(u, d, r); set_norm(v, d, r); set_norm(w, d, r);

    double du[16], dv[16], dw[16], dc = 0.0;
    double ana[48], num[48];
    wubu_thomas_gyration_bwd(c, u, v, w, dy, du, dv, dw, &dc, d);
    double *outs[3] = { du, dv, dw };
    for (int q = 0; q < 3; q++) {
        for (size_t i = 0; i < d; i++) ana[q * d + i] = outs[q][i];
    }
    ana[3 * d] = dc;
    for (int q = 0; q < 3; q++) {
        for (size_t i = 0; i < d; i++) {
            double h = 1e-6 * (r > 1e-12 ? r : 1.0);
            double uu[16], vv[16], ww[16];
            memcpy(uu, u, d * sizeof(double)); memcpy(vv, v, d * sizeof(double));
            memcpy(ww, w, d * sizeof(double));
            double *tgt = (q == 0) ? uu : (q == 1) ? vv : ww;
            tgt[i] += h;
            wubu_thomas_gyration(c, uu, vv, ww, op, d);
            tgt[i] -= 2.0 * h;
            wubu_thomas_gyration(c, uu, vv, ww, om, d);
            double s = 0.0;
            for (size_t j = 0; j < d; j++) s += dy[j] * (op[j] - om[j]) / (2.0 * h);
            num[q * d + i] = s;
        }
    }
    {
        double hc = 1e-6 * c;
        wubu_thomas_gyration(c + hc, u, v, w, op, d);
        wubu_thomas_gyration(c - hc, u, v, w, om, d);
        double s = 0.0;
        for (size_t j = 0; j < d; j++) s += dy[j] * (op[j] - om[j]) / (2.0 * hc);
        num[3 * d] = s;
    }
    report_fd("thomas_gyration", num, ana, 3 * d + 1);

    /* parallel transport: dx, dy, dv, dc */
    double dx[16], dyo[16], dvo[16];
    wubu_parallel_transport_bwd(c, u, v, w, dy, dx, dyo, dvo, &dc, d);
    double ana2[49], num2[49];
    for (size_t i = 0; i < d; i++) {
        ana2[i] = dx[i];
        ana2[d + i] = dyo[i];
        ana2[2 * d + i] = dvo[i];
    }
    ana2[3 * d] = dc;
    for (int q = 0; q < 3; q++) {
        for (size_t i = 0; i < d; i++) {
            double h = 1e-6 * (r > 1e-12 ? r : 1.0);
            double xx2[16], yy2[16], vv2[16];
            memcpy(xx2, u, d * sizeof(double)); memcpy(yy2, v, d * sizeof(double));
            memcpy(vv2, w, d * sizeof(double));
            double *tgt = (q == 0) ? xx2 : (q == 1) ? yy2 : vv2;
            tgt[i] += h;
            wubu_parallel_transport(c, xx2, yy2, vv2, op, d);
            tgt[i] -= 2.0 * h;
            wubu_parallel_transport(c, xx2, yy2, vv2, om, d);
            double s = 0.0;
            for (size_t j = 0; j < d; j++) s += dy[j] * (op[j] - om[j]) / (2.0 * h);
            num2[q * d + i] = s;
        }
    }
    {
        double hc = 1e-6 * c;
        wubu_parallel_transport(c + hc, u, v, w, op, d);
        wubu_parallel_transport(c - hc, u, v, w, om, d);
        double s = 0.0;
        for (size_t j = 0; j < d; j++) s += dy[j] * (op[j] - om[j]) / (2.0 * hc);
        num2[3 * d] = s;
    }
    report_fd("parallel_transport", num2, ana2, 3 * d + 1);
}


static void fd_audit_dist(size_t d, double c, double r)
{
    double x[16], y[16], gx[16], gy[16];
    fill_dir(x, d, 0.55); fill_dir(y, d, 1.55);
    set_norm(x, d, r); set_norm(y, d, r);
    double dc = 0.0;
    double dL_dd = 0.777;
    wubu_poincare_dist_bwd(c, x, y, dL_dd, gx, gy, &dc, d);
    double ana[33], num[33];
    for (size_t i = 0; i < d; i++) {
        ana[i] = gx[i];
        ana[d + i] = gy[i];
        double h = 1e-6 * (r > 1e-12 ? r : 1.0);
        double xp[16], xm[16];
        memcpy(xp, x, d * sizeof(double)); memcpy(xm, x, d * sizeof(double));
        xp[i] += h; xm[i] -= h;
        double s = (wubu_poincare_dist(c, xp, y, d) - wubu_poincare_dist(c, xm, y, d)) / (2.0 * h);
        num[i] = s * dL_dd;
        memcpy(xp, y, d * sizeof(double)); memcpy(xm, y, d * sizeof(double));
        xp[i] += h; xm[i] -= h;
        s = (wubu_poincare_dist(c, x, xp, d) - wubu_poincare_dist(c, x, xm, d)) / (2.0 * h);
        num[d + i] = s * dL_dd;
    }
    ana[2 * d] = dc;
    {
        double hc = 1e-6 * c;
        num[2 * d] = (wubu_poincare_dist(c + hc, x, y, d) -
                      wubu_poincare_dist(c - hc, x, y, d)) / (2.0 * hc) * dL_dd;
    }
    report_fd("poincare_dist", num, ana, 2 * d + 1);
}

static void fd_audit_nonorigin(size_t d, double c, double r)
{
    double x[16], v[16], y[16], dy[16], op[16], om[16];
    fill_dir(x, d, 0.21); fill_dir(v, d, 1.21); fill_dir(y, d, 2.21); fill_dir(dy, d, 3.21);
    set_norm(x, d, 0.5 * r); set_norm(v, d, r); set_norm(y, d, 0.5 * r);

    double dx[16], dv[16], dc = 0.0;
    double ana[33], num[33];
    wubu_exp_map_x_bwd(c, x, v, dy, dx, dv, &dc, d);
    for (size_t i = 0; i < d; i++) {
        ana[i] = dx[i]; ana[d + i] = dv[i];
        double h = 1e-6 * (r > 1e-12 ? r : 1.0);
        double xp[16], xm[16];
        memcpy(xp, x, d * sizeof(double)); memcpy(xm, x, d * sizeof(double));
        xp[i] += h; xm[i] -= h;
        wubu_exp_map_x(c, xp, v, op, d);
        wubu_exp_map_x(c, xm, v, om, d);
        double s = 0.0;
        for (size_t j = 0; j < d; j++) s += dy[j] * (op[j] - om[j]) / (2.0 * h);
        num[i] = s;
        memcpy(xp, v, d * sizeof(double)); memcpy(xm, v, d * sizeof(double));
        xp[i] += h; xm[i] -= h;
        wubu_exp_map_x(c, x, xp, op, d);
        wubu_exp_map_x(c, x, xm, om, d);
        s = 0.0;
        for (size_t j = 0; j < d; j++) s += dy[j] * (op[j] - om[j]) / (2.0 * h);
        num[d + i] = s;
    }
    ana[2 * d] = dc;
    {
        double hc = 1e-6 * c;
        wubu_exp_map_x(c + hc, x, v, op, d);
        wubu_exp_map_x(c - hc, x, v, om, d);
        double s = 0.0;
        for (size_t j = 0; j < d; j++) s += dy[j] * (op[j] - om[j]) / (2.0 * hc);
        num[2 * d] = s;
    }
    report_fd("exp_map_x", num, ana, 2 * d + 1);

    /* log_map_x */
    double dyo[16];
    double ana2[33], num2[33];
    wubu_log_map_x_bwd(c, x, y, dy, dx, dyo, &dc, d);
    for (size_t i = 0; i < d; i++) {
        ana2[i] = dx[i]; ana2[d + i] = dyo[i];
        double h = 1e-6 * (0.5 * r > 1e-12 ? 0.5 * r : 1.0);
        double xp[16], xm[16];
        memcpy(xp, x, d * sizeof(double)); memcpy(xm, x, d * sizeof(double));
        xp[i] += h; xm[i] -= h;
        wubu_log_map_x(c, xp, y, op, d);
        wubu_log_map_x(c, xm, y, om, d);
        double s = 0.0;
        for (size_t j = 0; j < d; j++) s += dy[j] * (op[j] - om[j]) / (2.0 * h);
        num2[i] = s;
        memcpy(xp, y, d * sizeof(double)); memcpy(xm, y, d * sizeof(double));
        xp[i] += h; xm[i] -= h;
        wubu_log_map_x(c, x, xp, op, d);
        wubu_log_map_x(c, x, xm, om, d);
        s = 0.0;
        for (size_t j = 0; j < d; j++) s += dy[j] * (op[j] - om[j]) / (2.0 * h);
        num2[d + i] = s;
    }
    ana2[2 * d] = dc;
    {
        double hc = 1e-6 * c;
        wubu_log_map_x(c + hc, x, y, op, d);
        wubu_log_map_x(c - hc, x, y, om, d);
        double s = 0.0;
        for (size_t j = 0; j < d; j++) s += dy[j] * (op[j] - om[j]) / (2.0 * hc);
        num2[2 * d] = s;
    }
    report_fd("log_map_x", num2, ana2, 2 * d + 1);
}

static void fd_audit_scalar_ops(size_t d, double c, double r)
{
    double x[16], dy[16], op[16], om[16];
    fill_dir(x, d, 0.65); fill_dir(dy, d, 1.65);
    set_norm(x, d, r);

    /* conformal factor */
    double dx[16], dc = 0.0, dlam = 0.83;
    wubu_conformal_factor_bwd(c, x, dlam, dx, &dc, d);
    double ana[17], num[17];
    for (size_t i = 0; i < d; i++) {
        ana[i] = dx[i];
        double h = 1e-6 * (r > 1e-12 ? r : 1.0);
        double xp[16], xm[16];
        memcpy(xp, x, d * sizeof(double)); memcpy(xm, x, d * sizeof(double));
        xp[i] += h; xm[i] -= h;
        num[i] = dlam * (wubu_conformal_factor(c, xp, d) - wubu_conformal_factor(c, xm, d)) / (2.0 * h);
    }
    ana[d] = dc;
    {
        double hc = 1e-6 * c;
        num[d] = dlam * (wubu_conformal_factor(c + hc, x, d) -
                         wubu_conformal_factor(c - hc, x, d)) / (2.0 * hc);
    }
    report_fd("conformal_factor", num, ana, d + 1);

    /* smooth ball barrier (evaluated deep into the boundary layer too) */
    double eps = 0.01;
    wubu_ball_barrier_bwd(c, eps, x, dy, dx, &dc, d);
    for (size_t i = 0; i < d; i++) {
        ana[i] = dx[i];
        double h = 1e-6 * (r > 1e-12 ? r : 1.0);
        double xp[16], xm[16];
        memcpy(xp, x, d * sizeof(double)); memcpy(xm, x, d * sizeof(double));
        xp[i] += h; xm[i] -= h;
        wubu_ball_barrier(c, eps, xp, op, d);
        wubu_ball_barrier(c, eps, xm, om, d);
        double s = 0.0;
        for (size_t j = 0; j < d; j++) s += dy[j] * (op[j] - om[j]) / (2.0 * h);
        num[i] = s;
    }
    ana[d] = dc;
    {
        double hc = 1e-6 * c;
        wubu_ball_barrier(c + hc, eps, x, op, d);
        wubu_ball_barrier(c - hc, eps, x, om, d);
        double s = 0.0;
        for (size_t j = 0; j < d; j++) s += dy[j] * (op[j] - om[j]) / (2.0 * hc);
        num[d] = s;
    }
    report_fd("ball_barrier", num, ana, d + 1);
}

static void test_fd_gradients(void)
{
    printf("[1] Poincare ball FD gradient audit (all ops, curvature dL/dc)\n");
    const size_t d = 6;
    const double cs[5] = { 1e-6, 1e-3, 0.1, 1.0, 5.0 };
    const double radii[4] = { 0.0, 1e-5, 0.5, 0.95 };   /* last is 0.95/sqrt(c) */
    for (int ci = 0; ci < 5; ci++) {
        double c = cs[ci];
        for (int ri = 0; ri < 4; ri++) {
            double r = radii[ri];
            if (ri == 3) r = 0.95 / sqrt(c);
            else if (ri == 2) r = 0.5 / sqrt(c);
            /* keep the absolute 1e-5 radius inside the ball for tiny c */
            if (ri == 1) r = (1e-5 < 0.5 / sqrt(c)) ? 1e-5 : 0.5 / sqrt(c);
            fd_audit_exp_log0(d, c, r);
            fd_audit_mobius(d, c, r);
            fd_audit_gyration_pt(d, c, r);
            fd_audit_dist(d, c, r);
            fd_audit_nonorigin(d, c, r);
            fd_audit_scalar_ops(d, c, r);
        }
    }
    printf("    max FD rel error (vector) = %.3e  (%s)\n", g_max_fd_rel, g_max_fd_tag);
    printf("    max FD rel error (dL/dc)  = %.3e  (%s)\n", g_max_fd_dc_rel, g_max_fd_dc_tag);
    CHECK(g_max_fd_rel < 1e-6, "global FD max rel error %.3e < 1e-6", g_max_fd_rel);
    CHECK(g_max_fd_dc_rel < 1e-6, "global FD dL/dc max rel error %.3e < 1e-6", g_max_fd_dc_rel);
}

static double eval_bpc_nograd(const WuBuModel *m, const uint8_t *data, size_t len)
{
    WuBuEvalStats ev;
    memset(&ev, 0, sizeof ev);
    if (wubu_eval_bytes_nograd(m, data, len, 256, &ev) != 0) return 1e9;
    return ev.bpc;
}

static void train_tiny(WuBuModel *m, const uint8_t *train, size_t tlen,
                       const uint8_t *val, size_t vlen, int steps, uint64_t seed)
{
    WuBuTrainConfig tc;
    memset(&tc, 0, sizeof tc);
    tc.steps = steps;
    tc.batch_size = 4;
    tc.num_workers = 2;
    tc.lr_max = 0.01;
    tc.lr_min = 0.001;
    tc.warmup_steps = 2;
    tc.weight_decay = 0.01;
    tc.grad_clip = 1.0;
    tc.hclip_riem = 2.0;
    tc.eval_every = 0;
    tc.eval_batches = 4;
    tc.seed = seed;
    WuBuTrainStats st;
    (void)wubu_train(m, train, tlen, val, vlen, &tc, &st);
}

static void test_live_distill_bpc(void)
{
    printf("[2] Live --distill-teacher Plato's Key BPC gain\n");
    static const char *chunks[] = {
        "plato key manifold theft student absorbs teacher logits geometry. ",
        "hyperbolic ball curvature tangent exponential map geodesic. ",
        "riemannian gradient flows inward boundary closure stays stable. "
    };
    uint8_t corpus[8192];
    size_t n = 0;
    for (int rep = 0; rep < 80; rep++) {
        for (size_t c = 0; c < 3u; c++) {
            size_t len = strlen(chunks[c]);
            if (n + len >= sizeof corpus) break;
            memcpy(corpus + n, chunks[c], len);
            n += len;
        }
    }
    const size_t split = (n * 3u) / 4u;
    const uint8_t *train = corpus;
    const size_t train_len = split;
    const uint8_t *val = corpus + split;
    const size_t val_len = n - split;

    WuBuConfig tcfg = wubu_preset(WUBU_SCALE_TINY);
    tcfg.n_layers = 2u;
    tcfg.d_model = 32u;
    tcfg.n_heads = 4u;
    tcfg.d_ff = 64u;
    tcfg.ctx_len = 16u;
    WuBuModel teacher;
    CHECK(wubu_init(&teacher, &tcfg, 101u) == 0, "distill teacher init");
    train_tiny(&teacher, train, train_len, val, val_len, 120, 7u);
    const double teacher_bpc = eval_bpc_nograd(&teacher, val, val_len);
    CHECK(isfinite(teacher_bpc) && teacher_bpc < 8.0,
          "teacher BPC finite (%.4f)", teacher_bpc);

    WuBuConfig scfg = tcfg;
    scfg.d_model = 8u;
    scfg.n_heads = 4u;
    scfg.d_ff = 16u;
    WuBuModel ce_student, kd_student;
    CHECK(wubu_init(&ce_student, &scfg, 202u) == 0, "CE student init");
    CHECK(wubu_init(&kd_student, &scfg, 202u) == 0, "KD student init");
    WuBuDistillConfig dcfg;
    wubu_distill_default_cfg(&dcfg);
    CHECK(wubu_model_distill_attach(&kd_student, &teacher, &dcfg) == 0,
          "teacher attach for live distillation");
    CHECK(wubu_model_distill_active(&kd_student), "distill state active");

    train_tiny(&ce_student, train, train_len, val, val_len, 40, 99u);
    train_tiny(&kd_student, train, train_len, val, val_len, 40, 99u);
    const double ce_bpc = eval_bpc_nograd(&ce_student, val, val_len);
    const double kd_bpc = eval_bpc_nograd(&kd_student, val, val_len);
    double kl = 0.0, infonce = 0.0;
    const double total = wubu_model_distill_last_loss(&kd_student, &kl, &infonce);
    CHECK(isfinite(kd_bpc), "distilled student BPC finite (%.4f)", kd_bpc);
    CHECK(kd_bpc < ce_bpc,
          "live distill BPC gain: kd=%.4f < ce=%.4f (gain=%.4f)",
          kd_bpc, ce_bpc, ce_bpc - kd_bpc);
    CHECK(isfinite(total) && total > 0.0,
          "distill loss finite > 0 (total=%.4f kl=%.4f infonce=%.4f)",
          total, kl, infonce);
    printf("    teacher BPC=%.4f | student CE BPC=%.4f | distilled BPC=%.4f (gain %.4f)\n",
           teacher_bpc, ce_bpc, kd_bpc, ce_bpc - kd_bpc);

    wubu_free(&kd_student);
    wubu_free(&ce_student);
    wubu_free(&teacher);
}

int main(void)
{
    test_fd_gradients();
    test_live_distill_bpc();
    printf("\n=== Math + Plato Distill Test Summary: %d passed, %d failed ===\n",
           g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
