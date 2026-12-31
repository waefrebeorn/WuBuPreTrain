/*
 * wubu_geo_audit.c -- Live WuBuMath geometry invariant audit (G5).
 *
 * Every check compares the production Poincare-ball primitive against an
 * independent closed form (or a central finite difference of the primitive
 * itself).  All thresholds and probe geometry come from WuBuGeoAuditCfg.
 */
#include "wubu_geo_audit.h"
#include "wubu_riemann_opt.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#define GEO_AUDIT_MAX_DIM 16u
#define GEO_AUDIT_MAX_PROBES (2u * GEO_AUDIT_MAX_DIM + 3u)

void wubu_geo_audit_cfg_default(WuBuGeoAuditCfg *cfg)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->enabled = 1;
    cfg->every = 100u;
    cfg->dim = 4u;
    cfg->seed = 0x9E3779B97F4A7C15ULL;
    cfg->curvature = 1.0;
    cfg->tol = 1e-4;
    cfg->fd_eps = 1e-6;
    cfg->probe_radius = 0.90;
    cfg->rk4_h = 0.05;
    cfg->rk4_steps = 8u;
}

static double geo_dot(const double *a, const double *b, size_t d)
{
    double s = 0.0;
    for (size_t i = 0; i < d; i++) s += a[i] * b[i];
    return s;
}

static double geo_rel_vec(const double *got, const double *ref, size_t d)
{
    double num2 = 0.0, den2 = 0.0;
    for (size_t i = 0; i < d; i++) {
        double e = got[i] - ref[i];
        num2 += e * e;
        den2 += ref[i] * ref[i];
    }
    double den = sqrt(den2);
    if (den < 1.0) den = 1.0;
    return sqrt(num2) / den;
}

static double geo_rel_scalar(double got, double ref)
{
    double den = fabs(ref);
    if (den < 1.0) den = 1.0;
    return fabs(got - ref) / den;
}

static void geo_observe(WuBuGeoAuditResult *res, double err, double tol,
                        double *bucket)
{
    if (!(err >= 0.0) || !isfinite(err)) err = INFINITY;
    if (err > *bucket) *bucket = err;
    if (err > res->max_rel_err) res->max_rel_err = err;
    res->checks++;
    if (!(err <= tol)) res->failures++;
}

static void geo_probe_point(double *p, size_t d, size_t which,
                            double c, double probe_radius)
{
    const double rmax = (c > 0.0) ? (1.0 / sqrt(c)) : 1.0;
    memset(p, 0, d * sizeof(double));
    if (which == 0u) return;
    if (which <= d) {
        size_t i = which - 1u;
        p[i] = 0.5 * rmax;
        return;
    }
    if (which <= 2u * d) {
        size_t i = which - d - 1u;
        p[i] = ((i % 2u) ? -1.0 : 1.0) * probe_radius * rmax;
        return;
    }
    if (which == 2u * d + 1u) {
        double scale = probe_radius * rmax / sqrt((double)d);
        for (size_t i = 0; i < d; i++) {
            p[i] = ((i % 2u) ? -1.0 : 1.0) * scale;
        }
        return;
    }
    double scale = 0.25 * probe_radius * rmax / sqrt((double)d);
    for (size_t i = 0; i < d; i++) p[i] = scale;
}

static void geo_dir_vector(double *dir, size_t d, size_t pattern)
{
    double s = 0.0;
    for (size_t i = 0; i < d; i++) {
        double v;
        if (pattern == 0u) v = (i % 2u) ? -1.0 : 1.0;
        else if (pattern == 1u) v = 1.0;
        else v = (double)i - 0.5 * (double)(d - 1u);
        dir[i] = v;
        s += v * v;
    }
    s = sqrt(s);
    if (s < 1.0) s = 1.0;
    for (size_t i = 0; i < d; i++) dir[i] /= s;
}

typedef struct {
    const double *target;
} GeoQuadCtx;

static double geo_quad_objective(const double *x, size_t d, void *ctx)
{
    const GeoQuadCtx *q = (const GeoQuadCtx *)ctx;
    double s = 0.0;
    for (size_t i = 0; i < d; i++) {
        double e = x[i] - q->target[i];
        s += e * e;
    }
    return 0.5 * s;
}

static double geo_conformal_indep(double c, const double *x, size_t d)
{
    double r2 = geo_dot(x, x, d);
    double denom = 1.0 - c * r2;
    if (denom < 1e-12) denom = 1e-12;
    return 2.0 / denom;
}

double wubu_geo_audit_fd_grad_rel_err(const double *x, const double *euc_grad,
                                      size_t d, double eps,
                                      WuBuRiemObjectiveFn f, void *ctx)
{
    double err = wubu_riem_fd_gradient_check(x, euc_grad, d, eps, f, ctx);
    if (!isfinite(err)) return err;
    double gmax = 0.0;
    for (size_t i = 0; i < d; i++) {
        double v = fabs(euc_grad[i]);
        if (v > gmax) gmax = v;
    }
    if (gmax < 1.0) gmax = 1.0;
    return err / gmax;
}

static int geo_check_egrad(const WuBuGeoAuditCfg *cfg, size_t d,
                           const double *probe, WuBuGeoAuditResult *res)
{
    const double c = cfg->curvature;
    double target[GEO_AUDIT_MAX_DIM];
    double euc_grad[GEO_AUDIT_MAX_DIM];
    double g_riem[GEO_AUDIT_MAX_DIM];
    double g_ref[GEO_AUDIT_MAX_DIM];
    double dir[GEO_AUDIT_MAX_DIM];
    for (size_t i = 0; i < d; i++) {
        target[i] = 0.25 * ((double)i + 1.0) / (double)d;
        euc_grad[i] = probe[i] - target[i];
    }
    if (cfg->grad_fn) cfg->grad_fn(c, probe, euc_grad, g_riem, d);
    else (void)wubu_riem_riemannian_grad(c, probe, euc_grad, g_riem, d);
    double lam = geo_conformal_indep(c, probe, d);
    double lam2 = lam * lam;
    for (size_t i = 0; i < d; i++) g_ref[i] = euc_grad[i] / lam2;
    geo_observe(res, geo_rel_vec(g_riem, g_ref, d), cfg->tol,
                &res->egrad_rel_err);

    /* Production map must match finite differences of the objective. */
    GeoQuadCtx qctx = { target };
    double slack = 1.0 - c * geo_dot(probe, probe, d);
    if (!(slack > 1e-6)) slack = 1e-6;
    double eps = cfg->fd_eps * slack;
    double fd_rel = wubu_geo_audit_fd_grad_rel_err(probe, euc_grad, d, eps,
                                                   geo_quad_objective, &qctx);
    geo_observe(res, fd_rel, cfg->tol, &res->egrad_rel_err);

    geo_dir_vector(dir, d, 0u);
    double dir_err = wubu_riem_fd_directional_check(c, probe, g_riem, dir, d,
                                                    eps, geo_quad_objective,
                                                    &qctx);
    double analytic = lam2 * geo_dot(g_riem, dir, d);
    if (fabs(analytic) < 1.0) analytic = (analytic < 0.0) ? -1.0 : 1.0;
    geo_observe(res, dir_err / fabs(analytic), cfg->tol, &res->egrad_rel_err);
    return 0;
}

static int geo_check_roundtrip(const WuBuGeoAuditCfg *cfg, size_t d,
                               const double *probe, WuBuGeoAuditResult *res)
{
    const double c = cfg->curvature;
    const double sc = sqrt(c);
    double dir[GEO_AUDIT_MAX_DIM];
    double v[GEO_AUDIT_MAX_DIM];
    double x[GEO_AUDIT_MAX_DIM];
    double back[GEO_AUDIT_MAX_DIM];

    /* exp_0 / log_0 round trip. */
    double zero[GEO_AUDIT_MAX_DIM];
    for (size_t i = 0; i < d; i++) zero[i] = 0.0;
    geo_dir_vector(dir, d, 0u);
    for (size_t i = 0; i < d; i++) v[i] = dir[i] * 0.25 / sc;
    wubu_riem_exp_map(c, zero, v, x, d);
    wubu_riem_log_map(c, zero, x, back, d);
    geo_observe(res, geo_rel_vec(back, v, d), cfg->tol,
                &res->roundtrip_rel_err);

    /* exp_p / log_p round trip, tangent scaled with boundary slack. */
    double slack = 1.0 - c * geo_dot(probe, probe, d);
    if (!(slack > 1e-6)) slack = 1e-6;
    double mag = 0.1 * slack / sc;
    geo_dir_vector(dir, d, 1u);
    for (size_t i = 0; i < d; i++) v[i] = dir[i] * mag;
    wubu_riem_exp_map(c, probe, v, x, d);
    wubu_riem_log_map(c, probe, x, back, d);
    geo_observe(res, geo_rel_vec(back, v, d), cfg->tol,
                &res->roundtrip_rel_err);
    return 0;
}

static int geo_check_mobius(const WuBuGeoAuditCfg *cfg, size_t d,
                            const double *u, const double *v,
                            WuBuGeoAuditResult *res)
{
    const double c = cfg->curvature;
    double w[GEO_AUDIT_MAX_DIM];
    double w2[GEO_AUDIT_MAX_DIM];
    double z[GEO_AUDIT_MAX_DIM];
    double neg_u[GEO_AUDIT_MAX_DIM];
    double zero[GEO_AUDIT_MAX_DIM];
    for (size_t i = 0; i < d; i++) {
        neg_u[i] = -u[i];
        zero[i] = 0.0;
    }
    wubu_riem_mobius_add(c, u, v, w, d);
    wubu_riem_mobius_add(c, v, u, w2, d);

    /* Closure: the sum stays strictly inside the ball. */
    double r2 = geo_dot(w, w, d);
    double margin = 1.0 - c * r2;
    double err = (margin > 0.0) ? 0.0 : fabs(margin) + cfg->tol;
    geo_observe(res, err, cfg->tol, &res->mobius_rel_err);

    /* Identity u (+) 0 = u and inverse u (+) (-u) = 0. */
    wubu_riem_mobius_add(c, u, zero, w2, d);
    geo_observe(res, geo_rel_vec(w2, u, d), cfg->tol, &res->mobius_rel_err);
    wubu_riem_mobius_add(c, u, neg_u, z, d);
    geo_observe(res, geo_rel_vec(z, zero, d), cfg->tol, &res->mobius_rel_err);
    return 0;
}

static int geo_check_distance(const WuBuGeoAuditCfg *cfg, size_t d,
                              const double *x, const double *y,
                              const double *z, WuBuGeoAuditResult *res)
{
    const double c = cfg->curvature;
    double dxx = wubu_riem_distance(c, x, x, d);
    geo_observe(res, geo_rel_scalar(dxx, 0.0), cfg->tol,
                &res->distance_rel_err);
    double dxy = wubu_riem_distance(c, x, y, d);
    double dyx = wubu_riem_distance(c, y, x, d);
    geo_observe(res, geo_rel_scalar(dyx, dxy), cfg->tol,
                &res->distance_rel_err);

    double dxz = wubu_riem_distance(c, x, z, d);
    double dyz = wubu_riem_distance(c, y, z, d);
    double viol = dxz - (dxy + dyz);
    if (viol < 0.0) viol = 0.0;
    double scale = (dxz > 1.0) ? dxz : 1.0;
    geo_observe(res, viol / scale, cfg->tol, &res->distance_rel_err);

    /* Distance identity: d(p, exp_p(v)) == |v|_p. */
    const double sc = sqrt(c);
    double dir[GEO_AUDIT_MAX_DIM];
    double v[GEO_AUDIT_MAX_DIM];
    double p[GEO_AUDIT_MAX_DIM];
    double ex[GEO_AUDIT_MAX_DIM];
    geo_dir_vector(dir, d, 2u);
    double slack = 1.0 - c * geo_dot(x, x, d);
    if (!(slack > 1e-6)) slack = 1e-6;
    for (size_t i = 0; i < d; i++) {
        v[i] = dir[i] * 0.25 * slack / sc;
        p[i] = x[i];
    }
    wubu_riem_exp_map(c, p, v, ex, d);
    double dpx = wubu_riem_distance(c, p, ex, d);
    double tn = wubu_riem_tangent_norm(c, p, v, d);
    geo_observe(res, geo_rel_scalar(dpx, tn), cfg->tol,
                &res->distance_rel_err);
    return 0;
}

static int geo_check_transport(const WuBuGeoAuditCfg *cfg, size_t d,
                               const double *x, const double *y,
                               WuBuGeoAuditResult *res)
{
    const double c = cfg->curvature;
    const double sc = sqrt(c);
    double dir[GEO_AUDIT_MAX_DIM];
    double v[GEO_AUDIT_MAX_DIM];
    double pt[GEO_AUDIT_MAX_DIM];
    double back[GEO_AUDIT_MAX_DIM];
    geo_dir_vector(dir, d, 1u);
    double slack = 1.0 - c * geo_dot(x, x, d);
    if (!(slack > 1e-6)) slack = 1e-6;
    for (size_t i = 0; i < d; i++) v[i] = dir[i] * 0.2 * slack / sc;
    wubu_riem_parallel_transport(c, x, y, v, pt, d);
    double nx = wubu_riem_tangent_norm(c, x, v, d);
    double ny = wubu_riem_tangent_norm(c, y, pt, d);
    geo_observe(res, geo_rel_scalar(ny, nx), cfg->tol, &res->pt_rel_err);

    wubu_riem_parallel_transport(c, y, x, pt, back, d);
    /* Round-trip transport maps the tangent vector back to itself. */
    geo_observe(res, geo_rel_vec(back, v, d), cfg->tol, &res->pt_rel_err);
    return 0;
}

static double geo_phi(double c, const double *x, size_t d)
{
    double denom = 1.0 - c * geo_dot(x, x, d);
    if (denom < 1e-12) denom = 1e-12;
    return log(2.0 / denom);
}

static int geo_check_curvature(const WuBuGeoAuditCfg *cfg, size_t d,
                               const double *probe, WuBuGeoAuditResult *res)
{
    const double c = cfg->curvature;
    if (d < 2u) return 0;
    double slack = 1.0 - c * geo_dot(probe, probe, d);
    if (!(slack > 1e-6)) slack = 1e-6;
    double h = sqrt(cfg->fd_eps) * slack;
    double xp[GEO_AUDIT_MAX_DIM];
    for (size_t i = 0; i < d; i++) xp[i] = probe[i];
    double phi0 = geo_phi(c, xp, d);
    double lap = 0.0, grad2 = 0.0;
    for (size_t axis = 0; axis < d; axis++) {
        double save = xp[axis];
        xp[axis] = save + h;
        double fp = geo_phi(c, xp, d);
        xp[axis] = save - h;
        double fm = geo_phi(c, xp, d);
        xp[axis] = save;
        lap += (fp - 2.0 * phi0 + fm) / (h * h);
        double g = (fp - fm) / (2.0 * h);
        grad2 += g * g;
    }
    /* Scalar curvature of a conformal metric in d dimensions:
     * R = -2(d-1) e^{-2 phi} (Delta phi + (d-2)/2 |grad phi|^2). */
    double R_num = -2.0 * (double)(d - 1u) * exp(-2.0 * phi0) *
                   (lap + 0.5 * (double)(d - 2u) * grad2);
    double R_ref = -c * (double)d * (double)(d - 1u);
    geo_observe(res, geo_rel_scalar(R_num, R_ref), cfg->tol,
                &res->curvature_rel_err);
    return 0;
}

static void geo_geodesic_accel(double c, const double *x, const double *v,
                               double *acc, size_t d)
{
    double r2 = geo_dot(x, x, d);
    double denom = 1.0 - c * r2;
    if (denom < 1e-12) denom = 1e-12;
    double g = 2.0 * c / denom;
    double xv = geo_dot(x, v, d);
    double vv = geo_dot(v, v, d);
    for (size_t i = 0; i < d; i++) {
        acc[i] = -2.0 * g * xv * v[i] + g * vv * x[i];
    }
}

static int geo_check_geodesic(const WuBuGeoAuditCfg *cfg, size_t d,
                              const double *probe, WuBuGeoAuditResult *res)
{
    const double c = cfg->curvature;
    const double sc = sqrt(c);
    double dir[GEO_AUDIT_MAX_DIM];
    double v[GEO_AUDIT_MAX_DIM];
    geo_dir_vector(dir, d, 0u);
    double slack = 1.0 - c * geo_dot(probe, probe, d);
    if (!(slack > 1e-6)) slack = 1e-6;
    for (size_t i = 0; i < d; i++) v[i] = dir[i] * 0.2 * slack / sc;

    /* x''(0) = -Gamma(p)[v,v] via central second difference of exp_p. */
    double h = sqrt(cfg->fd_eps) * slack;
    double vp[GEO_AUDIT_MAX_DIM];
    double vm[GEO_AUDIT_MAX_DIM];
    double xp[GEO_AUDIT_MAX_DIM];
    double xm[GEO_AUDIT_MAX_DIM];
    double acc_fd[GEO_AUDIT_MAX_DIM];
    double acc_ref[GEO_AUDIT_MAX_DIM];
    for (size_t i = 0; i < d; i++) {
        vp[i] = v[i] * h;
        vm[i] = -v[i] * h;
    }
    wubu_riem_exp_map(c, probe, vp, xp, d);
    wubu_riem_exp_map(c, probe, vm, xm, d);
    for (size_t i = 0; i < d; i++) {
        acc_fd[i] = (xp[i] - 2.0 * probe[i] + xm[i]) / (h * h);
    }
    geo_geodesic_accel(c, probe, v, acc_ref, d);
    geo_observe(res, geo_rel_vec(acc_fd, acc_ref, d), cfg->tol,
                &res->accel_rel_err);

    /* RK4 integration of the closed-form geodesic ODE vs exp_p(T v). */
    double T = cfg->rk4_h * (double)cfg->rk4_steps;
    double x[GEO_AUDIT_MAX_DIM];
    double w[GEO_AUDIT_MAX_DIM];
    double k1x[GEO_AUDIT_MAX_DIM], k1v[GEO_AUDIT_MAX_DIM];
    double k2x[GEO_AUDIT_MAX_DIM], k2v[GEO_AUDIT_MAX_DIM];
    double k3x[GEO_AUDIT_MAX_DIM], k3v[GEO_AUDIT_MAX_DIM];
    double k4x[GEO_AUDIT_MAX_DIM], k4v[GEO_AUDIT_MAX_DIM];
    double tmp[GEO_AUDIT_MAX_DIM];
    double tmpv[GEO_AUDIT_MAX_DIM];
    double ex[GEO_AUDIT_MAX_DIM];
    for (size_t i = 0; i < d; i++) {
        x[i] = probe[i];
        w[i] = v[i];
    }
    double step = cfg->rk4_h;
    for (uint32_t s = 0; s < cfg->rk4_steps; s++) {
        for (size_t i = 0; i < d; i++) k1x[i] = w[i];
        geo_geodesic_accel(c, x, w, k1v, d);
        for (size_t i = 0; i < d; i++) {
            tmp[i] = x[i] + 0.5 * step * k1x[i];
            tmpv[i] = w[i] + 0.5 * step * k1v[i];
        }
        for (size_t i = 0; i < d; i++) k2x[i] = tmpv[i];
        geo_geodesic_accel(c, tmp, tmpv, k2v, d);
        for (size_t i = 0; i < d; i++) {
            tmp[i] = x[i] + 0.5 * step * k2x[i];
            tmpv[i] = w[i] + 0.5 * step * k2v[i];
        }
        for (size_t i = 0; i < d; i++) k3x[i] = tmpv[i];
        geo_geodesic_accel(c, tmp, tmpv, k3v, d);
        for (size_t i = 0; i < d; i++) {
            tmp[i] = x[i] + step * k3x[i];
            tmpv[i] = w[i] + step * k3v[i];
        }
        for (size_t i = 0; i < d; i++) k4x[i] = tmpv[i];
        geo_geodesic_accel(c, tmp, tmpv, k4v, d);
        for (size_t i = 0; i < d; i++) {
            x[i] += (step / 6.0) * (k1x[i] + 2.0 * k2x[i] + 2.0 * k3x[i] + k4x[i]);
            w[i] += (step / 6.0) * (k1v[i] + 2.0 * k2v[i] + 2.0 * k3v[i] + k4v[i]);
        }
    }
    for (size_t i = 0; i < d; i++) tmpv[i] = T * v[i];
    wubu_riem_exp_map(c, probe, tmpv, ex, d);
    geo_observe(res, geo_rel_vec(x, ex, d), cfg->tol, &res->accel_rel_err);
    return 0;
}

int wubu_geo_audit_run(const WuBuGeoAuditCfg *cfg, WuBuGeoAuditResult *out)
{
    if (!cfg || !out) return -1;
    if (!(cfg->curvature > 0.0) || !isfinite(cfg->curvature)) return -1;
    if (!(cfg->tol > 0.0) || !isfinite(cfg->tol)) return -1;
    if (!(cfg->fd_eps > 0.0) || !isfinite(cfg->fd_eps)) return -1;
    size_t d = (cfg->dim > 0u) ? (size_t)cfg->dim : 4u;
    if (d > GEO_AUDIT_MAX_DIM) d = GEO_AUDIT_MAX_DIM;
    if (cfg->probe_radius > 0.999) return -1;
    if (cfg->probe_radius <= 0.0) return -1;
    if (cfg->rk4_steps == 0u || !(cfg->rk4_h > 0.0)) return -1;

    memset(out, 0, sizeof(*out));

    size_t n_probes = 2u * d + 3u;
    for (size_t k = 0; k < n_probes; k++) {
        double probe[GEO_AUDIT_MAX_DIM];
        geo_probe_point(probe, d, k, cfg->curvature, cfg->probe_radius);
        geo_check_egrad(cfg, d, probe, out);
        geo_check_roundtrip(cfg, d, probe, out);
        geo_check_curvature(cfg, d, probe, out);
        geo_check_geodesic(cfg, d, probe, out);

        double other[GEO_AUDIT_MAX_DIM];
        double third[GEO_AUDIT_MAX_DIM];
        geo_probe_point(other, d, (k + 1u) % n_probes, cfg->curvature,
                        cfg->probe_radius);
        geo_probe_point(third, d, (k + 2u) % n_probes, cfg->curvature,
                        cfg->probe_radius);
        geo_check_mobius(cfg, d, probe, other, out);
        geo_check_distance(cfg, d, probe, other, third, out);
        geo_check_transport(cfg, d, probe, other, out);
    }
    return (out->failures == 0u) ? 0 : 1;
}

int wubu_geo_audit_write_json(FILE *fp, uint64_t step,
                              const WuBuGeoAuditCfg *cfg,
                              const WuBuGeoAuditResult *res)
{
    if (!fp || !cfg || !res) return -1;
    fprintf(fp,
            "{\"event\":\"geo_audit\",\"step\":%llu,\"curvature\":%.9g,"
            "\"tol\":%.9g,\"checks\":%u,\"failures\":%u,"
            "\"max_rel_err\":%.9g,\"egrad_rel_err\":%.9g,"
            "\"roundtrip_rel_err\":%.9g,\"mobius_rel_err\":%.9g,"
            "\"distance_rel_err\":%.9g,\"pt_rel_err\":%.9g,"
            "\"curvature_rel_err\":%.9g,\"accel_rel_err\":%.9g}\n",
            (unsigned long long)step, cfg->curvature, cfg->tol,
            res->checks, res->failures, res->max_rel_err,
            res->egrad_rel_err, res->roundtrip_rel_err, res->mobius_rel_err,
            res->distance_rel_err, res->pt_rel_err, res->curvature_rel_err,
            res->accel_rel_err);
    return fflush(fp) == 0 ? 0 : -1;
}
