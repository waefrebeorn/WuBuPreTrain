#include "wubu_euclidparam.h"

#include <math.h>
#include <string.h>

/* Guard against the boundary: keep the mapped norm strictly inside R. */
#define WUBU_EP_MARGIN 1e-12

static double ep_curv(const WuBuEuclidParam *ep)
{
    double c = (ep != NULL) ? ep->curvature : 1.0;
    if (!(c > 0.0) || !isfinite(c)) c = 1.0;
    return c;
}

/* Overflow-safe Euclidean norm: scale by max|z| before squaring. */
static double ep_norm(const double *x, size_t d)
{
    double mx = 0.0;
    for (size_t i = 0; i < d; i++) {
        double a = fabs(x[i]);
        if (a > mx) mx = a;
    }
    if (!(mx > 0.0) || !isfinite(mx)) return mx;
    double ss = 0.0;
    for (size_t i = 0; i < d; i++) {
        double v = x[i] / mx;
        ss += v * v;
    }
    return mx * sqrt(ss);
}

static double ep_norm_f32(const float *x, size_t d)
{
    double mx = 0.0;
    for (size_t i = 0; i < d; i++) {
        double a = fabs((double)x[i]);
        if (a > mx) mx = a;
    }
    if (!(mx > 0.0) || !isfinite(mx)) return mx;
    double ss = 0.0;
    for (size_t i = 0; i < d; i++) {
        double v = (double)x[i] / mx;
        ss += v * v;
    }
    return mx * sqrt(ss);
}

/* Radial scale of the forward map: g(r) = R * tanh(sqrt(c) r / 2), applied as
 * p = (g(r)/r) * z.  At r -> 0 the scale is exactly 1/2. */
static double ep_to_ball_scale(double c, double r)
{
    double R = 1.0 / sqrt(c);
    if (r < 1e-12) return 0.5;
    double u = 0.5 * sqrt(c) * r;
    double t = tanh(u);
    double lim = R * (1.0 - WUBU_EP_MARGIN);
    if (t > 1.0 - WUBU_EP_MARGIN) t = 1.0 - WUBU_EP_MARGIN;
    double s = (R * t) / r;
    if (s * r > lim) s = lim / r;
    return s;
}

/* Coefficients of the row Jacobian J = a I + b z ẑ^T, with
 *   a = g(r)/r,   b = g'(r) - g(r)/r,   g'(r) = R (sqrt(c)/2) sech^2(sqrt(c) r / 2). */
static void ep_jac_coefs(double c, double r, double *a_out, double *b_out)
{
    double R = 1.0 / sqrt(c);
    if (r < 1e-8) {
        *a_out = 0.5;
        *b_out = 0.0;
        return;
    }
    double u = 0.5 * sqrt(c) * r;
    double th = tanh(u);
    double a = (R * th) / r;
    double sech2 = 1.0 - th * th;
    double gp = R * 0.5 * sqrt(c) * sech2;
    *a_out = a;
    *b_out = gp - a;
}

void wubu_ep_to_ball(const WuBuEuclidParam *ep, const double *z, double *p, size_t d)
{
    double c = ep_curv(ep);
    double r = ep_norm(z, d);
    double s = ep_to_ball_scale(c, r);
    for (size_t i = 0; i < d; i++) p[i] = s * z[i];
}

void wubu_ep_from_ball(const WuBuEuclidParam *ep, const double *p, double *z, size_t d)
{
    double c = ep_curv(ep);
    double rp = ep_norm(p, d);
    double inv_s = 2.0;
    if (rp > 1e-14) {
        double q = sqrt(c) * rp;
        if (q > 1.0 - WUBU_EP_MARGIN) q = 1.0 - WUBU_EP_MARGIN;
        if (q < 0.0) q = 0.0;
        double t = atanh(q);
        inv_s = (2.0 / sqrt(c)) * t / rp;
    }
    for (size_t i = 0; i < d; i++) z[i] = inv_s * p[i];
}

void wubu_ep_to_ball_jvp(const WuBuEuclidParam *ep, const double *z,
                         const double *dz, double *dp, size_t d)
{
    double c = ep_curv(ep);
    double r = ep_norm(z, d);
    double a, b;
    ep_jac_coefs(c, r, &a, &b);
    double dot = 0.0;
    for (size_t i = 0; i < d; i++) dot += z[i] * dz[i];
    double coef = (r > 1e-12) ? (b * dot / (r * r)) : 0.0;
    for (size_t i = 0; i < d; i++) dp[i] = a * dz[i] + coef * z[i];
}

void wubu_ep_to_ball_vjp(const WuBuEuclidParam *ep, const double *z,
                         const double *dp, double *dz, size_t d)
{
    double c = ep_curv(ep);
    double r = ep_norm(z, d);
    double a, b;
    ep_jac_coefs(c, r, &a, &b);
    double dot = 0.0;
    for (size_t i = 0; i < d; i++) dot += z[i] * dp[i];
    double coef = (r > 1e-12) ? (b * dot / (r * r)) : 0.0;
    for (size_t i = 0; i < d; i++) dz[i] = a * dp[i] + coef * z[i];
}

/* Geodesic distance and (optionally) its gradient w.r.t. the ball point p. */
static double ep_ball_dist_grad(const WuBuEuclidParam *ep, const double *p, const double *q,
                                size_t d, double *grad_p)
{
    double c = ep_curv(ep);
    double sqc = sqrt(c);
    double np2 = 0.0, nq2 = 0.0, u = 0.0;
    for (size_t i = 0; i < d; i++) {
        np2 += p[i] * p[i];
        nq2 += q[i] * q[i];
        double df = p[i] - q[i];
        u += df * df;
    }
    double sp = 1.0 - c * np2;
    double sq = 1.0 - c * nq2;
    if (sp < 1e-15) sp = 1e-15;
    if (sq < 1e-15) sq = 1e-15;
    double den = sp * sq;
    double A = 1.0 + 2.0 * c * u / den;
    if (!(A >= 1.0) || !isfinite(A)) return 0.0;
    double sh = sqrt((A - 1.0) * (A + 1.0));
    double dist = (2.0 / sqc) * acosh(A);
    if (grad_p != NULL) {
        if (!(sh > 1e-15) || !isfinite(sh)) {
            for (size_t i = 0; i < d; i++) grad_p[i] = 0.0;
        } else {
            double fac = (2.0 / sqc) / sh * (4.0 * c / den);
            for (size_t i = 0; i < d; i++)
                grad_p[i] = fac * ((p[i] - q[i]) + (c * u / sp) * p[i]);
        }
    }
    return dist;
}

double wubu_ep_distance(const WuBuEuclidParam *ep, const double *z1, const double *z2, size_t d)
{
    double p[d], q[d];
    wubu_ep_to_ball(ep, z1, p, d);
    wubu_ep_to_ball(ep, z2, q, d);
    return ep_ball_dist_grad(ep, p, q, d, NULL);
}

void wubu_ep_sgd_step(const WuBuEuclidParam *ep, double *z, const double *target,
                      double lr, size_t d)
{
    double p[d], q[d], gp[d], dz[d];
    memset(gp, 0, d * sizeof(double));
    memset(dz, 0, d * sizeof(double));
    wubu_ep_to_ball(ep, z, p, d);
    wubu_ep_to_ball(ep, target, q, d);
    (void)ep_ball_dist_grad(ep, p, q, d, gp);
    /* Chain the ball gradient back to the unconstrained parameters. */
    wubu_ep_to_ball_vjp(ep, z, gp, dz, d);
    for (size_t i = 0; i < d; i++) z[i] -= lr * dz[i];
}

void wubu_ep_row_fwd(const WuBuEuclidParam *ep, const float *z, float *p, size_t d)
{
    double c = ep_curv(ep);
    double r = ep_norm_f32(z, d);
    double s = ep_to_ball_scale(c, r);
    for (size_t i = 0; i < d; i++) p[i] = (float)(s * (double)z[i]);
}

void wubu_ep_row_vjp_f64(const WuBuEuclidParam *ep, const float *z, const double *dp,
                         double *dz, size_t d)
{
    double c = ep_curv(ep);
    double r = ep_norm_f32(z, d);
    double a, b;
    ep_jac_coefs(c, r, &a, &b);
    double dot = 0.0;
    for (size_t i = 0; i < d; i++) dot += (double)z[i] * dp[i];
    double coef = (r > 1e-12) ? (b * dot / (r * r)) : 0.0;
    for (size_t i = 0; i < d; i++)
        dz[i] = a * dp[i] + coef * (double)z[i];
}

void wubu_ep_row_bwd(const WuBuEuclidParam *ep, const float *z, const float *dp,
                     float *dz, size_t d)
{
    double c = ep_curv(ep);
    double r = ep_norm_f32(z, d);
    double a, b;
    ep_jac_coefs(c, r, &a, &b);
    double dot = 0.0;
    for (size_t i = 0; i < d; i++) dot += (double)z[i] * (double)dp[i];
    double coef = (r > 1e-12) ? (b * dot / (r * r)) : 0.0;
    for (size_t i = 0; i < d; i++)
        dz[i] = (float)(a * (double)dp[i] + coef * (double)z[i]);
}
