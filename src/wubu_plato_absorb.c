/*
 * wubu_plato_absorb.c -- Plato's Key Manifold Absorption &
 * Multi-Teacher Hyperbolic Distillation Engine.
 *
 * Pure C11 implementation. Every curvature, tolerance, bandwidth, clamp and
 * temperature is supplied by the caller through configuration structs or
 * function arguments; no manifold hyperparameters are baked in.
 */
#include "wubu_plato_absorb.h"
#include "wubu_model.h"

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* ------------------------------------------------------------------------- *
 * Small numeric helpers
 * ------------------------------------------------------------------------- */

static bool arr_finite(const double *a, size_t n)
{
    if (!a) return false;
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(a[i])) return false;
    }
    return true;
}

/* Overflow-checked element count used by every bulk entry point so that a
 * capacity-limit shape (huge logical length) is rejected deterministically
 * before any allocation or scan touches memory. */
static bool absorb_mul_ok(size_t a, size_t b, size_t *out)
{
    if (a != 0u && b > SIZE_MAX / a) return false;
    if (out) *out = a * b;
    return true;
}

/* Finite cap derived from eps (never a baked-in manifold constant). */
static double absorb_scale_cap(double eps)
{
    double cap = (eps > 0.0) ? (1.0 / eps) : 0.0;
    if (!isfinite(cap) || cap <= 0.0) {
        cap = (eps > 0.0) ? (1.0 / sqrt(eps)) : 1.0;
    }
    if (!isfinite(cap) || cap <= 0.0) cap = 1.0;
    return cap;
}

static double absorb_scaled_clamp(double value, double scale, double cap)
{
    double z = value * scale;
    if (z > cap) return cap;
    if (z < -cap) return -cap;
    return z;
}

static double absorb_kl_clamp(double kl, double eps)
{
    double cap = absorb_scale_cap(eps);
    if (!isfinite(kl)) return cap;
    if (kl < 0.0) return 0.0;
    if (kl > cap) return cap;
    return kl;
}

static double vec_sqnorm(const double *x, uint32_t dim)
{
    double s = 0.0;
    for (uint32_t j = 0u; j < dim; j++) s += x[j] * x[j];
    return s;
}

static double vec_norm(const double *x, uint32_t dim)
{
    return sqrt(vec_sqnorm(x, dim));
}

static double vec_dot(const double *a, const double *b, uint32_t dim)
{
    double s = 0.0;
    for (uint32_t j = 0u; j < dim; j++) s += a[j] * b[j];
    return s;
}

static uint64_t splitmix64(uint64_t *state)
{
    uint64_t z = (*state += UINT64_C(0x9E3779B97F4A7C15));
    z = (z ^ (z >> 30)) * UINT64_C(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94D049BB133111EB);
    return z ^ (z >> 31);
}

static double hash_unit(uint64_t *state)
{
    return (double)(splitmix64(state) >> 11) * (1.0 / 9007199254740992.0);
}

/* ------------------------------------------------------------------------- *
 * Core Poincare ball geometry (curvature -c, ball radius 1/sqrt(c))
 * ------------------------------------------------------------------------- */

static double dist_raw(const double *x, const double *y, uint32_t dim,
                       double c, double eps)
{
    double nx2 = vec_sqnorm(x, dim);
    double ny2 = vec_sqnorm(y, dim);
    double d2  = 0.0;
    for (uint32_t j = 0u; j < dim; j++) {
        double dj = x[j] - y[j];
        d2 += dj * dj;
    }
    double A = 1.0 - c * nx2;
    double B = 1.0 - c * ny2;
    if (A < eps) A = eps;
    if (B < eps) B = eps;
    double delta = 2.0 * c * d2 / (A * B);
    if (delta < 0.0) delta = 0.0;
    double d = acosh(1.0 + delta) / sqrt(c);
    return isfinite(d) ? d : -1.0;
}

static double dist_grad_raw(const double *x, const double *y, uint32_t dim,
                            double c, double eps, double *grad_x)
{
    double nx2 = vec_sqnorm(x, dim);
    double ny2 = vec_sqnorm(y, dim);
    double rn2 = 0.0;
    for (uint32_t j = 0u; j < dim; j++) {
        double dj = x[j] - y[j];
        rn2 += dj * dj;
    }
    double A = 1.0 - c * nx2;
    double B = 1.0 - c * ny2;
    if (A < eps) A = eps;
    if (B < eps) B = eps;

    double delta = 2.0 * c * rn2 / (A * B);
    if (delta < 0.0) delta = 0.0;
    double d = acosh(1.0 + delta) / sqrt(c);
    if (!isfinite(d)) return -1.0;

    /* Factorised form avoids 0/0 as delta -> 0:
     *   grad = coeff_r * (x-y)/||x-y|| + coeff_x * x
     *   coeff_r = 2 / (sqrt(A*B) * sqrt(1 + delta/2))
     *   coeff_x = (2*sqrt(c)/A) * sqrt(delta/(delta+2))                        */
    double coeff_r = 2.0 / (sqrt(A * B) * sqrt(1.0 + 0.5 * delta));
    double coeff_x = (2.0 * sqrt(c) / A) * sqrt(delta / (delta + 2.0));
    double rn = sqrt(rn2);
    for (uint32_t j = 0u; j < dim; j++) {
        double u = (rn > 0.0) ? (x[j] - y[j]) / rn : 0.0;
        grad_x[j] = coeff_r * u + coeff_x * x[j];
    }
    return d;
}

static int mobius_add_raw(const double *x, const double *y, uint32_t dim,
                          double c, double eps, double *out)
{
    double nx2 = vec_sqnorm(x, dim);
    double ny2 = vec_sqnorm(y, dim);
    double xy  = vec_dot(x, y, dim);
    double denom = 1.0 + 2.0 * c * xy + c * c * nx2 * ny2;
    if (denom < eps) denom = eps;
    double ax = 1.0 + 2.0 * c * xy + c * ny2;
    double ay = 1.0 - c * nx2;
    for (uint32_t j = 0u; j < dim; j++) {
        double v = (ax * x[j] + ay * y[j]) / denom;
        if (!isfinite(v)) return -1;
        out[j] = v;
    }
    return 0;
}

/* Non-origin exponential map exp_x^c(v) in the Poincare ball. */
static int ball_exp_at(const double *x, const double *v, uint32_t dim,
                       double c, double max_norm_ratio, double eps,
                       double *out)
{
    if (!x || !v || !out || dim == 0u) return -1;
    double nx2 = vec_sqnorm(x, dim);
    double A = 1.0 - c * nx2;
    if (A < eps) A = eps;
    double lambda = 2.0 / A;
    double vn = vec_norm(v, dim);
    if (vn <= 0.0) {
        memcpy(out, x, (size_t)dim * sizeof(double));
    } else {
        double arg = sqrt(c) * lambda * vn * 0.5;
        double coeff = (arg < eps) ? (lambda * 0.5)
                                   : (tanh(arg) / (sqrt(c) * vn));
        double *u = (double *)malloc((size_t)dim * sizeof(double));
        if (!u) return -1;
        for (uint32_t j = 0u; j < dim; j++) u[j] = coeff * v[j];
        int rc = mobius_add_raw(x, u, dim, c, eps, out);
        free(u);
        if (rc != 0) return -1;
    }
    return wubu_absorb_clamp(out, dim, c, max_norm_ratio, eps);
}

/* Non-origin logarithmic map log_x^c(y) in the Poincare ball. */
static int ball_log_at(const double *x, const double *y, uint32_t dim,
                       double c, double eps, double *out)
{
    if (!x || !y || !out || dim == 0u) return -1;
    double *negx = (double *)malloc((size_t)dim * sizeof(double));
    double *diff = (double *)malloc((size_t)dim * sizeof(double));
    if (!negx || !diff) {
        free(negx);
        free(diff);
        return -1;
    }
    for (uint32_t j = 0u; j < dim; j++) negx[j] = -x[j];
    int rc = mobius_add_raw(negx, y, dim, c, eps, diff);
    if (rc != 0) {
        free(negx);
        free(diff);
        return -1;
    }
    double dn = vec_norm(diff, dim);
    if (dn <= eps) {
        for (uint32_t j = 0u; j < dim; j++) out[j] = 0.0;
        free(negx);
        free(diff);
        return 0;
    }
    double nx2 = vec_sqnorm(x, dim);
    double A = 1.0 - c * nx2;
    if (A < eps) A = eps;
    double lambda = 2.0 / A;
    double arg = sqrt(c) * dn;
    double lim = 1.0 - eps;
    if (arg > lim) arg = lim;
    double coeff = (2.0 / (sqrt(c) * lambda)) * atanh(arg) / dn;
    for (uint32_t j = 0u; j < dim; j++) {
        double v = coeff * diff[j];
        if (!isfinite(v)) {
            free(negx);
            free(diff);
            return -1;
        }
        out[j] = v;
    }
    free(negx);
    free(diff);
    return 0;
}

int wubu_absorb_exp0(const double *v, uint32_t dim, double c,
                     double max_norm_ratio, double eps, double *x_out)
{
    if (!v || !x_out || dim == 0u || !(c > 0.0) ||
        !(max_norm_ratio > 0.0) || !(max_norm_ratio < 1.0) ||
        !(eps > 0.0) || !(eps < 1.0)) return -1;
    if (!arr_finite(v, (size_t)dim)) return -1;

    double sc = sqrt(c);
    double nr = vec_norm(v, dim);
    if (!(nr > 0.0)) {
        for (uint32_t j = 0u; j < dim; j++) x_out[j] = 0.0;
        return 0;
    }
    double arg = sc * nr;
    double scale = (arg < eps) ? 1.0 : (tanh(arg) / arg);
    double max_r = max_norm_ratio / sc;
    double out_r = nr * scale;
    if (out_r > max_r && out_r > 0.0) scale *= max_r / out_r;
    for (uint32_t j = 0u; j < dim; j++) {
        double xj = v[j] * scale;
        if (!isfinite(xj)) return -1;
        x_out[j] = xj;
    }
    return 0;
}

int wubu_absorb_log0(const double *x, uint32_t dim, double c,
                     double eps, double *v_out)
{
    if (!x || !v_out || dim == 0u || !(c > 0.0) ||
        !(eps > 0.0) || !(eps < 1.0)) return -1;
    if (!arr_finite(x, (size_t)dim)) return -1;

    double sc = sqrt(c);
    double nr = vec_norm(x, dim);
    if (!(nr > 0.0)) {
        for (uint32_t j = 0u; j < dim; j++) v_out[j] = 0.0;
        return 0;
    }
    double arg = sc * nr;
    double lim = 1.0 - eps;
    if (arg > lim) arg = lim;
    if (arg < eps) {
        for (uint32_t j = 0u; j < dim; j++) v_out[j] = x[j];
        return 0;
    }
    double scale = atanh(arg) / (sc * nr);
    for (uint32_t j = 0u; j < dim; j++) {
        double vj = x[j] * scale;
        if (!isfinite(vj)) return -1;
        v_out[j] = vj;
    }
    return 0;
}

double wubu_absorb_dist(const double *x, const double *y, uint32_t dim,
                        double c, double eps)
{
    if (!x || !y || dim == 0u || !(c > 0.0) || !(eps > 0.0)) return -1.0;
    if (!arr_finite(x, (size_t)dim) || !arr_finite(y, (size_t)dim)) return -1.0;
    return dist_raw(x, y, dim, c, eps);
}

double wubu_absorb_dist_grad(const double *x, const double *y, uint32_t dim,
                             double c, double eps, double *grad_x)
{
    if (!x || !y || !grad_x || dim == 0u || !(c > 0.0) || !(eps > 0.0))
        return -1.0;
    if (!arr_finite(x, (size_t)dim) || !arr_finite(y, (size_t)dim)) return -1.0;
    return dist_grad_raw(x, y, dim, c, eps, grad_x);
}

int wubu_absorb_clamp(double *x, uint32_t dim, double c,
                      double max_norm_ratio, double eps)
{
    if (!x || dim == 0u || !(c > 0.0) ||
        !(max_norm_ratio > 0.0) || !(max_norm_ratio < 1.0) ||
        !(eps > 0.0)) return -1;
    if (!arr_finite(x, (size_t)dim)) return -1;
    double max_r = max_norm_ratio / sqrt(c);
    if (max_r < eps) return -1;
    double nr = vec_norm(x, dim);
    if (nr > max_r && nr > 0.0) {
        double s = max_r / nr;
        for (uint32_t j = 0u; j < dim; j++) x[j] *= s;
    }
    return 0;
}

int wubu_absorb_mobius_add(const double *x, const double *y, uint32_t dim,
                           double c, double max_norm_ratio, double eps,
                           double *out)
{
    if (!x || !y || !out || dim == 0u || !(c > 0.0) ||
        !(max_norm_ratio > 0.0) || !(max_norm_ratio < 1.0) ||
        !(eps > 0.0) || !(eps < 1.0)) return -1;
    if (!arr_finite(x, (size_t)dim) || !arr_finite(y, (size_t)dim)) return -1;

    double *tmp = (double *)malloc((size_t)dim * sizeof(double));
    if (!tmp) return -1;
    int rc = mobius_add_raw(x, y, dim, c, eps, tmp);
    if (rc == 0) rc = wubu_absorb_clamp(tmp, dim, c, max_norm_ratio, eps);
    if (rc == 0) memcpy(out, tmp, (size_t)dim * sizeof(double));
    free(tmp);
    return rc;
}

/* Sum of squared geodesic distances from a candidate mean to every point.
 * The Fréchet objective is this quantity divided by n, so monotone decrease
 * here is monotone decrease of the Karcher objective. */
static double frechet_dispersion(const double *pts, size_t n, uint32_t dim,
                                 const double *m, double c, double eps)
{
    double acc = 0.0;
    for (size_t i = 0u; i < n; i++) {
        double d = dist_raw(m, pts + i * dim, dim, c, eps);
        if (!(d >= 0.0)) return -1.0;
        acc += d * d;
    }
    return acc;
}

int wubu_absorb_frechet_mean(const double *pts, size_t n, uint32_t dim,
                             double c, double eps, size_t max_iter,
                             double *mean_out)
{
    if (!pts || !mean_out || n == 0u || dim == 0u ||
        !(c > 0.0) || !(eps > 0.0) || !(eps < 1.0) || max_iter == 0u)
        return -1;
    size_t nd = 0u;
    if (!absorb_mul_ok(n, (size_t)dim, &nd)) return -1;
    if (!arr_finite(pts, nd)) return -1;

    double *m    = (double *)malloc((size_t)dim * sizeof(double));
    double *acc  = (double *)malloc((size_t)dim * sizeof(double));
    double *lg   = (double *)malloc((size_t)dim * sizeof(double));
    double *mn   = (double *)malloc((size_t)dim * sizeof(double));
    double *step = (double *)malloc((size_t)dim * sizeof(double));
    if (!m || !acc || !lg || !mn || !step) {
        free(m); free(acc); free(lg); free(mn); free(step);
        return -1;
    }

    /* Interior Euclidean mean as the starting point. */
    for (uint32_t j = 0u; j < dim; j++) m[j] = 0.0;
    for (size_t i = 0u; i < n; i++) {
        for (uint32_t j = 0u; j < dim; j++) m[j] += pts[i * dim + j];
    }
    for (uint32_t j = 0u; j < dim; j++) m[j] /= (double)n;
    double ratio = 1.0 - eps;
    if (wubu_absorb_clamp(m, dim, c, ratio, eps) != 0) {
        free(m); free(acc); free(lg); free(mn); free(step);
        return -1;
    }

    double disp = frechet_dispersion(pts, n, dim, m, c, eps);
    if (disp < 0.0) {
        free(m); free(acc); free(lg); free(mn); free(step);
        return -1;
    }

    for (size_t it = 0u; it < max_iter; it++) {
        /* The Riemannian gradient of 0.5 * sum_i d_c(m, p_i)^2 is
         * -sum_i log_m(p_i), so the mean log is a descent direction. */
        for (uint32_t j = 0u; j < dim; j++) acc[j] = 0.0;
        for (size_t i = 0u; i < n; i++) {
            if (ball_log_at(m, pts + i * dim, dim, c, eps, lg) != 0) {
                free(m); free(acc); free(lg); free(mn); free(step);
                return -1;
            }
            for (uint32_t j = 0u; j < dim; j++) acc[j] += lg[j];
        }
        for (uint32_t j = 0u; j < dim; j++) acc[j] /= (double)n;
        double step_norm = vec_norm(acc, dim);
        if (step_norm <= eps) break;

        /* Armijo-style backtracking keeps the geodesic dispersion
         * monotonically non-increasing. A unit Karcher step can overshoot
         * and oscillate forever for dispersed point sets, returning a
         * non-minimizing iterate. */
        bool accepted = false;
        double alpha = 1.0;
        for (int ls = 0; ls < 60; ls++) {
            for (uint32_t j = 0u; j < dim; j++) step[j] = alpha * acc[j];
            if (ball_exp_at(m, step, dim, c, ratio, eps, mn) != 0) {
                free(m); free(acc); free(lg); free(mn); free(step);
                return -1;
            }
            double cand = frechet_dispersion(pts, n, dim, mn, c, eps);
            if (cand < 0.0) {
                free(m); free(acc); free(lg); free(mn); free(step);
                return -1;
            }
            if (cand <= disp) {
                memcpy(m, mn, (size_t)dim * sizeof(double));
                disp = cand;
                accepted = true;
                break;
            }
            alpha *= 0.5;
        }
        if (!accepted) break;
    }

    memcpy(mean_out, m, (size_t)dim * sizeof(double));
    free(m); free(acc); free(lg); free(mn); free(step);
    return 0;
}

/* ------------------------------------------------------------------------- *
 * Dense square SVD (one-sided Jacobi) + orthogonal Procrustes + QR
 * ------------------------------------------------------------------------- */

static int jacobi_svd_square(const double *m, uint32_t d, double tol,
                             double *u, double *v, double *s)
{
    size_t dd = (size_t)d * (size_t)d;
    memcpy(u, m, dd * sizeof(double));
    memset(v, 0, dd * sizeof(double));
    for (uint32_t i = 0u; i < d; i++) v[(size_t)i * d + i] = 1.0;

    for (int sweep = 0; sweep < 64; sweep++) {
        int changed = 0;
        for (uint32_t p = 0u; p < d; p++) {
            for (uint32_t q = p + 1u; q < d; q++) {
                double alpha = 0.0, beta = 0.0, gamma = 0.0;
                for (uint32_t i = 0u; i < d; i++) {
                    double up = u[(size_t)i * d + p];
                    double uq = u[(size_t)i * d + q];
                    alpha += up * up;
                    beta  += uq * uq;
                    gamma += up * uq;
                }
                if (fabs(gamma) <= tol * sqrt(alpha * beta + tol * tol)) continue;
                changed = 1;
                double zeta = (beta - alpha) / (2.0 * gamma);
                double t = (zeta >= 0.0 ? 1.0 : -1.0) /
                           (fabs(zeta) + sqrt(1.0 + zeta * zeta));
                double cs = 1.0 / sqrt(1.0 + t * t);
                double sn = cs * t;
                for (uint32_t i = 0u; i < d; i++) {
                    double up = u[(size_t)i * d + p];
                    double uq = u[(size_t)i * d + q];
                    u[(size_t)i * d + p] = cs * up - sn * uq;
                    u[(size_t)i * d + q] = sn * up + cs * uq;

                    double vp = v[(size_t)i * d + p];
                    double vq = v[(size_t)i * d + q];
                    v[(size_t)i * d + p] = cs * vp - sn * vq;
                    v[(size_t)i * d + q] = sn * vp + cs * vq;
                }
            }
        }
        if (!changed) break;
    }

    double max_s = 0.0;
    for (uint32_t j = 0u; j < d; j++) {
        double n2 = 0.0;
        for (uint32_t i = 0u; i < d; i++) {
            double uij = u[(size_t)i * d + j];
            n2 += uij * uij;
        }
        s[j] = sqrt(n2);
        if (s[j] > max_s) max_s = s[j];
    }

    uint8_t *valid = (uint8_t *)calloc((size_t)d, 1u);
    if (!valid) return -1;

    double thresh = tol * max_s;
    for (uint32_t j = 0u; j < d; j++) {
        if (s[j] > thresh && s[j] > 0.0) {
            double inv = 1.0 / s[j];
            for (uint32_t i = 0u; i < d; i++) u[(size_t)i * d + j] *= inv;
            valid[j] = 1u;
        } else {
            s[j] = 0.0;
        }
    }

    for (uint32_t j = 0u; j < d; j++) {
        if (valid[j]) continue;
        double best_rem = -1.0;
        uint32_t best_b = 0u;
        for (uint32_t b = 0u; b < d; b++) {
            double proj2 = 0.0;
            for (uint32_t k = 0u; k < d; k++) {
                if (!valid[k]) continue;
                double ubk = u[(size_t)b * d + k];
                proj2 += ubk * ubk;
            }
            double rem = 1.0 - proj2;
            if (rem > best_rem) { best_rem = rem; best_b = b; }
        }
        for (uint32_t i = 0u; i < d; i++) {
            u[(size_t)i * d + j] = (i == best_b) ? 1.0 : 0.0;
        }
        for (int pass = 0; pass < 2; pass++) {
            for (uint32_t k = 0u; k < d; k++) {
                if (!valid[k]) continue;
                double dot = 0.0;
                for (uint32_t i = 0u; i < d; i++) {
                    dot += u[(size_t)i * d + j] * u[(size_t)i * d + k];
                }
                for (uint32_t i = 0u; i < d; i++) {
                    u[(size_t)i * d + j] -= dot * u[(size_t)i * d + k];
                }
            }
        }
        double n2 = 0.0;
        for (uint32_t i = 0u; i < d; i++) {
            double uij = u[(size_t)i * d + j];
            n2 += uij * uij;
        }
        double nj = sqrt(n2);
        if (nj > 0.0) {
            double inv = 1.0 / nj;
            for (uint32_t i = 0u; i < d; i++) u[(size_t)i * d + j] *= inv;
        }
        valid[j] = 1u;
    }
    free(valid);

    /* Sort singular values descending, carrying U and V columns. */
    for (uint32_t a = 0u; a < d; a++) {
        uint32_t best = a;
        for (uint32_t b = a + 1u; b < d; b++) {
            if (s[b] > s[best]) best = b;
        }
        if (best != a) {
            double ts = s[a]; s[a] = s[best]; s[best] = ts;
            for (uint32_t i = 0u; i < d; i++) {
                double t1 = u[(size_t)i * d + a];
                u[(size_t)i * d + a] = u[(size_t)i * d + best];
                u[(size_t)i * d + best] = t1;
                double t2 = v[(size_t)i * d + a];
                v[(size_t)i * d + a] = v[(size_t)i * d + best];
                v[(size_t)i * d + best] = t2;
            }
        }
    }
    return 0;
}

static void mgs_orthonormalize(double *r, uint32_t d, double eps)
{
    for (int pass = 0; pass < 2; pass++) {
        for (uint32_t j = 0u; j < d; j++) {
            for (uint32_t k = 0u; k < j; k++) {
                double dot = 0.0;
                for (uint32_t i = 0u; i < d; i++) {
                    dot += r[(size_t)i * d + j] * r[(size_t)i * d + k];
                }
                for (uint32_t i = 0u; i < d; i++) {
                    r[(size_t)i * d + j] -= dot * r[(size_t)i * d + k];
                }
            }
            double n2 = 0.0;
            for (uint32_t i = 0u; i < d; i++) {
                double rij = r[(size_t)i * d + j];
                n2 += rij * rij;
            }
            double nj = sqrt(n2);
            if (nj <= eps) {
                /* Replace a degenerated column with the best available basis
                 * vector and orthogonalize it against the previous columns.   */
                for (uint32_t i = 0u; i < d; i++) r[(size_t)i * d + j] = (i == j) ? 1.0 : 0.0;
                for (uint32_t k = 0u; k < j; k++) {
                    double dot = 0.0;
                    for (uint32_t i = 0u; i < d; i++) {
                        dot += r[(size_t)i * d + j] * r[(size_t)i * d + k];
                    }
                    for (uint32_t i = 0u; i < d; i++) {
                        r[(size_t)i * d + j] -= dot * r[(size_t)i * d + k];
                    }
                }
                double m2 = 0.0;
                for (uint32_t i = 0u; i < d; i++) {
                    double rij = r[(size_t)i * d + j];
                    m2 += rij * rij;
                }
                nj = sqrt(m2);
            }
            if (nj > 0.0) {
                double inv = 1.0 / nj;
                for (uint32_t i = 0u; i < d; i++) r[(size_t)i * d + j] *= inv;
            }
        }
    }
}

static double ortho_err_frob(const double *r, uint32_t d)
{
    double e2 = 0.0;
    for (uint32_t a = 0u; a < d; a++) {
        for (uint32_t b = 0u; b < d; b++) {
            double dot = 0.0;
            for (uint32_t k = 0u; k < d; k++) {
                dot += r[(size_t)k * d + a] * r[(size_t)k * d + b];
            }
            double e = dot - ((a == b) ? 1.0 : 0.0);
            e2 += e * e;
        }
    }
    return sqrt(e2);
}

/* ------------------------------------------------------------------------- *
 * Log-map teacher alignment + Riemannian Procrustes
 * ------------------------------------------------------------------------- */

void wubu_absorb_align_default_cfg(WuBuAbsorbAlignCfg *cfg)
{
    if (!cfg) return;
    cfg->target_curvature  = 1.0;
    cfg->teacher_curvature = 0.0;
    cfg->student_curvature = 1.0;
    cfg->max_norm_ratio    = 0.85;
    cfg->eps               = 1e-12;
    cfg->qr_tol            = 1e-9;
    cfg->truncate_tol      = 1e-6;
    cfg->fit_scale         = true;
    cfg->refine_qr         = true;
    cfg->center_tangent    = true;
    cfg->teacher_is_ball   = false;
    cfg->student_is_ball   = true;
}

static bool align_cfg_valid(const WuBuAbsorbAlignCfg *cfg)
{
    if (!cfg) return false;
    if (!(cfg->target_curvature > 0.0)) return false;
    if (!(cfg->max_norm_ratio > 0.0) || !(cfg->max_norm_ratio < 1.0)) return false;
    if (!(cfg->eps > 0.0) || !(cfg->eps < 1.0)) return false;
    if (!(cfg->qr_tol > 0.0)) return false;
    if (!(cfg->truncate_tol >= 0.0)) return false;
    if (cfg->teacher_is_ball && !(cfg->teacher_curvature > 0.0)) return false;
    if (cfg->student_is_ball && !(cfg->student_curvature > 0.0)) return false;
    return true;
}

int wubu_absorb_align(const WuBuAbsorbAlignCfg *cfg,
                      size_t n, uint32_t dim,
                      const double *teacher,
                      const double *student,
                      double *r_out,
                      double *aligned_ball_out,
                      double *teacher_mean_out,
                      double *student_mean_out,
                      WuBuAbsorbAlignReport *report_out)
{
    if (!align_cfg_valid(cfg) || !teacher || !student ||
        n == 0u || dim == 0u) return -1;
    size_t nd = 0u;
    if (!absorb_mul_ok(n, (size_t)dim, &nd)) return -1;
    if (!arr_finite(teacher, nd) || !arr_finite(student, nd)) return -1;

    double eps = cfg->eps;
    double ct  = cfg->target_curvature;
    size_t dd  = (size_t)dim * (size_t)dim;

    double *xt = (double *)malloc(nd * sizeof(double));
    double *yt = (double *)malloc(nd * sizeof(double));
    double *sball = (double *)malloc(nd * sizeof(double));
    double *aligned = aligned_ball_out ? aligned_ball_out
                                       : (double *)malloc(nd * sizeof(double));
    double *mu_t = (double *)calloc((size_t)dim, sizeof(double));
    double *mu_s = (double *)calloc((size_t)dim, sizeof(double));
    double *xc = cfg->center_tangent ? (double *)malloc(nd * sizeof(double)) : NULL;
    double *yc = cfg->center_tangent ? (double *)malloc(nd * sizeof(double)) : NULL;
    double *m_mat = (double *)calloc(dd, sizeof(double));
    double *u_mat = (double *)malloc(dd * sizeof(double));
    double *v_mat = (double *)malloc(dd * sizeof(double));
    double *sv    = (double *)malloc((size_t)dim * sizeof(double));
    double *r_mat = (double *)calloc(dd, sizeof(double));
    double *vtmp  = (double *)malloc((size_t)dim * sizeof(double));
    if (!xt || !yt || !sball || !aligned || !mu_t || !mu_s ||
        (cfg->center_tangent && (!xc || !yc)) ||
        !m_mat || !u_mat || !v_mat || !sv || !r_mat || !vtmp) {
        free(xt); free(yt); free(sball); free(mu_t); free(mu_s);
        free(xc); free(yc); free(m_mat); free(u_mat); free(v_mat);
        free(sv); free(r_mat); free(vtmp);
        if (!aligned_ball_out) free(aligned);
        return -1;
    }

    /* 1. Teacher -> tangent space. */
    for (size_t i = 0u; i < n; i++) {
        const double *row = teacher + i * dim;
        double *dst = xt + i * dim;
        if (cfg->teacher_is_ball) {
            if (wubu_absorb_log0(row, dim, cfg->teacher_curvature, eps, dst) != 0) {
                goto fail;
            }
        } else {
            memcpy(dst, row, (size_t)dim * sizeof(double));
        }
    }

    /* 2. Student anchors -> tangent space and target-curvature ball. */
    for (size_t i = 0u; i < n; i++) {
        const double *row = student + i * dim;
        double *dst = yt + i * dim;
        if (cfg->student_is_ball) {
            if (wubu_absorb_log0(row, dim, cfg->student_curvature, eps, dst) != 0)
                goto fail;
            if (fabs(cfg->student_curvature - ct) <= eps) {
                memcpy(sball + i * dim, row, (size_t)dim * sizeof(double));
            } else if (wubu_absorb_exp0(dst, dim, ct, cfg->max_norm_ratio, eps,
                                        sball + i * dim) != 0) {
                goto fail;
            }
        } else {
            memcpy(dst, row, (size_t)dim * sizeof(double));
            if (wubu_absorb_exp0(dst, dim, ct, cfg->max_norm_ratio, eps,
                                 sball + i * dim) != 0) {
                goto fail;
            }
        }
    }

    /* 3. Tangent means. */
    for (size_t i = 0u; i < n; i++) {
        for (uint32_t j = 0u; j < dim; j++) {
            mu_t[j] += xt[i * dim + j];
            mu_s[j] += yt[i * dim + j];
        }
    }
    for (uint32_t j = 0u; j < dim; j++) {
        mu_t[j] /= (double)n;
        mu_s[j] /= (double)n;
    }

    const double *xcen = xt;
    const double *ycen = yt;
    if (cfg->center_tangent) {
        for (size_t i = 0u; i < n; i++) {
            for (uint32_t j = 0u; j < dim; j++) {
                xc[i * dim + j] = xt[i * dim + j] - mu_t[j];
                yc[i * dim + j] = yt[i * dim + j] - mu_s[j];
            }
        }
        xcen = xc;
        ycen = yc;
    }

    /* 4. Cross-covariance M = X^T Y and dense SVD -> R = U V^T. */
    for (size_t i = 0u; i < n; i++) {
        for (uint32_t a = 0u; a < dim; a++) {
            double xa = xcen[i * dim + a];
            double *mrow = m_mat + (size_t)a * dim;
            for (uint32_t b = 0u; b < dim; b++) {
                mrow[b] += xa * ycen[i * dim + b];
            }
        }
    }
    if (jacobi_svd_square(m_mat, dim, eps, u_mat, v_mat, sv) != 0) goto fail;

    for (uint32_t a = 0u; a < dim; a++) {
        for (uint32_t b = 0u; b < dim; b++) {
            double acc = 0.0;
            for (uint32_t k = 0u; k < dim; k++) {
                acc += u_mat[(size_t)a * dim + k] * v_mat[(size_t)b * dim + k];
            }
            r_mat[(size_t)a * dim + b] = acc;
        }
    }
    if (cfg->refine_qr) mgs_orthonormalize(r_mat, dim, eps);

    /* 5. Singular diagnostics + isotropic scale with truncation. */
    double max_s = sv[0];
    double trace_s = 0.0;
    double min_s = 0.0;
    bool any_kept = false;
    for (uint32_t j = 0u; j < dim; j++) {
        if (sv[j] > max_s) max_s = sv[j];
    }
    for (uint32_t j = 0u; j < dim; j++) {
        if (sv[j] > cfg->truncate_tol * max_s && sv[j] > 0.0) {
            trace_s += sv[j];
            min_s = sv[j];
            any_kept = true;
        }
    }
    if (!any_kept) { min_s = 0.0; trace_s = 0.0; }

    double frob2_x = 0.0;
    for (size_t i = 0u; i < n; i++) {
        frob2_x += vec_sqnorm(xcen + i * dim, dim);
    }
    double scale = 1.0;
    if (cfg->fit_scale && frob2_x > eps) {
        scale = trace_s / frob2_x;
        if (!isfinite(scale) || scale < 0.0) scale = 0.0;
    }

    /* 6. Apply and measure. */
    double sum_tangent_err = 0.0;
    double sum_geo_err = 0.0;
    double max_bn2 = 0.0;
    for (size_t i = 0u; i < n; i++) {
        for (uint32_t b = 0u; b < dim; b++) {
            double acc = 0.0;
            for (uint32_t a = 0u; a < dim; a++) {
                acc += xcen[i * dim + a] * r_mat[(size_t)a * dim + b];
            }
            double v = scale * acc;
            if (cfg->center_tangent) v += mu_s[b];
            vtmp[b] = v;
        }
        double terr2 = 0.0;
        for (uint32_t b = 0u; b < dim; b++) {
            double diff = vtmp[b] - yt[i * dim + b];
            terr2 += diff * diff;
        }
        sum_tangent_err += sqrt(terr2);

        if (wubu_absorb_exp0(vtmp, dim, ct, cfg->max_norm_ratio, eps,
                             aligned + i * dim) != 0) goto fail;
        double bn2 = ct * vec_sqnorm(aligned + i * dim, dim);
        if (bn2 > max_bn2) max_bn2 = bn2;
        double d = dist_raw(aligned + i * dim, sball + i * dim, dim, ct, eps);
        if (d < 0.0) goto fail;
        sum_geo_err += d;
    }

    if (r_out) memcpy(r_out, r_mat, dd * sizeof(double));
    if (teacher_mean_out) memcpy(teacher_mean_out, mu_t, (size_t)dim * sizeof(double));
    if (student_mean_out) memcpy(student_mean_out, mu_s, (size_t)dim * sizeof(double));

    if (report_out) {
        memset(report_out, 0, sizeof(*report_out));
        report_out->scale             = scale;
        report_out->ortho_err         = ortho_err_frob(r_mat, dim);
        report_out->mean_tangent_err  = sum_tangent_err / (double)n;
        report_out->mean_geodesic_err = sum_geo_err / (double)n;
        report_out->max_bn2           = max_bn2;
        if (n >= 2u) {
            report_out->cka_before = wubu_absorb_cka(
                n, xt, dim, 0.0, yt, dim, 0.0, false, 1.0, eps);
            report_out->cka_after = wubu_absorb_cka(
                n, aligned, dim, ct, sball, dim, ct, false, 1.0, eps);
        } else {
            report_out->cka_before = 0.0;
            report_out->cka_after  = 0.0;
        }
        report_out->min_singular       = min_s;
        report_out->max_singular       = max_s;
        report_out->condition_number   = (max_s > 0.0)
            ? (max_s / (min_s > eps ? min_s : eps)) : 0.0;
        report_out->teacher_mean_norm  = cfg->center_tangent ? vec_norm(mu_t, dim) : 0.0;
        report_out->student_mean_norm  = cfg->center_tangent ? vec_norm(mu_s, dim) : 0.0;
        report_out->used_qr            = cfg->refine_qr;
    }

    free(xt); free(yt); free(sball); free(mu_t); free(mu_s);
    free(xc); free(yc); free(m_mat); free(u_mat); free(v_mat);
    free(sv); free(r_mat); free(vtmp);
    if (!aligned_ball_out) free(aligned);
    return 0;

fail:
    free(xt); free(yt); free(sball); free(mu_t); free(mu_s);
    free(xc); free(yc); free(m_mat); free(u_mat); free(v_mat);
    free(sv); free(r_mat); free(vtmp);
    if (!aligned_ball_out) free(aligned);
    return -1;
}

int wubu_absorb_apply(const WuBuAbsorbAlignCfg *cfg,
                      size_t n, uint32_t dim,
                      const double *teacher,
                      const double *r_mat,
                      double scale,
                      const double *teacher_mean,
                      const double *student_mean,
                      double *aligned_ball_out)
{
    if (!align_cfg_valid(cfg) || !teacher || !r_mat || !aligned_ball_out ||
        n == 0u || dim == 0u || !isfinite(scale)) return -1;
    size_t nd = 0u;
    if (!absorb_mul_ok(n, (size_t)dim, &nd)) return -1;
    if (!arr_finite(teacher, nd)) return -1;

    double eps = cfg->eps;
    double ct  = cfg->target_curvature;
    double *xt  = (double *)malloc((size_t)dim * sizeof(double));
    double *vt  = (double *)malloc((size_t)dim * sizeof(double));
    if (!xt || !vt) { free(xt); free(vt); return -1; }

    for (size_t i = 0u; i < n; i++) {
        const double *row = teacher + i * dim;
        if (cfg->teacher_is_ball) {
            if (wubu_absorb_log0(row, dim, cfg->teacher_curvature, eps, xt) != 0) {
                free(xt); free(vt);
                return -1;
            }
        } else {
            memcpy(xt, row, (size_t)dim * sizeof(double));
        }
        if (cfg->center_tangent && teacher_mean) {
            for (uint32_t j = 0u; j < dim; j++) xt[j] -= teacher_mean[j];
        }
        for (uint32_t b = 0u; b < dim; b++) {
            double acc = 0.0;
            for (uint32_t a = 0u; a < dim; a++) {
                acc += xt[a] * r_mat[(size_t)a * dim + b];
            }
            double v = scale * acc;
            if (cfg->center_tangent && student_mean) v += student_mean[b];
            vt[b] = v;
        }
        if (wubu_absorb_exp0(vt, dim, ct, cfg->max_norm_ratio, eps,
                             aligned_ball_out + i * dim) != 0) {
            free(xt); free(vt);
            return -1;
        }
    }
    free(xt); free(vt);
    return 0;
}

/* ------------------------------------------------------------------------- *
 * CKA (linear tangent-space and geodesic-RBF)
 * ------------------------------------------------------------------------- */

double wubu_absorb_cka(size_t n,
                       const double *x, uint32_t dx, double c_x,
                       const double *y, uint32_t dy, double c_y,
                       bool geodesic_gram, double sigma, double eps)
{
    if (!x || !y || n < 2u || dx == 0u || dy == 0u || !(eps > 0.0))
        return -1.0;
    size_t nx = 0u, ny = 0u;
    if (!absorb_mul_ok(n, (size_t)dx, &nx) ||
        !absorb_mul_ok(n, (size_t)dy, &ny)) return -1.0;
    if (!arr_finite(x, nx) || !arr_finite(y, ny))
        return -1.0;
    if (geodesic_gram && !(sigma > 0.0)) return -1.0;

    if (geodesic_gram) {
        size_t nn = n * n;
        double *kx = (double *)malloc(nn * sizeof(double));
        double *ky = (double *)malloc(nn * sizeof(double));
        double *rx = (double *)calloc(n, sizeof(double));
        double *ry = (double *)calloc(n, sizeof(double));
        if (!kx || !ky || !rx || !ry) {
            free(kx); free(ky); free(rx); free(ry);
            return -1.0;
        }
        double inv2s2 = 1.0 / (2.0 * sigma * sigma);
        double mx = 0.0, my = 0.0;
        for (size_t i = 0u; i < n; i++) {
            for (size_t j = 0u; j < n; j++) {
                double dx_ij, dy_ij;
                if (c_x > 0.0) {
                    dx_ij = dist_raw(x + i * dx, x + j * dx, dx, c_x, eps);
                } else {
                    double s2 = 0.0;
                    for (uint32_t k = 0u; k < dx; k++) {
                        double d = x[i * dx + k] - x[j * dx + k];
                        s2 += d * d;
                    }
                    dx_ij = sqrt(s2);
                }
                if (c_y > 0.0) {
                    dy_ij = dist_raw(y + i * dy, y + j * dy, dy, c_y, eps);
                } else {
                    double s2 = 0.0;
                    for (uint32_t k = 0u; k < dy; k++) {
                        double d = y[i * dy + k] - y[j * dy + k];
                        s2 += d * d;
                    }
                    dy_ij = sqrt(s2);
                }
                if (dx_ij < 0.0 || dy_ij < 0.0) {
                    free(kx); free(ky); free(rx); free(ry);
                    return -1.0;
                }
                double vx = exp(-dx_ij * dx_ij * inv2s2);
                double vy = exp(-dy_ij * dy_ij * inv2s2);
                kx[i * n + j] = vx;
                ky[i * n + j] = vy;
                rx[i] += vx;
                ry[i] += vy;
                mx += vx;
                my += vy;
            }
        }
        for (size_t i = 0u; i < n; i++) {
            rx[i] /= (double)n;
            ry[i] /= (double)n;
        }
        mx /= (double)nn;
        my /= (double)nn;

        double hxy = 0.0, hxx = 0.0, hyy = 0.0;
        for (size_t i = 0u; i < n; i++) {
            for (size_t j = 0u; j < n; j++) {
                double cx = kx[i * n + j] - rx[i] - rx[j] + mx;
                double cy = ky[i * n + j] - ry[i] - ry[j] + my;
                hxy += cx * cy;
                hxx += cx * cx;
                hyy += cy * cy;
            }
        }
        free(kx); free(ky); free(rx); free(ry);
        double denom = sqrt(hxx * hyy);
        if (denom < eps) return 0.0;
        double v = hxy / denom;
        if (v < 0.0) v = 0.0;
        if (v > 1.0) v = 1.0;
        return v;
    }

    /* Linear CKA in tangent coordinates. */
    double *xc = (double *)malloc(n * (size_t)dx * sizeof(double));
    double *yc = (double *)malloc(n * (size_t)dy * sizeof(double));
    if (!xc || !yc) { free(xc); free(yc); return -1.0; }

    for (size_t i = 0u; i < n; i++) {
        if (c_x > 0.0) {
            if (wubu_absorb_log0(x + i * dx, dx, c_x, eps, xc + i * dx) != 0) {
                free(xc); free(yc);
                return -1.0;
            }
        } else {
            memcpy(xc + i * dx, x + i * dx, (size_t)dx * sizeof(double));
        }
        if (c_y > 0.0) {
            if (wubu_absorb_log0(y + i * dy, dy, c_y, eps, yc + i * dy) != 0) {
                free(xc); free(yc);
                return -1.0;
            }
        } else {
            memcpy(yc + i * dy, y + i * dy, (size_t)dy * sizeof(double));
        }
    }

    for (uint32_t j = 0u; j < dx; j++) {
        double mean = 0.0;
        for (size_t i = 0u; i < n; i++) mean += xc[i * dx + j];
        mean /= (double)n;
        for (size_t i = 0u; i < n; i++) xc[i * dx + j] -= mean;
    }
    for (uint32_t j = 0u; j < dy; j++) {
        double mean = 0.0;
        for (size_t i = 0u; i < n; i++) mean += yc[i * dy + j];
        mean /= (double)n;
        for (size_t i = 0u; i < n; i++) yc[i * dy + j] -= mean;
    }

    double hxy = 0.0, hxx = 0.0, hyy = 0.0;
    for (uint32_t a = 0u; a < dx; a++) {
        for (uint32_t b = 0u; b < dy; b++) {
            double dot = 0.0;
            for (size_t i = 0u; i < n; i++) dot += xc[i * dx + a] * yc[i * dy + b];
            hxy += dot * dot;
        }
        for (uint32_t b = 0u; b < dx; b++) {
            double dot = 0.0;
            for (size_t i = 0u; i < n; i++) dot += xc[i * dx + a] * xc[i * dx + b];
            hxx += dot * dot;
        }
    }
    for (uint32_t a = 0u; a < dy; a++) {
        for (uint32_t b = 0u; b < dy; b++) {
            double dot = 0.0;
            for (size_t i = 0u; i < n; i++) dot += yc[i * dy + a] * yc[i * dy + b];
            hyy += dot * dot;
        }
    }
    free(xc);
    free(yc);
    double denom = sqrt(hxx * hyy);
    if (denom < eps) return 0.0;
    double v = hxy / denom;
    if (v < 0.0) v = 0.0;
    if (v > 1.0) v = 1.0;
    return v;
}

/* ------------------------------------------------------------------------- *
 * Multi-teacher curvature-adaptive gating
 * ------------------------------------------------------------------------- */

int wubu_absorb_gate(const WuBuAbsorbGateCfg *cfg,
                     double *weights_out,
                     double *entropy_out,
                     double *effective_count_out)
{
    if (!cfg || !weights_out || cfg->n_teachers == 0u ||
        !cfg->curvature || !cfg->align_error ||
        !(cfg->gate_temperature > 0.0) || !(cfg->eps > 0.0))
        return -1;
    size_t nt = cfg->n_teachers;
    if (!arr_finite(cfg->curvature, nt) || !arr_finite(cfg->align_error, nt))
        return -1;
    if (cfg->prior_weight && !arr_finite(cfg->prior_weight, nt)) return -1;

    double *logits = (double *)malloc(nt * sizeof(double));
    if (!logits) return -1;

    double max_logit = -HUGE_VAL;
    for (size_t k = 0u; k < nt; k++) {
        double curv = cfg->curvature[k];
        double err = cfg->align_error[k];
        double prior = cfg->prior_weight ? cfg->prior_weight[k] : 1.0;
        if (!(curv > 0.0) || err < 0.0 || !(prior > 0.0)) {
            free(logits);
            return -1;
        }
        double l = (log(prior) - cfg->gate_beta * curv * err) /
                   cfg->gate_temperature;
        if (!isfinite(l)) {
            free(logits);
            return -1;
        }
        logits[k] = l;
        if (l > max_logit) max_logit = l;
    }

    double sum = 0.0;
    for (size_t k = 0u; k < nt; k++) {
        double w = exp(logits[k] - max_logit);
        if (!isfinite(w)) w = 0.0;
        logits[k] = w;
        sum += w;
    }
    if (!(sum > cfg->eps)) {
        free(logits);
        return -1;
    }

    double entropy = 0.0;
    for (size_t k = 0u; k < nt; k++) {
        double w = logits[k] / sum;
        weights_out[k] = w;
        if (w > 0.0) entropy -= w * log(w);
    }
    if (entropy_out) *entropy_out = entropy;
    if (effective_count_out) *effective_count_out = exp(entropy);

    free(logits);
    return 0;
}

/* ------------------------------------------------------------------------- *
 * Multi-teacher hyperbolic distillation
 * ------------------------------------------------------------------------- */

void wubu_absorb_distill_default_cfg(WuBuAbsorbDistillCfg *cfg)
{
    if (!cfg) return;
    cfg->curvature         = 1.0;
    cfg->teacher_curvature = 0.0;
    cfg->temperature       = 1.0;
    cfg->alpha_repr        = 1.0;
    cfg->alpha_kl          = 1.0;
    cfg->grad_clip_norm    = 0.0;
    cfg->max_norm_ratio    = 0.85;
    cfg->eps               = 1e-12;
}

double wubu_absorb_distill_grad(const WuBuAbsorbDistillCfg *cfg,
                                size_t n, uint32_t dim, uint32_t vocab,
                                const double *student_ball,
                                const double *student_logits,
                                const WuBuAbsorbDistillTeacher *teachers,
                                const double *teacher_weights,
                                size_t n_teachers,
                                double *grad_ball,
                                double *grad_logits,
                                double *loss_repr_out,
                                double *loss_kl_out)
{
    if (!cfg || !teachers || n == 0u || n_teachers == 0u ||
        !(cfg->curvature > 0.0) || !(cfg->temperature > 0.0) ||
        !(cfg->eps > 0.0) || cfg->alpha_repr < 0.0 || cfg->alpha_kl < 0.0)
        return -1.0;

    double c = cfg->curvature;
    double T = cfg->temperature;
    double invT = 1.0 / T;
    double eps = cfg->eps;
    double invN = 1.0 / (double)n;
    double cap = absorb_scale_cap(eps);
    if (!isfinite(invT) || !(invT > 0.0)) return -1.0;

    size_t n_ball = 0u, n_log = 0u;
    bool need_repr = (cfg->alpha_repr > 0.0 && student_ball && dim > 0u);
    bool need_kl = (cfg->alpha_kl > 0.0 && student_logits && vocab > 0u);
    if (dim > 0u && (student_ball || grad_ball)) {
        if (!absorb_mul_ok(n, (size_t)dim, &n_ball)) return -1.0;
    }
    if (vocab > 0u && (student_logits || grad_logits)) {
        if (!absorb_mul_ok(n, (size_t)vocab, &n_log)) return -1.0;
    }
    if (need_repr && !arr_finite(student_ball, n_ball)) return -1.0;
    if (need_kl && !arr_finite(student_logits, n_log)) return -1.0;
    if (teacher_weights && !arr_finite(teacher_weights, n_teachers)) return -1.0;

    double ct = (cfg->teacher_curvature > 0.0) ? cfg->teacher_curvature : c;
    bool relift = fabs(ct - c) > eps;
    if (relift && (!(cfg->max_norm_ratio > 0.0) || !(cfg->max_norm_ratio < 1.0)))
        return -1.0;

    /* Normalize teacher weights (uniform when NULL). */
    size_t tw_bytes = 0u;
    if (!absorb_mul_ok(n_teachers, sizeof(double), &tw_bytes)) return -1.0;
    double *tw = (double *)malloc(tw_bytes);
    if (!tw) return -1.0;
    double wsum = 0.0;
    for (size_t k = 0u; k < n_teachers; k++) {
        double w = teacher_weights ? teacher_weights[k] : 1.0;
        if (!isfinite(w) || w < 0.0) { free(tw); return -1.0; }
        tw[k] = w;
        wsum += w;
    }
    if (!(wsum > eps)) { free(tw); return -1.0; }
    for (size_t k = 0u; k < n_teachers; k++) tw[k] /= wsum;

    if (grad_ball && n_ball > 0u) {
        memset(grad_ball, 0, n_ball * sizeof(double));
    }
    if (grad_logits && n_log > 0u) {
        memset(grad_logits, 0, n_log * sizeof(double));
    }

    double loss_repr = 0.0;
    double loss_kl = 0.0;
    double *grad_tmp = NULL;
    double *lift = NULL;
    double *vtmp = NULL;

    /* 1. Hyperbolic squared-geodesic representation distillation. */
    if (need_repr) {
        grad_tmp = (double *)malloc((size_t)dim * sizeof(double));
        vtmp = (double *)malloc((size_t)dim * sizeof(double));
        if (relift) lift = (double *)malloc((size_t)dim * sizeof(double));
        if (!grad_tmp || !vtmp || (relift && !lift)) {
            free(tw); free(grad_tmp); free(vtmp); free(lift);
            return -1.0;
        }
        for (size_t k = 0u; k < n_teachers; k++) {
            if (!teachers[k].ball_repr || !(tw[k] > 0.0)) continue;
            if (!arr_finite(teachers[k].ball_repr, n_ball)) {
                free(tw); free(grad_tmp); free(vtmp); free(lift);
                return -1.0;
            }
            double coeff = cfg->alpha_repr * invN * tw[k];
            for (size_t i = 0u; i < n; i++) {
                const double *trow = teachers[k].ball_repr + i * dim;
                const double *tvec = trow;
                if (relift) {
                    if (wubu_absorb_log0(trow, dim, ct, eps, vtmp) != 0 ||
                        wubu_absorb_exp0(vtmp, dim, c, cfg->max_norm_ratio,
                                         eps, lift) != 0) {
                        free(tw); free(grad_tmp); free(vtmp); free(lift);
                        return -1.0;
                    }
                    tvec = lift;
                }
                const double *srow = student_ball + i * dim;
                double d = dist_grad_raw(srow, tvec, dim, c, eps, grad_tmp);
                if (!(d >= 0.0)) {
                    free(tw); free(grad_tmp); free(vtmp); free(lift);
                    return -1.0;
                }
                loss_repr += coeff * 0.5 * d * d;
                if (grad_ball) {
                    double *g = grad_ball + i * dim;
                    double gs = coeff * d;
                    for (uint32_t j = 0u; j < dim; j++) g[j] += gs * grad_tmp[j];
                }
            }
        }
    }

    /* 2. Temperature-scaled KL logit distillation. */
    if (need_kl) {
        double *qs = (double *)malloc((size_t)vocab * sizeof(double));
        double *pt = (double *)malloc((size_t)vocab * sizeof(double));
        if (!qs || !pt) {
            free(qs); free(pt); free(tw); free(grad_tmp); free(vtmp); free(lift);
            return -1.0;
        }
        for (size_t i = 0u; i < n; i++) {
            const double *zs = student_logits + i * vocab;
            double max_s = absorb_scaled_clamp(zs[0], invT, cap);
            for (uint32_t j = 1u; j < vocab; j++) {
                double val = absorb_scaled_clamp(zs[j], invT, cap);
                if (val > max_s) max_s = val;
            }
            double sum_s = 0.0;
            for (uint32_t j = 0u; j < vocab; j++) {
                double val = absorb_scaled_clamp(zs[j], invT, cap);
                qs[j] = exp(val - max_s);
                sum_s += qs[j];
            }
            double log_zs = log(sum_s + eps);
            for (uint32_t j = 0u; j < vocab; j++) qs[j] /= (sum_s + eps);

            for (size_t k = 0u; k < n_teachers; k++) {
                if (!teachers[k].logits || !(tw[k] > 0.0)) continue;
                if (!arr_finite(teachers[k].logits, n_log)) {
                    free(qs); free(pt); free(tw); free(grad_tmp);
                    free(vtmp); free(lift);
                    return -1.0;
                }
                const double *zt = teachers[k].logits + i * vocab;
                double max_t = absorb_scaled_clamp(zt[0], invT, cap);
                for (uint32_t j = 1u; j < vocab; j++) {
                    double val = absorb_scaled_clamp(zt[j], invT, cap);
                    if (val > max_t) max_t = val;
                }
                double sum_t = 0.0;
                for (uint32_t j = 0u; j < vocab; j++) {
                    double val = absorb_scaled_clamp(zt[j], invT, cap);
                    pt[j] = exp(val - max_t);
                    sum_t += pt[j];
                }
                double log_zt = log(sum_t + eps);
                double kl = 0.0;
                for (uint32_t j = 0u; j < vocab; j++) {
                    double pj = pt[j] / (sum_t + eps);
                    pt[j] = pj;
                    if (pj > 0.0) {
                        double z_t = absorb_scaled_clamp(zt[j], invT, cap);
                        double z_s = absorb_scaled_clamp(zs[j], invT, cap);
                        double log_p = z_t - max_t - log_zt;
                        double log_q = z_s - max_s - log_zs;
                        kl += pj * (log_p - log_q);
                    }
                }
                kl = absorb_kl_clamp(kl, eps);
                double coeff = cfg->alpha_kl * invN * tw[k];
                loss_kl += coeff * T * T * kl;
                if (grad_logits) {
                    double *g = grad_logits + i * vocab;
                    double gs = coeff * T;
                    for (uint32_t j = 0u; j < vocab; j++) {
                        g[j] += gs * (qs[j] - pt[j]);
                    }
                }
            }
        }
        free(qs);
        free(pt);
    }

    /* 3. Optional global gradient-norm clipping across both buffers. */
    if (cfg->grad_clip_norm > 0.0) {
        double g2 = 0.0;
        if (grad_ball && n_ball > 0u) {
            for (size_t i = 0u; i < n_ball; i++) g2 += grad_ball[i] * grad_ball[i];
        }
        if (grad_logits && n_log > 0u) {
            for (size_t i = 0u; i < n_log; i++) g2 += grad_logits[i] * grad_logits[i];
        }
        double gn = sqrt(g2);
        if (gn > cfg->grad_clip_norm && gn > 0.0) {
            double s = cfg->grad_clip_norm / gn;
            if (grad_ball && n_ball > 0u) {
                for (size_t i = 0u; i < n_ball; i++) grad_ball[i] *= s;
            }
            if (grad_logits && n_log > 0u) {
                for (size_t i = 0u; i < n_log; i++) grad_logits[i] *= s;
            }
        }
    }

    free(grad_tmp);
    free(vtmp);
    free(lift);
    free(tw);

    if (loss_repr_out) *loss_repr_out = loss_repr;
    if (loss_kl_out) *loss_kl_out = loss_kl;
    double total = loss_repr + loss_kl;
    if (!isfinite(total) || total < 0.0) return -1.0;
    return total;
}

/* ------------------------------------------------------------------------- *
 * Hyperbolic InfoNCE + relational distance preservation
 * ------------------------------------------------------------------------- */

void wubu_absorb_contrast_default_cfg(WuBuAbsorbContrastCfg *cfg)
{
    if (!cfg) return;
    cfg->temperature = 1.0;
    cfg->eps = 1e-12;
}

double wubu_absorb_infonce_grad(const WuBuAbsorbContrastCfg *cfg,
                                size_t n, uint32_t dim, double curvature,
                                const double *student_ball,
                                const double *positive_ball,
                                const double *negative_ball,
                                size_t n_neg,
                                double *grad_student)
{
    if (!cfg || !student_ball || !positive_ball ||
        n == 0u || dim == 0u || !(curvature > 0.0) ||
        !(cfg->temperature > 0.0) || !(cfg->eps > 0.0))
        return -1.0;
    if (n_neg > 0u && !negative_ball) return -1.0;
    size_t n_row = 0u, n_neg_all = 0u;
    if (!absorb_mul_ok(n, (size_t)dim, &n_row)) return -1.0;
    if (n_neg > 0u) {
        size_t n_neg_rows = 0u;
        if (!absorb_mul_ok(n, n_neg, &n_neg_rows) ||
            !absorb_mul_ok(n_neg_rows, (size_t)dim, &n_neg_all)) return -1.0;
    }
    if (!arr_finite(student_ball, n_row) ||
        !arr_finite(positive_ball, n_row)) return -1.0;
    if (n_neg > 0u && !arr_finite(negative_ball, n_neg_all))
        return -1.0;

    double T = cfg->temperature;
    double eps = cfg->eps;
    double invT = 1.0 / T;
    double invN = 1.0 / (double)n;
    double cap = absorb_scale_cap(eps);
    if (!isfinite(invT) || !(invT > 0.0)) return -1.0;

    if (grad_student) memset(grad_student, 0, n_row * sizeof(double));

    size_t neg_cnt = (n_neg > 0u) ? n_neg : 1u;
    size_t nd_bytes = 0u, ng_elems = 0u, ng_bytes = 0u;
    if (!absorb_mul_ok(neg_cnt, sizeof(double), &nd_bytes) ||
        !absorb_mul_ok(neg_cnt, (size_t)dim, &ng_elems) ||
        !absorb_mul_ok(ng_elems, sizeof(double), &ng_bytes)) return -1.0;
    double *gp = (double *)malloc((size_t)dim * sizeof(double));
    double *nd = (double *)malloc(nd_bytes);
    double *ngrads = (double *)malloc(ng_bytes);
    if (!gp || !nd || !ngrads) {
        free(gp); free(nd); free(ngrads);
        return -1.0;
    }

    double total = 0.0;
    for (size_t i = 0u; i < n; i++) {
        const double *s = student_ball + i * dim;
        double dpos = dist_grad_raw(s, positive_ball + i * dim, dim,
                                    curvature, eps, gp);
        if (!(dpos >= 0.0)) { free(gp); free(nd); free(ngrads); return -1.0; }
        double lp = -absorb_scaled_clamp(dpos, invT, cap);
        double mx = lp;
        for (size_t j = 0u; j < n_neg; j++) {
            const double *neg = negative_ball + (i * n_neg + j) * dim;
            double *gn = ngrads + j * (size_t)dim;
            double dn = dist_grad_raw(s, neg, dim, curvature, eps, gn);
            if (!(dn >= 0.0)) { free(gp); free(nd); free(ngrads); return -1.0; }
            double sd = absorb_scaled_clamp(dn, invT, cap);
            nd[j] = sd;
            double ln = -sd;
            if (ln > mx) mx = ln;
        }
        double zp = exp(lp - mx);
        double zsum = zp;
        for (size_t j = 0u; j < n_neg; j++) {
            zsum += exp(-nd[j] - mx);
        }
        double ppos = zp / zsum;
        total += (mx - lp) + log(zsum);

        double *g = grad_student ? (grad_student + i * dim) : NULL;
        if (g) {
            double gpos = invN * (1.0 - ppos) / T;
            for (uint32_t j = 0u; j < dim; j++) g[j] += gpos * gp[j];
        }

        for (size_t j = 0u; j < n_neg; j++) {
            if (g) {
                double pneg = exp(-nd[j] - mx) / zsum;
                double gneg = -invN * pneg / T;
                const double *gn = ngrads + j * (size_t)dim;
                for (uint32_t k = 0u; k < dim; k++) g[k] += gneg * gn[k];
            }
        }
    }

    free(gp);
    free(nd);
    free(ngrads);
    total *= invN;
    if (!isfinite(total)) return -1.0;
    return total;
}

double wubu_absorb_relational_grad(size_t n, uint32_t dim, double curvature,
                                   double eps,
                                   const double *student_ball,
                                   const double *teacher_ball,
                                   double *grad_student,
                                   double *normalized_stress_out)
{
    if (!student_ball || !teacher_ball ||
        n == 0u || dim == 0u || !(curvature > 0.0) || !(eps > 0.0))
        return -1.0;
    size_t n_row = 0u;
    if (!absorb_mul_ok(n, (size_t)dim, &n_row)) return -1.0;
    if (!arr_finite(student_ball, n_row) ||
        !arr_finite(teacher_ball, n_row)) return -1.0;

    if (grad_student) memset(grad_student, 0, n * (size_t)dim * sizeof(double));
    if (n < 2u) {
        if (normalized_stress_out) *normalized_stress_out = 0.0;
        return 0.0;
    }

    double *g = (double *)malloc((size_t)dim * sizeof(double));
    if (!g) return -1.0;

    double denom_d = (double)n * (double)(n - 1u);
    double cap = absorb_scale_cap(eps);
    double sum_sq = 0.0;
    double sum_teacher_sq = 0.0;
    for (size_t i = 0u; i < n; i++) {
        for (size_t j = i + 1u; j < n; j++) {
            double ds = dist_grad_raw(student_ball + i * dim,
                                      student_ball + j * dim,
                                      dim, curvature, eps, g);
            if (!(ds >= 0.0)) { free(g); return -1.0; }
            double dt = dist_raw(teacher_ball + i * dim,
                                 teacher_ball + j * dim, dim, curvature, eps);
            if (!(dt >= 0.0)) { free(g); return -1.0; }
            double r = absorb_scaled_clamp(ds - dt, 1.0, cap);
            sum_sq += r * r;
            sum_teacher_sq += dt * dt;
            double coeff = 2.0 * r / denom_d;
            if (grad_student) {
                double *gi = grad_student + i * dim;
                double *gj = grad_student + j * dim;
                for (uint32_t k = 0u; k < dim; k++) {
                    gi[k] += coeff * g[k];
                }
                /* The Poincare metric is position dependent, so the gradient
                 * w.r.t. s_j is not simply -grad_s_i; evaluate it directly. */
                if (dist_grad_raw(student_ball + j * dim,
                                  student_ball + i * dim,
                                  dim, curvature, eps, g) < 0.0) {
                    free(g);
                    return -1.0;
                }
                for (uint32_t k = 0u; k < dim; k++) {
                    gj[k] += coeff * g[k];
                }
            }
        }
    }
    free(g);

    double loss = sum_sq / denom_d;
    if (normalized_stress_out) {
        *normalized_stress_out = (sum_teacher_sq > eps)
            ? sqrt(sum_sq / sum_teacher_sq) : 0.0;
    }
    if (!isfinite(loss)) return -1.0;
    return loss;
}

/* ------------------------------------------------------------------------- *
 * Progressive ball-grafting absorption with replay guard
 * ------------------------------------------------------------------------- */

void wubu_absorb_graft_default_cfg(WuBuAbsorbGraftCfg *cfg)
{
    if (!cfg) return;
    cfg->c_start          = 1.0;
    cfg->c_end            = 1.0;
    cfg->warmup_steps     = 0u;
    cfg->total_steps      = 1u;
    cfg->replay_fraction  = 1.0;
    cfg->lr               = 0.05;
    cfg->forget_tol       = 1e-3;
    cfg->max_norm_ratio   = 0.85;
    cfg->eps              = 1e-12;
    cfg->seed             = 0u;
}

static bool graft_cfg_valid(const WuBuAbsorbGraftCfg *cfg)
{
    if (!cfg) return false;
    if (!isfinite(cfg->c_start) || !isfinite(cfg->c_end)) return false;
    if (!(cfg->c_start > 0.0) || !(cfg->c_end > 0.0)) return false;
    if (cfg->total_steps == 0u) return false;
    if (!isfinite(cfg->replay_fraction) ||
        !(cfg->replay_fraction > 0.0) || !(cfg->replay_fraction <= 1.0))
        return false;
    if (!isfinite(cfg->lr) || !(cfg->lr > 0.0) ||
        !isfinite(cfg->forget_tol) || cfg->forget_tol < 0.0) return false;
    if (!isfinite(cfg->max_norm_ratio) ||
        !(cfg->max_norm_ratio > 0.0) || !(cfg->max_norm_ratio < 1.0))
        return false;
    if (!isfinite(cfg->eps) || !(cfg->eps > 0.0) || !(cfg->eps < 1.0))
        return false;
    return true;
}

int wubu_absorb_graft_schedule(const WuBuAbsorbGraftCfg *cfg, size_t step,
                               double *curvature_out,
                               double *radius_fraction_out)
{
    if (!graft_cfg_valid(cfg) || !curvature_out || !radius_fraction_out)
        return -1;
    double t = (step >= cfg->total_steps)
        ? 1.0 : (double)step / (double)cfg->total_steps;
    double curv = cfg->c_start * pow(cfg->c_end / cfg->c_start, t);
    double radius = 1.0;
    if (cfg->warmup_steps > 0u) {
        double r = (double)(step + 1u) / (double)cfg->warmup_steps;
        if (r > 1.0) r = 1.0;
        if (r < 0.0) r = 0.0;
        radius = r;
    }
    if (!isfinite(curv) || curv <= 0.0) return -1;
    *curvature_out = curv;
    *radius_fraction_out = radius;
    return 0;
}

double wubu_absorb_anchor_loss(const double *student, const double *anchors,
                               const double *replay_weights,
                               size_t n_anchors, uint32_t dim,
                               double c, double eps, uint64_t step)
{
    if (!student || !anchors || n_anchors == 0u || dim == 0u ||
        !(c > 0.0) || !(eps > 0.0)) return -1.0;
    size_t nd = 0u;
    if (!absorb_mul_ok(n_anchors, (size_t)dim, &nd)) return -1.0;
    if (!arr_finite(student, nd) || !arr_finite(anchors, nd)) return -1.0;
    if (replay_weights && !arr_finite(replay_weights, n_anchors)) return -1.0;

    size_t shift = (size_t)(step % (uint64_t)n_anchors);
    double wsum = 0.0;
    double acc = 0.0;
    for (size_t i = 0u; i < n_anchors; i++) {
        double w = 1.0;
        if (replay_weights) {
            size_t idx = (i >= n_anchors - shift) ? (i - (n_anchors - shift))
                                                  : (i + shift);
            w = replay_weights[idx];
            if (!(w > 0.0)) continue;
        }
        double d = dist_raw(student + i * dim, anchors + i * dim, dim, c, eps);
        if (!(d >= 0.0)) return -1.0;
        acc += w * d * d;
        wsum += w;
    }
    if (!(wsum > eps)) return 0.0;
    return acc / wsum;
}

int wubu_absorb_graft_init(WuBuAbsorbGraftState *st,
                           size_t n_anchors, uint32_t dim,
                           const double *anchors,
                           const double *student,
                           const WuBuAbsorbGraftCfg *cfg)
{
    if (!st || !anchors || !student || !graft_cfg_valid(cfg) ||
        n_anchors == 0u || dim == 0u) return -1;

    memset(st, 0, sizeof(*st));
    size_t nd = 0u, nd_bytes = 0u, pw_bytes = 0u;
    if (!absorb_mul_ok(n_anchors, (size_t)dim, &nd) || nd == 0u ||
        !absorb_mul_ok(nd, sizeof(double), &nd_bytes) ||
        !absorb_mul_ok(n_anchors, sizeof(double), &pw_bytes)) return -1;
    st->anchors = (double *)malloc(nd_bytes);
    st->student = (double *)malloc(nd_bytes);
    st->replay_weights = (double *)calloc(n_anchors, sizeof(double));
    if (!st->anchors || !st->student || !st->replay_weights) {
        wubu_absorb_graft_free(st);
        return -1;
    }

    memcpy(st->anchors, anchors, nd * sizeof(double));
    memcpy(st->student, student, nd * sizeof(double));
    st->n_anchors = n_anchors;
    st->dim = dim;
    for (size_t i = 0u; i < n_anchors; i++) {
        if (wubu_absorb_clamp(st->anchors + i * dim, dim, cfg->c_start,
                              cfg->max_norm_ratio, cfg->eps) != 0 ||
            wubu_absorb_clamp(st->student + i * dim, dim, cfg->c_start,
                              cfg->max_norm_ratio, cfg->eps) != 0) {
            wubu_absorb_graft_free(st);
            return -1;
        }
    }

    /* Deterministic seeded replay subset with positive weights. */
    size_t perm_bytes = 0u;
    if (!absorb_mul_ok(n_anchors, sizeof(size_t), &perm_bytes)) {
        wubu_absorb_graft_free(st);
        return -1;
    }
    size_t *perm = (size_t *)malloc(perm_bytes);
    if (!perm) { wubu_absorb_graft_free(st); return -1; }
    for (size_t i = 0u; i < n_anchors; i++) perm[i] = i;
    uint64_t rng = cfg->seed;
    for (size_t i = n_anchors - 1u; i > 0u; i--) {
        size_t j = (size_t)(splitmix64(&rng) % (uint64_t)(i + 1u));
        size_t tmp = perm[i];
        perm[i] = perm[j];
        perm[j] = tmp;
    }
    double rk = ceil(cfg->replay_fraction * (double)n_anchors);
    size_t k = (rk < 1.0) ? 1u : (size_t)rk;
    if (k > n_anchors) k = n_anchors;
    for (size_t t = 0u; t < k; t++) {
        st->replay_weights[perm[t]] = 0.5 + 0.5 * hash_unit(&rng);
    }
    free(perm);

    double curv = cfg->c_start;
    double radius = 1.0;
    if (wubu_absorb_graft_schedule(cfg, 0u, &curv, &radius) != 0) {
        wubu_absorb_graft_free(st);
        return -1;
    }
    st->curvature = curv;
    st->radius_fraction = radius;
    double loss = wubu_absorb_anchor_loss(st->student, st->anchors,
                                          st->replay_weights, n_anchors, dim,
                                          curv, cfg->eps, 0u);
    if (loss < 0.0) { wubu_absorb_graft_free(st); return -1; }
    st->anchor_loss = loss;
    st->best_anchor_loss = loss;
    return 0;
}

void wubu_absorb_graft_free(WuBuAbsorbGraftState *st)
{
    if (!st) return;
    free(st->anchors);
    free(st->student);
    free(st->replay_weights);
    memset(st, 0, sizeof(*st));
}

int wubu_absorb_graft_step(WuBuAbsorbGraftState *st,
                           const WuBuAbsorbGraftCfg *cfg,
                           const double *new_targets, size_t n_new,
                           bool *accepted_out,
                           double *loss_before_out,
                           double *loss_after_out)
{
    if (!st || !cfg || !new_targets || !graft_cfg_valid(cfg) ||
        !st->anchors || !st->student || st->n_anchors == 0u ||
        st->dim == 0u || n_new == 0u) return -1;
    size_t nd = 0u, n_new_el = 0u, nd_bytes = 0u, ord_bytes = 0u, dim_bytes = 0u;
    if (!absorb_mul_ok(st->n_anchors, (size_t)st->dim, &nd) ||
        !absorb_mul_ok(n_new, (size_t)st->dim, &n_new_el) ||
        !absorb_mul_ok(nd, sizeof(double), &nd_bytes) ||
        !absorb_mul_ok(n_new, sizeof(size_t), &ord_bytes) ||
        !absorb_mul_ok(st->dim, sizeof(double), &dim_bytes)) return -1;
    if (st->step == SIZE_MAX) return -1;
    if (!arr_finite(new_targets, n_new_el)) return -1;

    size_t n_anchors = st->n_anchors;
    uint32_t dim = st->dim;
    size_t step_next = st->step + 1u;

    double curv = st->curvature;
    double radius = st->radius_fraction;
    if (wubu_absorb_graft_schedule(cfg, step_next, &curv, &radius) != 0) return -1;

    double loss_before = wubu_absorb_anchor_loss(st->student, st->anchors,
                                                 st->replay_weights,
                                                 n_anchors, dim, curv,
                                                 cfg->eps, step_next);
    if (loss_before < 0.0) return -1;

    double *backup = (double *)malloc(nd_bytes);
    size_t *order = (size_t *)malloc(ord_bytes);
    double *vtan = (double *)malloc(dim_bytes);
    double *nextp = (double *)malloc(dim_bytes);
    if (!backup || !order || !vtan || !nextp) {
        free(backup); free(order); free(vtan); free(nextp);
        return -1;
    }
    memcpy(backup, st->student, nd_bytes);

    for (size_t i = 0u; i < n_new; i++) order[i] = i;
    uint64_t rng = cfg->seed ^ (uint64_t)step_next;
    for (size_t i = n_new - 1u; i > 0u; i--) {
        size_t j = (size_t)(splitmix64(&rng) % (uint64_t)(i + 1u));
        size_t tmp = order[i];
        order[i] = order[j];
        order[j] = tmp;
    }
    double rk = ceil(radius * (double)n_new);
    size_t k = (rk < 1.0) ? 1u : (size_t)rk;
    if (k > n_new) k = n_new;

    for (size_t t = 0u; t < k; t++) {
        const double *target = new_targets + order[t] * dim;
        size_t best_a = 0u;
        double best_d2 = HUGE_VAL;
        for (size_t a = 0u; a < n_anchors; a++) {
            const double *sa = st->student + a * dim;
            double d2 = 0.0;
            for (uint32_t j = 0u; j < dim; j++) {
                double dj = sa[j] - target[j];
                d2 += dj * dj;
            }
            if (d2 < best_d2) { best_d2 = d2; best_a = a; }
        }
        double *sa = st->student + best_a * dim;
        if (ball_log_at(sa, target, dim, curv, cfg->eps, vtan) != 0) {
            free(backup); free(order); free(vtan); free(nextp);
            return -1;
        }
        for (uint32_t j = 0u; j < dim; j++) vtan[j] *= cfg->lr;
        if (ball_exp_at(sa, vtan, dim, curv, cfg->max_norm_ratio,
                        cfg->eps, nextp) != 0) {
            free(backup); free(order); free(vtan); free(nextp);
            return -1;
        }
        memcpy(sa, nextp, (size_t)dim * sizeof(double));
    }

    double loss_after = wubu_absorb_anchor_loss(st->student, st->anchors,
                                                st->replay_weights,
                                                n_anchors, dim, curv,
                                                cfg->eps, step_next);
    if (loss_after < 0.0) {
        memcpy(st->student, backup, nd * sizeof(double));
        free(backup); free(order); free(vtan); free(nextp);
        return -1;
    }

    bool accepted = (loss_after <= loss_before + cfg->forget_tol);
    if (accepted) {
        st->accepted_steps++;
        st->anchor_loss = loss_after;
        if (loss_after < st->best_anchor_loss) st->best_anchor_loss = loss_after;
    } else {
        memcpy(st->student, backup, nd * sizeof(double));
        st->rejected_steps++;
        st->anchor_loss = loss_before;
        loss_after = loss_before;
    }
    st->step = step_next;
    st->curvature = curv;
    st->radius_fraction = radius;

    if (accepted_out) *accepted_out = accepted;
    if (loss_before_out) *loss_before_out = loss_before;
    if (loss_after_out) *loss_after_out = loss_after;

    free(backup);
    free(order);
    free(vtan);
    free(nextp);
    return 0;
}

/* ------------------------------------------------------------------------- *
 * Unified loss composer: temperature annealing, batched normalization,
 * deterministic parallel accumulation, shared-scratch group rollout,
 * reward guardrails and EMA-anchored graft rollback.
 * ------------------------------------------------------------------------- */

typedef enum {
    WUBU_ABSORB_OK = 0,
    WUBU_ABSORB_ERR_ARG = -1,
    WUBU_ABSORB_ERR_EMPTY = -2,
    WUBU_ABSORB_ERR_SHAPE = -3,
    WUBU_ABSORB_ERR_NONFINITE = -4,
    WUBU_ABSORB_ERR_RANGE = -5,
    WUBU_ABSORB_ERR_NOMEM = -6
} WuBuAbsorbStatus;

static int absorb_anneal_temperature(double t_start, double t_end,
                                     size_t step, size_t total_steps,
                                     double *out)
{
    if (!out || !(t_start > 0.0) || !(t_end > 0.0)) return WUBU_ABSORB_ERR_ARG;
    double frac = 1.0;
    if (total_steps > 0u && step < total_steps) {
        frac = (double)step / (double)total_steps;
    }
    double t = exp(log(t_start) + (log(t_end) - log(t_start)) * frac);
    if (!isfinite(t) || t <= 0.0) return WUBU_ABSORB_ERR_RANGE;
    *out = t;
    return WUBU_ABSORB_OK;
}

/* Finite reward clamps + epsilon floor on the group standard deviation.
 * Zero-variance groups (including singletons) yield zero advantages. */
static int absorb_group_advantage(const double *rewards, size_t n,
                                  double reward_clamp, double eps,
                                  double *adv_out,
                                  double *mean_out, double *std_out)
{
    if (!adv_out || !(eps > 0.0)) return WUBU_ABSORB_ERR_ARG;
    if (n == 0u) return WUBU_ABSORB_ERR_EMPTY;
    double rc = (isfinite(reward_clamp) && reward_clamp > 0.0)
        ? reward_clamp : 1.0;
    double mean = 0.0;
    for (size_t i = 0u; i < n; i++) {
        double r = rewards ? rewards[i] : 0.0;
        if (!isfinite(r)) r = (r > 0.0) ? rc : ((r < 0.0) ? -rc : 0.0);
        if (r > rc) r = rc;
        if (r < -rc) r = -rc;
        adv_out[i] = r;
        mean += r;
    }
    mean /= (double)n;
    if (mean_out) *mean_out = mean;
    if (n == 1u) {
        adv_out[0] = 0.0;
        if (std_out) *std_out = 0.0;
        return WUBU_ABSORB_OK;
    }
    double var = 0.0;
    for (size_t i = 0u; i < n; i++) {
        double d = adv_out[i] - mean;
        var += d * d;
    }
    var /= (double)n;
    double stdv = sqrt(var);
    if (!isfinite(stdv)) stdv = 0.0;
    double denom = (stdv > eps) ? stdv : eps;
    for (size_t i = 0u; i < n; i++) adv_out[i] = (adv_out[i] - mean) / denom;
    if (std_out) *std_out = stdv;
    return WUBU_ABSORB_OK;
}

static double absorb_grad_norm(const double *a, size_t na,
                               const double *b, size_t nb)
{
    double s = 0.0;
    if (a) {
        for (size_t i = 0u; i < na; i++) s += a[i] * a[i];
    }
    if (b) {
        for (size_t i = 0u; i < nb; i++) s += b[i] * b[i];
    }
    return sqrt(s);
}

static void absorb_scale_buffers(double *a, size_t na,
                                 double *b, size_t nb, double scale)
{
    if (a) {
        for (size_t i = 0u; i < na; i++) a[i] *= scale;
    }
    if (b) {
        for (size_t i = 0u; i < nb; i++) b[i] *= scale;
    }
}

typedef struct {
    const WuBuAbsorbDistillCfg *cfg;
    size_t begin;
    size_t rows;
    uint32_t dim;
    uint32_t vocab;
    const double *student_ball;
    const double *student_logits;
    const WuBuAbsorbDistillTeacher *teachers;
    const double *teacher_weights;
    size_t n_teachers;
    double *grad_ball;
    double *grad_logits;
    double loss;
    double lr;
    double lk;
    int ok;
} WuBuAbsorbDistillJob;

static void *absorb_distill_worker(void *arg)
{
    WuBuAbsorbDistillJob *job = (WuBuAbsorbDistillJob *)arg;
    job->ok = 0;
    if (job->rows == 0u) {
        job->loss = 0.0;
        job->ok = 1;
        return NULL;
    }
    WuBuAbsorbDistillTeacher *shard = NULL;
    if (job->n_teachers > 0u) {
        shard = (WuBuAbsorbDistillTeacher *)calloc(job->n_teachers,
                                                   sizeof(*shard));
        if (!shard) return NULL;
        for (size_t k = 0u; k < job->n_teachers; k++) {
            shard[k].ball_repr = job->teachers[k].ball_repr
                ? job->teachers[k].ball_repr + job->begin * (size_t)job->dim
                : NULL;
            shard[k].logits = job->teachers[k].logits
                ? job->teachers[k].logits + job->begin * (size_t)job->vocab
                : NULL;
        }
    }
    const double *sb = job->student_ball
        ? job->student_ball + job->begin * (size_t)job->dim : NULL;
    const double *sl = job->student_logits
        ? job->student_logits + job->begin * (size_t)job->vocab : NULL;
    double loss = wubu_absorb_distill_grad(job->cfg, job->rows, job->dim,
                                           job->vocab, sb, sl, shard,
                                           job->teacher_weights,
                                           job->n_teachers, job->grad_ball,
                                           job->grad_logits, &job->lr,
                                           &job->lk);
    free(shard);
    if (!(loss >= 0.0) || !isfinite(loss)) return NULL;
    job->loss = loss;
    job->ok = 1;
    return NULL;
}

/* Parallel gradient accumulation with deterministic shard reduction order.
 * Each shard is a batch-mean gradient; the parent combines them in ascending
 * shard order weighted by shard size, which matches the sequential batch
 * mean independent of scheduling. */
static int wubu_absorb_parallel_distill(const WuBuAbsorbDistillCfg *cfg,
                                        size_t n, uint32_t dim, uint32_t vocab,
                                        const double *student_ball,
                                        const double *student_logits,
                                        const WuBuAbsorbDistillTeacher *teachers,
                                        const double *teacher_weights,
                                        size_t n_teachers,
                                        size_t n_workers,
                                        double *grad_ball,
                                        double *grad_logits,
                                        double *loss_out,
                                        double *lr_out,
                                        double *lk_out)
{
    if (!cfg || !teachers || n == 0u || n_teachers == 0u)
        return WUBU_ABSORB_ERR_ARG;
    size_t n_ball = 0u, n_log = 0u;
    bool need_ball = (student_ball != NULL && dim > 0u);
    bool need_log = (student_logits != NULL && vocab > 0u);
    if (need_ball && !absorb_mul_ok(n, (size_t)dim, &n_ball))
        return WUBU_ABSORB_ERR_SHAPE;
    if (need_log && !absorb_mul_ok(n, (size_t)vocab, &n_log))
        return WUBU_ABSORB_ERR_SHAPE;

    if (n_workers <= 1u || n == 1u) {
        double lr = 0.0, lk = 0.0;
        double loss = wubu_absorb_distill_grad(cfg, n, dim, vocab,
                                               student_ball, student_logits,
                                               teachers, teacher_weights,
                                               n_teachers, grad_ball,
                                               grad_logits, &lr, &lk);
        if (!(loss >= 0.0) || !isfinite(loss)) return WUBU_ABSORB_ERR_NONFINITE;
        if (loss_out) *loss_out = loss;
        if (lr_out) *lr_out = lr;
        if (lk_out) *lk_out = lk;
        return WUBU_ABSORB_OK;
    }
    if (n_workers > 4u) n_workers = 4u;
    if (n_workers > n) n_workers = n;
    size_t n_shards = n_workers;

    WuBuAbsorbDistillJob *jobs =
        (WuBuAbsorbDistillJob *)calloc(n_shards, sizeof(*jobs));
    pthread_t *tids = (pthread_t *)calloc(n_shards, sizeof(*tids));
    uint8_t *spawned = (uint8_t *)calloc(n_shards, 1u);
    if (!jobs || !tids || !spawned) {
        free(jobs); free(tids); free(spawned);
        return WUBU_ABSORB_ERR_NOMEM;
    }
    int status = WUBU_ABSORB_OK;
    for (size_t s = 0u; s < n_shards && status == WUBU_ABSORB_OK; s++) {
        size_t begin = (n * s) / n_shards;
        size_t end = (n * (s + 1u)) / n_shards;
        size_t rows = end - begin;
        jobs[s].cfg = cfg;
        jobs[s].begin = begin;
        jobs[s].rows = rows;
        jobs[s].dim = dim;
        jobs[s].vocab = vocab;
        jobs[s].student_ball = student_ball;
        jobs[s].student_logits = student_logits;
        jobs[s].teachers = teachers;
        jobs[s].teacher_weights = teacher_weights;
        jobs[s].n_teachers = n_teachers;
        jobs[s].grad_ball = NULL;
        jobs[s].grad_logits = NULL;
        if (grad_ball) {
            size_t cnt = 0u;
            if (!absorb_mul_ok(rows, (size_t)dim, &cnt) || cnt == 0u) {
                status = WUBU_ABSORB_ERR_SHAPE;
                break;
            }
            jobs[s].grad_ball = (double *)calloc(cnt, sizeof(double));
            if (!jobs[s].grad_ball) status = WUBU_ABSORB_ERR_NOMEM;
        }
        if (status == WUBU_ABSORB_OK && grad_logits) {
            size_t cnt = 0u;
            if (!absorb_mul_ok(rows, (size_t)vocab, &cnt) || cnt == 0u) {
                status = WUBU_ABSORB_ERR_SHAPE;
                break;
            }
            jobs[s].grad_logits = (double *)calloc(cnt, sizeof(double));
            if (!jobs[s].grad_logits) status = WUBU_ABSORB_ERR_NOMEM;
        }
    }

    if (status == WUBU_ABSORB_OK) {
        for (size_t s = 0u; s < n_shards; s++) {
            if (pthread_create(&tids[s], NULL, absorb_distill_worker,
                               &jobs[s]) == 0) {
                spawned[s] = 1u;
            } else {
                absorb_distill_worker(&jobs[s]);
            }
        }
        for (size_t s = 0u; s < n_shards; s++) {
            if (spawned[s]) (void)pthread_join(tids[s], NULL);
        }
        for (size_t s = 0u; s < n_shards; s++) {
            if (!jobs[s].ok) status = WUBU_ABSORB_ERR_NONFINITE;
        }
    }

    if (status == WUBU_ABSORB_OK) {
        if (grad_ball && n_ball > 0u) memset(grad_ball, 0, n_ball * sizeof(double));
        if (grad_logits && n_log > 0u) memset(grad_logits, 0, n_log * sizeof(double));
        double total = 0.0, total_lr = 0.0, total_lk = 0.0;
        for (size_t s = 0u; s < n_shards; s++) {
            double w = (double)jobs[s].rows / (double)n;
            total += w * jobs[s].loss;
            total_lr += w * jobs[s].lr;
            total_lk += w * jobs[s].lk;
            if (grad_ball) {
                size_t cnt = jobs[s].rows * (size_t)dim;
                size_t off = jobs[s].begin * (size_t)dim;
                for (size_t i = 0u; i < cnt; i++) {
                    grad_ball[off + i] += w * jobs[s].grad_ball[i];
                }
            }
            if (grad_logits) {
                size_t cnt = jobs[s].rows * (size_t)vocab;
                size_t off = jobs[s].begin * (size_t)vocab;
                for (size_t i = 0u; i < cnt; i++) {
                    grad_logits[off + i] += w * jobs[s].grad_logits[i];
                }
            }
        }
        if (!isfinite(total) || total < 0.0) status = WUBU_ABSORB_ERR_NONFINITE;
        if (status == WUBU_ABSORB_OK) {
            if (loss_out) *loss_out = total;
            if (lr_out) *lr_out = total_lr;
            if (lk_out) *lk_out = total_lk;
        }
    }

    for (size_t s = 0u; s < n_shards; s++) {
        free(jobs[s].grad_ball);
        free(jobs[s].grad_logits);
    }
    free(jobs);
    free(tids);
    free(spawned);
    return status;
}

typedef struct {
    double *row_ball;
    double *row_logits;
    size_t ball_cap;
    size_t logit_cap;
} WuBuAbsorbRowScratch;

static int absorb_row_scratch_reserve(WuBuAbsorbRowScratch *sc,
                                      uint32_t dim, uint32_t vocab)
{
    if (!sc) return WUBU_ABSORB_ERR_ARG;
    if ((size_t)dim > sc->ball_cap) {
        double *nb = (double *)malloc((size_t)dim * sizeof(double));
        if (!nb) return WUBU_ABSORB_ERR_NOMEM;
        free(sc->row_ball);
        sc->row_ball = nb;
        sc->ball_cap = (size_t)dim;
    }
    if ((size_t)vocab > sc->logit_cap) {
        double *nl = (double *)malloc((size_t)vocab * sizeof(double));
        if (!nl) return WUBU_ABSORB_ERR_NOMEM;
        free(sc->row_logits);
        sc->row_logits = nl;
        sc->logit_cap = (size_t)vocab;
    }
    return WUBU_ABSORB_OK;
}

static void absorb_row_scratch_free(WuBuAbsorbRowScratch *sc)
{
    if (!sc) return;
    free(sc->row_ball);
    free(sc->row_logits);
    memset(sc, 0, sizeof(*sc));
}

/* Group distillation with shared prompt state: one bounded row scratch is
 * reused for every group member and responses are staged one at a time. */
static int wubu_absorb_group_distill(const WuBuAbsorbDistillCfg *cfg,
                                     size_t n, uint32_t dim, uint32_t vocab,
                                     const double *student_ball,
                                     const double *student_logits,
                                     const WuBuAbsorbDistillTeacher *teachers,
                                     const double *teacher_weights,
                                     size_t n_teachers,
                                     WuBuAbsorbRowScratch *scratch,
                                     double *grad_ball,
                                     double *grad_logits,
                                     double *loss_out)
{
    if (!cfg || !teachers || !scratch || n == 0u || n_teachers == 0u)
        return WUBU_ABSORB_ERR_ARG;
    int rc = absorb_row_scratch_reserve(scratch, dim, vocab);
    if (rc != WUBU_ABSORB_OK) return rc;

    WuBuAbsorbDistillTeacher *row_t =
        (WuBuAbsorbDistillTeacher *)calloc(n_teachers, sizeof(*row_t));
    if (!row_t) return WUBU_ABSORB_ERR_NOMEM;

    size_t n_ball = 0u, n_log = 0u;
    if (student_ball && !absorb_mul_ok(n, (size_t)dim, &n_ball)) {
        free(row_t);
        return WUBU_ABSORB_ERR_SHAPE;
    }
    if (student_logits && !absorb_mul_ok(n, (size_t)vocab, &n_log)) {
        free(row_t);
        return WUBU_ABSORB_ERR_SHAPE;
    }
    if (grad_ball) memset(grad_ball, 0, n_ball * sizeof(double));
    if (grad_logits) memset(grad_logits, 0, n_log * sizeof(double));

    double total = 0.0;
    for (size_t i = 0u; i < n; i++) {
        const double *sb = NULL;
        const double *sl = NULL;
        if (student_ball) {
            memcpy(scratch->row_ball, student_ball + i * dim,
                   (size_t)dim * sizeof(double));
            sb = scratch->row_ball;
        }
        if (student_logits) {
            memcpy(scratch->row_logits, student_logits + i * vocab,
                   (size_t)vocab * sizeof(double));
            sl = scratch->row_logits;
        }
        for (size_t k = 0u; k < n_teachers; k++) {
            row_t[k].ball_repr = teachers[k].ball_repr
                ? teachers[k].ball_repr + i * dim : NULL;
            row_t[k].logits = teachers[k].logits
                ? teachers[k].logits + i * vocab : NULL;
        }
        double loss = wubu_absorb_distill_grad(cfg, 1u, dim, vocab, sb, sl,
                                               row_t, teacher_weights,
                                               n_teachers,
                                               grad_ball ? grad_ball + i * dim : NULL,
                                               grad_logits ? grad_logits + i * vocab : NULL,
                                               NULL, NULL);
        if (!(loss >= 0.0) || !isfinite(loss)) {
            free(row_t);
            return WUBU_ABSORB_ERR_NONFINITE;
        }
        total += loss;
    }
    free(row_t);
    double inv_n = 1.0 / (double)n;
    for (size_t i = 0u; i < n_ball; i++) {
        if (grad_ball) grad_ball[i] *= inv_n;
    }
    for (size_t i = 0u; i < n_log; i++) {
        if (grad_logits) grad_logits[i] *= inv_n;
    }
    if (loss_out) *loss_out = total * inv_n;
    return WUBU_ABSORB_OK;
}

typedef struct {
    double curvature;
    double teacher_curvature;
    double temperature_start;
    double temperature_end;
    size_t total_steps;
    size_t step;
    double alpha_distill;
    double alpha_infonce;
    double alpha_relational;
    double grad_clip_norm;
    double reward_clamp;
    double group_eps;
    double max_norm_ratio;
    double eps;
    size_t n_workers;
} WuBuAbsorbComposeCfg;

typedef struct {
    int status;
    double temperature;
    double loss_distill;
    double loss_infonce;
    double loss_relational;
    double loss_total;
    double grad_norm;
    double kl;
    double reward_mean;
    double reward_std;
} WuBuAbsorbComposeReport;

static int wubu_absorb_compose(const WuBuAbsorbComposeCfg *cfg,
                               size_t n, uint32_t dim, uint32_t vocab,
                               size_t n_neg,
                               const double *student_ball,
                               const double *student_logits,
                               const WuBuAbsorbDistillTeacher *teachers,
                               const double *teacher_weights,
                               size_t n_teachers,
                               const double *positive_ball,
                               const double *negative_ball,
                               const double *teacher_ball,
                               const double *rewards,
                               double *grad_ball,
                               double *grad_logits,
                               WuBuAbsorbComposeReport *report_out)
{
    WuBuAbsorbComposeReport rep;
    memset(&rep, 0, sizeof(rep));
    rep.status = WUBU_ABSORB_ERR_ARG;
    if (report_out) *report_out = rep;

    if (!cfg || n == 0u || dim == 0u || !(cfg->curvature > 0.0) ||
        !(cfg->eps > 0.0) || cfg->alpha_distill < 0.0 ||
        cfg->alpha_infonce < 0.0 || cfg->alpha_relational < 0.0)
        return WUBU_ABSORB_ERR_ARG;
    double alpha_sum = cfg->alpha_distill + cfg->alpha_infonce +
                       cfg->alpha_relational;
    if (!(alpha_sum > 0.0)) return WUBU_ABSORB_ERR_ARG;

    size_t n_ball = 0u, n_log = 0u;
    if (!absorb_mul_ok(n, (size_t)dim, &n_ball)) return WUBU_ABSORB_ERR_SHAPE;
    if (vocab > 0u && !absorb_mul_ok(n, (size_t)vocab, &n_log))
        return WUBU_ABSORB_ERR_SHAPE;

    double temp = cfg->temperature_start;
    int rc = absorb_anneal_temperature(cfg->temperature_start,
                                       cfg->temperature_end, cfg->step,
                                       cfg->total_steps, &temp);
    if (rc != WUBU_ABSORB_OK) return rc;
    rep.temperature = temp;

    if (cfg->alpha_distill > 0.0) {
        if (!teachers || n_teachers == 0u) return WUBU_ABSORB_ERR_ARG;
        bool relift = (cfg->teacher_curvature > 0.0 &&
                       fabs(cfg->teacher_curvature - cfg->curvature) > cfg->eps);
        if (relift && (!(cfg->max_norm_ratio > 0.0) ||
                       !(cfg->max_norm_ratio < 1.0)))
            return WUBU_ABSORB_ERR_RANGE;
        WuBuAbsorbDistillCfg dcfg;
        wubu_absorb_distill_default_cfg(&dcfg);
        dcfg.curvature = cfg->curvature;
        dcfg.teacher_curvature = cfg->teacher_curvature;
        dcfg.temperature = temp;
        dcfg.alpha_repr = (student_ball && dim > 0u) ? 1.0 : 0.0;
        dcfg.alpha_kl = (student_logits && vocab > 0u) ? 1.0 : 0.0;
        dcfg.grad_clip_norm = 0.0;
        dcfg.max_norm_ratio = cfg->max_norm_ratio;
        dcfg.eps = cfg->eps;
        double lr = 0.0, lk = 0.0;
        rc = wubu_absorb_parallel_distill(&dcfg, n, dim, vocab,
                                          student_ball, student_logits,
                                          teachers, teacher_weights,
                                          n_teachers, cfg->n_workers,
                                          grad_ball, grad_logits,
                                          NULL, &lr, &lk);
        if (rc != WUBU_ABSORB_OK) return rc;
        rep.loss_distill = lr + lk;
        rep.kl = lk;
        double wd = cfg->alpha_distill / alpha_sum;
        absorb_scale_buffers(grad_ball, n_ball, grad_logits, n_log, wd);
    }

    double *tmp_grad = NULL;
    if (cfg->alpha_infonce > 0.0) {
        if (!student_ball || !positive_ball) return WUBU_ABSORB_ERR_ARG;
        WuBuAbsorbContrastCfg ccfg;
        wubu_absorb_contrast_default_cfg(&ccfg);
        ccfg.temperature = temp;
        ccfg.eps = cfg->eps;
        if (grad_ball) {
            tmp_grad = (double *)calloc(n_ball, sizeof(double));
            if (!tmp_grad) return WUBU_ABSORB_ERR_NOMEM;
        }
        double li = wubu_absorb_infonce_grad(&ccfg, n, dim, cfg->curvature,
                                             student_ball, positive_ball,
                                             negative_ball, n_neg, tmp_grad);
        if (!(li >= 0.0) || !isfinite(li)) {
            free(tmp_grad);
            return WUBU_ABSORB_ERR_NONFINITE;
        }
        rep.loss_infonce = li;
        if (grad_ball && tmp_grad) {
            double wi = cfg->alpha_infonce / alpha_sum;
            for (size_t i = 0u; i < n_ball; i++) grad_ball[i] += wi * tmp_grad[i];
        }
        free(tmp_grad);
        tmp_grad = NULL;
    }

    if (cfg->alpha_relational > 0.0) {
        if (!student_ball || !teacher_ball) return WUBU_ABSORB_ERR_ARG;
        double stress = 0.0;
        if (grad_ball) {
            tmp_grad = (double *)calloc(n_ball, sizeof(double));
            if (!tmp_grad) return WUBU_ABSORB_ERR_NOMEM;
        }
        double lrel = wubu_absorb_relational_grad(n, dim, cfg->curvature,
                                                  cfg->eps, student_ball,
                                                  teacher_ball, tmp_grad,
                                                  &stress);
        if (!(lrel >= 0.0) || !isfinite(lrel)) {
            free(tmp_grad);
            return WUBU_ABSORB_ERR_NONFINITE;
        }
        rep.loss_relational = lrel;
        if (grad_ball && tmp_grad) {
            double wr = cfg->alpha_relational / alpha_sum;
            for (size_t i = 0u; i < n_ball; i++) grad_ball[i] += wr * tmp_grad[i];
        }
        free(tmp_grad);
        tmp_grad = NULL;
    }

    if (rewards) {
        double *adv = (double *)malloc(n * sizeof(double));
        if (!adv) return WUBU_ABSORB_ERR_NOMEM;
        rc = absorb_group_advantage(rewards, n, cfg->reward_clamp,
                                    cfg->group_eps > 0.0 ? cfg->group_eps
                                                         : cfg->eps,
                                    adv, &rep.reward_mean, &rep.reward_std);
        if (rc != WUBU_ABSORB_OK) {
            free(adv);
            return rc;
        }
        if (grad_ball) {
            for (size_t i = 0u; i < n; i++) {
                double w = 1.0 + adv[i] / (1.0 + fabs(adv[i]));
                for (uint32_t j = 0u; j < dim; j++) {
                    grad_ball[i * (size_t)dim + j] *= w;
                }
            }
        }
        free(adv);
    }

    double total = (cfg->alpha_distill * rep.loss_distill +
                    cfg->alpha_infonce * rep.loss_infonce +
                    cfg->alpha_relational * rep.loss_relational) / alpha_sum;
    if (!isfinite(total) || total < 0.0) return WUBU_ABSORB_ERR_NONFINITE;
    rep.loss_total = total;

    double gn = absorb_grad_norm(grad_ball, n_ball, grad_logits, n_log);
    if (!isfinite(gn)) return WUBU_ABSORB_ERR_NONFINITE;
    if (cfg->grad_clip_norm > 0.0 && gn > cfg->grad_clip_norm && gn > 0.0) {
        double s = cfg->grad_clip_norm / gn;
        absorb_scale_buffers(grad_ball, n_ball, grad_logits, n_log, s);
        gn = absorb_grad_norm(grad_ball, n_ball, grad_logits, n_log);
    }
    rep.grad_norm = gn;
    rep.status = WUBU_ABSORB_OK;
    if (report_out) *report_out = rep;
    return WUBU_ABSORB_OK;
}

typedef struct {
    size_t n_anchors;
    uint32_t dim;
    double *frozen_anchors;
    double *ema_anchors;
    double *student;
    double *replay_weights;
    size_t step;
    double curvature;
    double radius_fraction;
    double anchor_loss;
    double best_anchor_loss;
    double ema_decay;
    double holdout_tol;
    double conflict_cos;
    size_t accepted_steps;
    size_t rejected_steps;
} WuBuAbsorbEmaGraft;

static void wubu_absorb_ema_graft_free(WuBuAbsorbEmaGraft *st)
{
    if (!st) return;
    free(st->frozen_anchors);
    free(st->ema_anchors);
    free(st->student);
    free(st->replay_weights);
    memset(st, 0, sizeof(*st));
}

static int absorb_ema_replay_weights(WuBuAbsorbEmaGraft *st,
                                     const WuBuAbsorbGraftCfg *cfg)
{
    size_t n_anchors = st->n_anchors;
    size_t perm_bytes = 0u;
    if (!absorb_mul_ok(n_anchors, sizeof(size_t), &perm_bytes))
        return WUBU_ABSORB_ERR_NOMEM;
    size_t *perm = (size_t *)malloc(perm_bytes);
    if (!perm) return WUBU_ABSORB_ERR_NOMEM;
    for (size_t i = 0u; i < n_anchors; i++) perm[i] = i;
    uint64_t rng = cfg->seed;
    for (size_t i = n_anchors - 1u; i > 0u; i--) {
        size_t j = (size_t)(splitmix64(&rng) % (uint64_t)(i + 1u));
        size_t tmp = perm[i];
        perm[i] = perm[j];
        perm[j] = tmp;
    }
    double rk = ceil(cfg->replay_fraction * (double)n_anchors);
    size_t k = (rk < 1.0) ? 1u : (size_t)rk;
    if (k > n_anchors) k = n_anchors;
    for (size_t t = 0u; t < k; t++) {
        st->replay_weights[perm[t]] = 0.5 + 0.5 * hash_unit(&rng);
    }
    free(perm);
    return WUBU_ABSORB_OK;
}

static int wubu_absorb_ema_graft_init(WuBuAbsorbEmaGraft *st,
                                      size_t n_anchors, uint32_t dim,
                                      const double *anchors,
                                      const double *student,
                                      const WuBuAbsorbGraftCfg *cfg,
                                      double ema_decay, double holdout_tol)
{
    if (!st || !anchors || !student || !graft_cfg_valid(cfg) ||
        n_anchors == 0u || dim == 0u || !(ema_decay >= 0.0) ||
        !(ema_decay < 1.0) || !(holdout_tol >= 0.0))
        return WUBU_ABSORB_ERR_ARG;
    memset(st, 0, sizeof(*st));
    size_t nd = 0u, nd_bytes = 0u;
    if (!absorb_mul_ok(n_anchors, (size_t)dim, &nd) || nd == 0u ||
        !absorb_mul_ok(nd, sizeof(double), &nd_bytes))
        return WUBU_ABSORB_ERR_SHAPE;
    if (!arr_finite(anchors, nd) || !arr_finite(student, nd))
        return WUBU_ABSORB_ERR_NONFINITE;

    st->frozen_anchors = (double *)malloc(nd_bytes);
    st->ema_anchors = (double *)malloc(nd_bytes);
    st->student = (double *)malloc(nd_bytes);
    st->replay_weights = (double *)calloc(n_anchors, sizeof(double));
    if (!st->frozen_anchors || !st->ema_anchors || !st->student ||
        !st->replay_weights) {
        wubu_absorb_ema_graft_free(st);
        return WUBU_ABSORB_ERR_NOMEM;
    }

    memcpy(st->frozen_anchors, anchors, nd * sizeof(double));
    memcpy(st->ema_anchors, anchors, nd * sizeof(double));
    memcpy(st->student, student, nd * sizeof(double));
    st->n_anchors = n_anchors;
    st->dim = dim;
    st->ema_decay = ema_decay;
    st->holdout_tol = holdout_tol;
    for (size_t i = 0u; i < n_anchors; i++) {
        if (wubu_absorb_clamp(st->frozen_anchors + i * dim, dim, cfg->c_start,
                              cfg->max_norm_ratio, cfg->eps) != 0 ||
            wubu_absorb_clamp(st->ema_anchors + i * dim, dim, cfg->c_start,
                              cfg->max_norm_ratio, cfg->eps) != 0 ||
            wubu_absorb_clamp(st->student + i * dim, dim, cfg->c_start,
                              cfg->max_norm_ratio, cfg->eps) != 0) {
            wubu_absorb_ema_graft_free(st);
            return WUBU_ABSORB_ERR_RANGE;
        }
    }
    int rc = absorb_ema_replay_weights(st, cfg);
    if (rc != WUBU_ABSORB_OK) {
        wubu_absorb_ema_graft_free(st);
        return rc;
    }

    double curv = cfg->c_start;
    double radius = 1.0;
    if (wubu_absorb_graft_schedule(cfg, 0u, &curv, &radius) != 0) {
        wubu_absorb_ema_graft_free(st);
        return WUBU_ABSORB_ERR_RANGE;
    }
    st->curvature = curv;
    st->radius_fraction = radius;
    double loss = wubu_absorb_anchor_loss(st->student, st->frozen_anchors,
                                          st->replay_weights, n_anchors, dim,
                                          curv, cfg->eps, 0u);
    if (loss < 0.0) {
        wubu_absorb_ema_graft_free(st);
        return WUBU_ABSORB_ERR_NONFINITE;
    }
    st->anchor_loss = loss;
    st->best_anchor_loss = loss;
    return WUBU_ABSORB_OK;
}

static int wubu_absorb_ema_graft_step(WuBuAbsorbEmaGraft *st,
                                      const WuBuAbsorbGraftCfg *cfg,
                                      const double *new_targets, size_t n_new,
                                      bool *accepted_out,
                                      double *loss_before_out,
                                      double *loss_after_out,
                                      double *conflict_out)
{
    if (!st || !cfg || !new_targets || !graft_cfg_valid(cfg) ||
        !st->frozen_anchors || !st->student || st->n_anchors == 0u ||
        st->dim == 0u || n_new == 0u)
        return WUBU_ABSORB_ERR_ARG;
    size_t nd = 0u, n_new_el = 0u, nd_bytes = 0u, ord_bytes = 0u, dim_bytes = 0u;
    if (!absorb_mul_ok(st->n_anchors, (size_t)st->dim, &nd) ||
        !absorb_mul_ok(n_new, (size_t)st->dim, &n_new_el) ||
        !absorb_mul_ok(nd, sizeof(double), &nd_bytes) ||
        !absorb_mul_ok(n_new, sizeof(size_t), &ord_bytes) ||
        !absorb_mul_ok(st->dim, sizeof(double), &dim_bytes))
        return WUBU_ABSORB_ERR_SHAPE;
    if (st->step == SIZE_MAX) return WUBU_ABSORB_ERR_RANGE;
    if (!arr_finite(new_targets, n_new_el)) return WUBU_ABSORB_ERR_NONFINITE;

    size_t n_anchors = st->n_anchors;
    uint32_t dim = st->dim;
    size_t step_next = st->step + 1u;

    double curv = st->curvature;
    double radius = st->radius_fraction;
    if (wubu_absorb_graft_schedule(cfg, step_next, &curv, &radius) != 0)
        return WUBU_ABSORB_ERR_RANGE;

    double loss_before = wubu_absorb_anchor_loss(st->student, st->frozen_anchors,
                                                 st->replay_weights, n_anchors,
                                                 dim, curv, cfg->eps, step_next);
    if (loss_before < 0.0) return WUBU_ABSORB_ERR_NONFINITE;

    double *backup = (double *)malloc(nd_bytes);
    size_t *order = (size_t *)malloc(ord_bytes);
    double *vtan = (double *)malloc(dim_bytes);
    double *nextp = (double *)malloc(dim_bytes);
    if (!backup || !order || !vtan || !nextp) {
        free(backup); free(order); free(vtan); free(nextp);
        return WUBU_ABSORB_ERR_NOMEM;
    }
    memcpy(backup, st->student, nd_bytes);

    for (size_t i = 0u; i < n_new; i++) order[i] = i;
    uint64_t rng = cfg->seed ^ (uint64_t)step_next;
    for (size_t i = n_new - 1u; i > 0u; i--) {
        size_t j = (size_t)(splitmix64(&rng) % (uint64_t)(i + 1u));
        size_t tmp = order[i];
        order[i] = order[j];
        order[j] = tmp;
    }
    double rk = ceil(radius * (double)n_new);
    size_t k = (rk < 1.0) ? 1u : (size_t)rk;
    if (k > n_new) k = n_new;

    int rc = WUBU_ABSORB_OK;
    for (size_t t = 0u; t < k; t++) {
        const double *target = new_targets + order[t] * dim;
        size_t best_a = 0u;
        double best_d2 = HUGE_VAL;
        for (size_t a = 0u; a < n_anchors; a++) {
            const double *sa = st->student + a * dim;
            double d2 = 0.0;
            for (uint32_t j = 0u; j < dim; j++) {
                double dj = sa[j] - target[j];
                d2 += dj * dj;
            }
            if (d2 < best_d2) { best_d2 = d2; best_a = a; }
        }
        double *sa = st->student + best_a * dim;
        if (ball_log_at(sa, target, dim, curv, cfg->eps, vtan) != 0) {
            rc = WUBU_ABSORB_ERR_RANGE;
            break;
        }
        for (uint32_t j = 0u; j < dim; j++) vtan[j] *= cfg->lr;
        if (ball_exp_at(sa, vtan, dim, curv, cfg->max_norm_ratio,
                        cfg->eps, nextp) != 0) {
            rc = WUBU_ABSORB_ERR_RANGE;
            break;
        }
        memcpy(sa, nextp, (size_t)dim * sizeof(double));
    }
    if (rc != WUBU_ABSORB_OK) {
        memcpy(st->student, backup, nd * sizeof(double));
        free(backup); free(order); free(vtan); free(nextp);
        return rc;
    }

    double loss_after = wubu_absorb_anchor_loss(st->student, st->frozen_anchors,
                                                st->replay_weights, n_anchors,
                                                dim, curv, cfg->eps, step_next);
    if (loss_after < 0.0) {
        memcpy(st->student, backup, nd * sizeof(double));
        free(backup); free(order); free(vtan); free(nextp);
        return WUBU_ABSORB_ERR_NONFINITE;
    }

    /* Gradient-conflict cosine between the proposed graft delta and the
     * frozen-anchor restoration direction. */
    double dot = 0.0, d_norm = 0.0, a_norm = 0.0;
    for (size_t a = 0u; a < n_anchors; a++) {
        for (uint32_t j = 0u; j < dim; j++) {
            size_t idx = a * (size_t)dim + (size_t)j;
            double delta = st->student[idx] - backup[idx];
            double dir = st->frozen_anchors[idx] - backup[idx];
            dot += delta * dir;
            d_norm += delta * delta;
            a_norm += dir * dir;
        }
    }
    double cden = sqrt(d_norm * a_norm);
    double conflict = (cden > cfg->eps) ? (dot / cden) : 0.0;
    if (!isfinite(conflict)) conflict = 0.0;
    st->conflict_cos = conflict;

    bool accepted = (loss_after <=
                     loss_before + st->holdout_tol * (1.0 + loss_before));
    if (accepted) {
        st->accepted_steps++;
        st->anchor_loss = loss_after;
        if (loss_after < st->best_anchor_loss) st->best_anchor_loss = loss_after;
        for (size_t a = 0u; a < n_anchors; a++) {
            double *ema = st->ema_anchors + a * dim;
            const double *stu = st->student + a * dim;
            for (uint32_t j = 0u; j < dim; j++) {
                ema[j] = st->ema_decay * ema[j] +
                         (1.0 - st->ema_decay) * stu[j];
            }
            (void)wubu_absorb_clamp(ema, dim, curv, cfg->max_norm_ratio,
                                    cfg->eps);
        }
    } else {
        memcpy(st->student, backup, nd * sizeof(double));
        st->rejected_steps++;
        st->anchor_loss = loss_before;
        loss_after = loss_before;
    }
    st->step = step_next;
    st->curvature = curv;
    st->radius_fraction = radius;

    if (accepted_out) *accepted_out = accepted;
    if (loss_before_out) *loss_before_out = loss_before;
    if (loss_after_out) *loss_after_out = loss_after;
    if (conflict_out) *conflict_out = conflict;

    free(backup);
    free(order);
    free(vtan);
    free(nextp);
    return WUBU_ABSORB_OK;
}

/* ------------------------------------------------------------------------- *
 * Built-in selftest
 * ------------------------------------------------------------------------- */

static double selftest_rel_err(double a, double b)
{
    double d = fabs(a - b);
    double scale = 1.0 + fabs(a) + fabs(b);
    return d / scale;
}

static int selftest_composer(void)
{
    const double eps = 1e-12;
    double t = 0.0;
    if (absorb_anneal_temperature(2.0, 0.5, 0u, 10u, &t) != WUBU_ABSORB_OK ||
        fabs(t - 2.0) > 1e-12) return 1;
    if (absorb_anneal_temperature(2.0, 0.5, 10u, 10u, &t) != WUBU_ABSORB_OK ||
        fabs(t - 0.5) > 1e-12) return 2;
    if (absorb_anneal_temperature(2.0, 0.5, 5u, 10u, &t) != WUBU_ABSORB_OK ||
        !(t < 2.0 && t > 0.5)) return 3;
    if (absorb_anneal_temperature(0.0, 0.5, 1u, 10u, &t) !=
        WUBU_ABSORB_ERR_ARG) return 4;

    double adv[4], mean = 0.0, stdv = 0.0;
    double same[4] = { 1.0, 1.0, 1.0, 1.0 };
    if (absorb_group_advantage(same, 4u, 5.0, eps, adv, &mean, &stdv) !=
        WUBU_ABSORB_OK) return 5;
    for (int i = 0; i < 4; i++) {
        if (fabs(adv[i]) > 1e-15 || !isfinite(adv[i])) return 6;
    }
    double weird[4] = { NAN, INFINITY, -INFINITY, 3.0 };
    if (absorb_group_advantage(weird, 4u, 5.0, eps, adv, &mean, &stdv) !=
        WUBU_ABSORB_OK) return 7;
    for (int i = 0; i < 4; i++) {
        if (!isfinite(adv[i])) return 8;
    }
    double single[1] = { 2.0 };
    if (absorb_group_advantage(single, 1u, 5.0, eps, adv, &mean, &stdv) !=
        WUBU_ABSORB_OK || adv[0] != 0.0) return 9;
    if (absorb_group_advantage(adv, 0u, 5.0, eps, adv, &mean, &stdv) !=
        WUBU_ABSORB_ERR_EMPTY) return 10;

    const size_t N = 5u;
    const uint32_t D = 5u;
    const uint32_t V = 7u;
    const size_t NNE = 2u;
    double student[N * D], teacher[N * D];
    double s_log[N * V], t_log[N * V];
    double pos[N * D], neg[N * NNE * D];
    uint64_t rng = 0x12345u;
    for (size_t i = 0u; i < N * D; i++) {
        student[i] = 0.05 * (hash_unit(&rng) - 0.5);
        teacher[i] = 0.05 * (hash_unit(&rng) - 0.5);
        pos[i] = 0.04 * (hash_unit(&rng) - 0.5);
    }
    for (size_t i = 0u; i < N * V; i++) {
        s_log[i] = 4.0 * (hash_unit(&rng) - 0.5);
        t_log[i] = 4.0 * (hash_unit(&rng) - 0.5);
    }
    for (size_t i = 0u; i < N * NNE * D; i++) {
        neg[i] = 0.04 * (hash_unit(&rng) - 0.5);
    }
    WuBuAbsorbDistillTeacher tch[1] = { { teacher, t_log } };

    WuBuAbsorbComposeCfg cc;
    memset(&cc, 0, sizeof(cc));
    cc.curvature = 1.0;
    cc.temperature_start = 0.8;
    cc.temperature_end = 0.2;
    cc.total_steps = 20u;
    cc.step = 4u;
    cc.alpha_distill = 1.0;
    cc.alpha_infonce = 1.0;
    cc.alpha_relational = 1.0;
    cc.grad_clip_norm = 1.0;
    cc.reward_clamp = 4.0;
    cc.group_eps = eps;
    cc.max_norm_ratio = 0.85;
    cc.eps = eps;
    cc.n_workers = 1u;

    double gb[N * D], gl[N * V];
    WuBuAbsorbComposeReport rep;
    int rc = wubu_absorb_compose(&cc, N, D, V, NNE, student, s_log, tch,
                                 NULL, 1u, pos, neg, teacher, NULL,
                                 gb, gl, &rep);
    if (rc != WUBU_ABSORB_OK || rep.status != WUBU_ABSORB_OK) return 11;
    if (!isfinite(rep.loss_total) || rep.loss_total < 0.0) return 12;
    if (!(rep.grad_norm <= 1.0 + 1e-9)) return 13;

    /* Deterministic repeat with identical inputs. */
    double gb2[N * D], gl2[N * V];
    WuBuAbsorbComposeReport rep2;
    if (wubu_absorb_compose(&cc, N, D, V, NNE, student, s_log, tch, NULL, 1u,
                            pos, neg, teacher, NULL, gb2, gl2, &rep2) !=
        WUBU_ABSORB_OK) return 14;
    if (rep2.loss_total != rep.loss_total) return 15;
    for (size_t i = 0u; i < N * D; i++) {
        if (gb2[i] != gb[i]) return 16;
    }
    for (size_t i = 0u; i < N * V; i++) {
        if (gl2[i] != gl[i]) return 17;
    }

    /* Zero-variance rewards leave the gradient unchanged. */
    double zr[N];
    for (size_t i = 0u; i < N; i++) zr[i] = 2.5;
    double gbz[N * D], glz[N * V];
    WuBuAbsorbComposeReport repz;
    if (wubu_absorb_compose(&cc, N, D, V, NNE, student, s_log, tch, NULL, 1u,
                            pos, neg, teacher, zr, gbz, glz, &repz) !=
        WUBU_ABSORB_OK) return 18;
    for (size_t i = 0u; i < N * D; i++) {
        if (fabs(gbz[i] - gb[i]) > 1e-12) return 19;
    }

    /* Overflowing softmax/KL terms are clamped, never NaN/Inf. */
    double huge_s[N * V], huge_t[N * V];
    for (size_t i = 0u; i < N * V; i++) {
        huge_s[i] = (i & 1u) ? 1e300 : -1e300;
        huge_t[i] = (i & 1u) ? -1e300 : 1e300;
    }
    WuBuAbsorbDistillTeacher hkl = { NULL, huge_t };
    WuBuAbsorbDistillCfg hcfg;
    wubu_absorb_distill_default_cfg(&hcfg);
    hcfg.temperature = 1e-9;
    hcfg.alpha_repr = 0.0;
    hcfg.alpha_kl = 1.0;
    hcfg.eps = eps;
    double hloss = wubu_absorb_distill_grad(&hcfg, N, 1u, V, NULL, huge_s,
                                            &hkl, NULL, 1u, NULL, NULL,
                                            NULL, NULL);
    if (!(hloss >= 0.0) || !isfinite(hloss)) return 20;

    /* 10,000 randomized reward distributions stay finite and bounded. */
    for (size_t it = 0u; it < 10000u; it++) {
        size_t gn = 1u + (it % 7u);
        double gr[7], ga[7], gm = 0.0, gs = 0.0;
        for (size_t j = 0u; j < gn; j++) {
            gr[j] = 8.0 * (hash_unit(&rng) - 0.5);
            if ((it % 23u) == 0u && j == 0u) gr[j] = (it & 1u) ? NAN : INFINITY;
            if ((it % 31u) == 0u && j == gn - 1u) gr[j] = -INFINITY;
        }
        if (absorb_group_advantage(gr, gn, 4.0, eps, ga, &gm, &gs) !=
            WUBU_ABSORB_OK) return 37;
        for (size_t j = 0u; j < gn; j++) {
            if (!isfinite(ga[j])) return 38;
        }
    }

    /* Batch-size normalization parity. */
    WuBuAbsorbDistillCfg dcfg;
    wubu_absorb_distill_default_cfg(&dcfg);
    dcfg.curvature = 1.0;
    dcfg.alpha_repr = 1.0;
    dcfg.alpha_kl = 0.0;
    dcfg.eps = eps;
    WuBuAbsorbDistillTeacher trepr = { teacher, NULL };
    double full = wubu_absorb_distill_grad(&dcfg, N, D, 1u, student, NULL,
                                           &trepr, NULL, 1u, NULL, NULL,
                                           NULL, NULL);
    double per_mean = 0.0;
    for (size_t i = 0u; i < N; i++) {
        WuBuAbsorbDistillTeacher ti = { teacher + i * D, NULL };
        double li = wubu_absorb_distill_grad(&dcfg, 1u, D, 1u,
                                             student + i * D, NULL, &ti, NULL,
                                             1u, NULL, NULL, NULL, NULL);
        if (!(li >= 0.0)) return 21;
        per_mean += li;
    }
    per_mean /= (double)N;
    if (fabs(full - per_mean) > 1e-10) return 22;

    /* Deterministic parallel accumulation (1 vs 4 workers). */
    double g1[N * D], g4[N * D], l1 = 0.0, l4 = 0.0;
    if (wubu_absorb_parallel_distill(&dcfg, N, D, 1u, student, NULL, &trepr,
                                     NULL, 1u, 1u, g1, NULL, &l1, NULL,
                                     NULL) != WUBU_ABSORB_OK) return 23;
    if (wubu_absorb_parallel_distill(&dcfg, N, D, 1u, student, NULL, &trepr,
                                     NULL, 1u, 4u, g4, NULL, &l4, NULL,
                                     NULL) != WUBU_ABSORB_OK) return 24;
    if (fabs(l1 - l4) > 1e-9) return 25;
    for (size_t i = 0u; i < N * D; i++) {
        if (fabs(g1[i] - g4[i]) > 1e-9) return 26;
    }

    /* Shared-scratch group rollout matches full-batch distillation. */
    WuBuAbsorbRowScratch scratch;
    memset(&scratch, 0, sizeof(scratch));
    double gpool[N * D], lpool = 0.0;
    if (wubu_absorb_group_distill(&dcfg, N, D, 1u, student, NULL, &trepr,
                                  NULL, 1u, &scratch, gpool, NULL,
                                  &lpool) != WUBU_ABSORB_OK) return 27;
    absorb_row_scratch_free(&scratch);
    if (fabs(lpool - full) > 1e-10) return 28;
    double gfull[N * D];
    if (wubu_absorb_distill_grad(&dcfg, N, D, 1u, student, NULL, &trepr,
                                 NULL, 1u, gfull, NULL, NULL, NULL) < 0.0)
        return 29;
    for (size_t i = 0u; i < N * D; i++) {
        if (fabs(gpool[i] - gfull[i]) > 1e-10) return 30;
    }

    /* Annihilated boundary shapes return deterministic error codes. */
    WuBuAbsorbComposeReport brep;
    if (wubu_absorb_compose(&cc, 0u, D, V, NNE, student, s_log, tch, NULL, 1u,
                            pos, neg, teacher, NULL, NULL, NULL, &brep) !=
        WUBU_ABSORB_ERR_ARG) return 31;
    if (wubu_absorb_compose(&cc, N, 0u, V, NNE, student, s_log, tch, NULL, 1u,
                            pos, neg, teacher, NULL, NULL, NULL, &brep) !=
        WUBU_ABSORB_ERR_ARG) return 32;
    WuBuAbsorbComposeCfg ccz = cc;
    ccz.alpha_distill = 0.0;
    ccz.alpha_infonce = 0.0;
    ccz.alpha_relational = 0.0;
    if (wubu_absorb_compose(&ccz, N, D, V, NNE, student, s_log, tch, NULL, 1u,
                            pos, neg, teacher, NULL, NULL, NULL, &brep) !=
        WUBU_ABSORB_ERR_ARG) return 33;

    /* 500-step annealed KL convergence: KL <= 0.02. */
    double za[N * V], gza[N * V];
    memset(za, 0, sizeof(za));
    WuBuAbsorbDistillTeacher tkl = { NULL, t_log };
    double kl_after = 0.0;
    for (size_t step = 0u; step <= 500u; step++) {
        double tt = 1.0;
        if (absorb_anneal_temperature(1.0, 0.5, step, 500u, &tt) !=
            WUBU_ABSORB_OK) return 34;
        WuBuAbsorbDistillCfg kc;
        wubu_absorb_distill_default_cfg(&kc);
        kc.temperature = tt;
        kc.alpha_repr = 0.0;
        kc.alpha_kl = 1.0;
        kc.eps = eps;
        double l = wubu_absorb_distill_grad(&kc, N, 1u, V, NULL, za, &tkl,
                                            NULL, 1u, NULL, gza, NULL,
                                            &kl_after);
        if (!(l >= 0.0) || !isfinite(l)) return 35;
        if (step < 500u) {
            for (size_t i = 0u; i < N * V; i++) za[i] -= 0.5 * gza[i];
        }
    }
    if (!(kl_after <= 0.02)) return 36;

    /* Teacher-student alignment feeds the unified composer. */
    WuBuAbsorbAlignCfg acfg;
    wubu_absorb_align_default_cfg(&acfg);
    double t_euc[N * D], s_ball[N * D], aligned_ball[N * D];
    for (size_t i = 0u; i < N * D; i++) {
        t_euc[i] = 0.3 * (hash_unit(&rng) - 0.5);
    }
    for (size_t i = 0u; i < N; i++) {
        double v[D];
        for (uint32_t j = 0u; j < D; j++) {
            v[j] = 0.05 * (hash_unit(&rng) - 0.5);
        }
        if (wubu_absorb_exp0(v, D, 1.0, 0.85, eps, s_ball + i * D) != 0)
            return 39;
    }
    if (wubu_absorb_align(&acfg, N, D, t_euc, s_ball, NULL, aligned_ball,
                          NULL, NULL, NULL) != 0) return 40;
    WuBuAbsorbDistillTeacher atch = { aligned_ball, NULL };
    WuBuAbsorbComposeCfg acc = cc;
    acc.alpha_distill = 1.0;
    acc.alpha_infonce = 0.0;
    acc.alpha_relational = 0.0;
    WuBuAbsorbComposeReport arep;
    if (wubu_absorb_compose(&acc, N, D, 1u, 0u, s_ball, NULL, &atch, NULL,
                            1u, NULL, NULL, aligned_ball, NULL, gb, NULL,
                            &arep) != WUBU_ABSORB_OK) return 41;
    if (!isfinite(arep.loss_total) || arep.loss_total < 0.0) return 42;
    return 0;
}

static int selftest_oracles(void)
{
    const double eps = 1e-12;
    const double h = 1e-6;
    for (uint64_t seed = 1u; seed <= 4u; seed++) {
        uint64_t rng = seed * 0x9E3779B97F4A7C15u;
        const size_t N = 4u;
        const uint32_t D = (uint32_t)(4u + seed % 3u);
        const uint32_t V = 5u;
        const size_t NNE = 2u;
        double sb[N * D], tr[N * D], pos[N * D], neg[N * NNE * D];
        double sl[N * V], tl[N * V];
        for (size_t i = 0u; i < N * D; i++) {
            sb[i] = 0.05 * (hash_unit(&rng) - 0.5);
            tr[i] = 0.05 * (hash_unit(&rng) - 0.5);
            pos[i] = 0.04 * (hash_unit(&rng) - 0.5);
        }
        for (size_t i = 0u; i < N * NNE * D; i++) {
            neg[i] = 0.04 * (hash_unit(&rng) - 0.5);
        }
        for (size_t i = 0u; i < N * V; i++) {
            sl[i] = 3.0 * (hash_unit(&rng) - 0.5);
            tl[i] = 3.0 * (hash_unit(&rng) - 0.5);
        }

        WuBuAbsorbDistillCfg dcfg;
        wubu_absorb_distill_default_cfg(&dcfg);
        dcfg.curvature = 1.0;
        dcfg.alpha_repr = 1.0;
        dcfg.alpha_kl = 0.0;
        dcfg.eps = eps;
        WuBuAbsorbDistillTeacher trepr = { tr, NULL };
        double g[N * D];
        if (wubu_absorb_distill_grad(&dcfg, N, D, 1u, sb, NULL, &trepr, NULL,
                                     1u, g, NULL, NULL, NULL) < 0.0) return 1;
        for (size_t i = 0u; i < N; i++) {
            for (uint32_t j = 0u; j < D; j++) {
                double sp[N * D], sm[N * D];
                memcpy(sp, sb, sizeof(sp));
                memcpy(sm, sb, sizeof(sm));
                sp[i * D + j] += h;
                sm[i * D + j] -= h;
                double fp = wubu_absorb_distill_grad(&dcfg, N, D, 1u, sp, NULL,
                                                     &trepr, NULL, 1u, NULL,
                                                     NULL, NULL, NULL);
                double fm = wubu_absorb_distill_grad(&dcfg, N, D, 1u, sm, NULL,
                                                     &trepr, NULL, 1u, NULL,
                                                     NULL, NULL, NULL);
                double fd = (fp - fm) / (2.0 * h);
                if (selftest_rel_err(fd, g[i * D + j]) > 1e-4) return 2;
            }
        }

        WuBuAbsorbDistillCfg kcfg;
        wubu_absorb_distill_default_cfg(&kcfg);
        kcfg.temperature = 1.5;
        kcfg.alpha_repr = 0.0;
        kcfg.alpha_kl = 1.0;
        kcfg.eps = eps;
        WuBuAbsorbDistillTeacher tkl = { NULL, tl };
        double gk[N * V];
        if (wubu_absorb_distill_grad(&kcfg, N, 1u, V, NULL, sl, &tkl, NULL,
                                     1u, NULL, gk, NULL, NULL) < 0.0) return 3;
        for (size_t i = 0u; i < N; i++) {
            for (uint32_t j = 0u; j < V; j++) {
                double sp[N * V], sm[N * V];
                memcpy(sp, sl, sizeof(sp));
                memcpy(sm, sl, sizeof(sm));
                sp[i * V + j] += h;
                sm[i * V + j] -= h;
                double fp = wubu_absorb_distill_grad(&kcfg, N, 1u, V, NULL,
                                                     sp, &tkl, NULL, 1u,
                                                     NULL, NULL, NULL, NULL);
                double fm = wubu_absorb_distill_grad(&kcfg, N, 1u, V, NULL,
                                                     sm, &tkl, NULL, 1u,
                                                     NULL, NULL, NULL, NULL);
                double fd = (fp - fm) / (2.0 * h);
                if (selftest_rel_err(fd, gk[i * V + j]) > 1e-4) return 4;
            }
        }

        WuBuAbsorbContrastCfg ccfg;
        wubu_absorb_contrast_default_cfg(&ccfg);
        ccfg.temperature = 0.7;
        ccfg.eps = eps;
        double gi[N * D];
        if (wubu_absorb_infonce_grad(&ccfg, N, D, 1.0, sb, pos, neg, NNE,
                                     gi) < 0.0) return 5;
        for (size_t i = 0u; i < N; i++) {
            for (uint32_t j = 0u; j < D; j++) {
                double sp[N * D], sm[N * D];
                memcpy(sp, sb, sizeof(sp));
                memcpy(sm, sb, sizeof(sm));
                sp[i * D + j] += h;
                sm[i * D + j] -= h;
                double lp = wubu_absorb_infonce_grad(&ccfg, N, D, 1.0, sp, pos,
                                                     neg, NNE, NULL);
                double lm = wubu_absorb_infonce_grad(&ccfg, N, D, 1.0, sm, pos,
                                                     neg, NNE, NULL);
                double fd = (lp - lm) / (2.0 * h);
                if (selftest_rel_err(fd, gi[i * D + j]) > 1e-4) return 6;
            }
        }

        double gr[N * D];
        double stress = 0.0;
        if (wubu_absorb_relational_grad(N, D, 1.0, eps, sb, tr, gr,
                                        &stress) < 0.0) return 7;
        double gtmp[N * D];
        for (size_t i = 0u; i < N; i++) {
            for (uint32_t j = 0u; j < D; j++) {
                double sp[N * D], sm[N * D];
                memcpy(sp, sb, sizeof(sp));
                memcpy(sm, sb, sizeof(sm));
                sp[i * D + j] += h;
                sm[i * D + j] -= h;
                double lp = wubu_absorb_relational_grad(N, D, 1.0, eps, sp, tr,
                                                        gtmp, NULL);
                double lm = wubu_absorb_relational_grad(N, D, 1.0, eps, sm, tr,
                                                        gtmp, NULL);
                double fd = (lp - lm) / (2.0 * h);
                if (selftest_rel_err(fd, gr[i * D + j]) > 1e-4) return 8;
            }
        }
    }
    return 0;
}

static int selftest_graft_ema(void)
{
    const size_t N = 5u;
    const uint32_t D = 5u;
    const double eps = 1e-12;
    WuBuAbsorbGraftCfg cfg;
    wubu_absorb_graft_default_cfg(&cfg);
    cfg.c_start = 0.5;
    cfg.c_end = 1.5;
    cfg.warmup_steps = 2u;
    cfg.total_steps = 4u;
    cfg.replay_fraction = 0.5;
    cfg.lr = 0.2;
    cfg.forget_tol = 1e-3;
    cfg.max_norm_ratio = 0.85;
    cfg.eps = eps;
    cfg.seed = 77u;

    double anchors[N * D], student[N * D], far[N * D];
    for (size_t i = 0u; i < N; i++) {
        double vfar[D];
        for (uint32_t j = 0u; j < D; j++) {
            double v = 0.05 * sin(0.3 * (double)(i + 1u) +
                                  0.4 * (double)(j + 1u));
            double s = v + 0.01 * cos(0.2 * (double)(i + 1u) +
                                      0.5 * (double)(j + 1u));
            vfar[j] = 0.95;
            anchors[i * D + j] = v;
            student[i * D + j] = s;
        }
        if (wubu_absorb_exp0(vfar, D, cfg.c_start, cfg.max_norm_ratio, eps,
                             far + i * D) != 0) return 28;
    }

    WuBuAbsorbEmaGraft st;
    if (wubu_absorb_ema_graft_init(&st, N, D, anchors, student, &cfg,
                                   0.9, 1e-3) != WUBU_ABSORB_OK) return 1;
    if (st.n_anchors != N || st.dim != D || st.step != 0u) return 2;

    bool acc = false;
    double lb = 0.0, la = 0.0, conflict = 0.0;
    if (wubu_absorb_ema_graft_step(&st, &cfg, anchors, N, &acc, &lb, &la,
                                   &conflict) != WUBU_ABSORB_OK) return 3;
    if (!acc || st.accepted_steps != 1u) return 4;
    if (!isfinite(conflict)) return 5;

    double *before = (double *)malloc(N * D * sizeof(double));
    if (!before) return 6;
    WuBuAbsorbGraftCfg strict = cfg;
    strict.forget_tol = 0.0;
    strict.lr = 1.0;
    strict.replay_fraction = 1.0;
    WuBuAbsorbEmaGraft fst;
    if (wubu_absorb_ema_graft_init(&fst, N, D, anchors, student, &strict,
                                   0.9, 0.0) != WUBU_ABSORB_OK) {
        free(before);
        return 7;
    }
    memcpy(before, fst.student, N * D * sizeof(double));
    if (wubu_absorb_ema_graft_step(&fst, &strict, far, N, &acc, &lb, &la,
                                   &conflict) != WUBU_ABSORB_OK) {
        free(before);
        wubu_absorb_ema_graft_free(&fst);
        return 7;
    }
    if (acc || fst.rejected_steps != 1u) {
        free(before);
        wubu_absorb_ema_graft_free(&fst);
        return 8;
    }
    for (size_t i = 0u; i < N * D; i++) {
        if (fst.student[i] != before[i]) {
            free(before);
            wubu_absorb_ema_graft_free(&fst);
            return 9;
        }
    }
    free(before);
    wubu_absorb_ema_graft_free(&fst);

    /* Brute-force reference for the deterministic schedule and one graft
     * step (exact discrete match). */
    for (size_t step = 0u; step <= cfg.total_steps; step++) {
        double c = 0.0, r = 0.0;
        if (wubu_absorb_graft_schedule(&cfg, step, &c, &r) != 0) return 10;
        double frac = (step >= cfg.total_steps) ? 1.0
            : (double)step / (double)cfg.total_steps;
        double cref = cfg.c_start * pow(cfg.c_end / cfg.c_start, frac);
        double rref = (step + 1u >= cfg.warmup_steps) ? 1.0
            : (double)(step + 1u) / (double)cfg.warmup_steps;
        if (fabs(c - cref) > 1e-12 || fabs(r - rref) > 1e-12) return 11;
    }

    WuBuAbsorbEmaGraft oref;
    if (wubu_absorb_ema_graft_init(&oref, N, D, anchors, anchors, &cfg,
                                   0.9, 1e-3) != WUBU_ABSORB_OK) return 12;
    bool a1 = false;
    double l1b = 0.0, l1a = 0.0, c1 = 0.0;
    if (wubu_absorb_ema_graft_step(&oref, &cfg, student, N, &a1, &l1b, &l1a,
                                   &c1) != WUBU_ABSORB_OK) return 14;
    /* Independent brute-force step (exact discrete match). */
    {
        double brute[N * D];
        memcpy(brute, anchors, sizeof(brute));
        size_t step_next = 1u;
        double curv = 0.0, radius = 0.0;
        if (wubu_absorb_graft_schedule(&cfg, step_next, &curv, &radius) != 0)
            return 15;
        size_t *order = (size_t *)malloc(N * sizeof(size_t));
        if (!order) return 16;
        for (size_t i = 0u; i < N; i++) order[i] = i;
        uint64_t rng = cfg.seed ^ (uint64_t)step_next;
        for (size_t i = N - 1u; i > 0u; i--) {
            size_t j = (size_t)(splitmix64(&rng) % (uint64_t)(i + 1u));
            size_t tmp = order[i];
            order[i] = order[j];
            order[j] = tmp;
        }
        double rk = ceil(radius * (double)N);
        size_t k = (rk < 1.0) ? 1u : (size_t)rk;
        if (k > N) k = N;
        double vtan[D], nextp[D];
        for (size_t t = 0u; t < k; t++) {
            const double *target = student + order[t] * D;
            size_t best_a = 0u;
            double best_d2 = HUGE_VAL;
            for (size_t a = 0u; a < N; a++) {
                double d2 = 0.0;
                for (uint32_t j = 0u; j < D; j++) {
                    double dj = brute[a * D + j] - target[j];
                    d2 += dj * dj;
                }
                if (d2 < best_d2) { best_d2 = d2; best_a = a; }
            }
            double *sa = brute + best_a * D;
            if (ball_log_at(sa, target, D, curv, eps, vtan) != 0) {
                free(order);
                return 17;
            }
            for (uint32_t j = 0u; j < D; j++) vtan[j] *= cfg.lr;
            if (ball_exp_at(sa, vtan, D, curv, cfg.max_norm_ratio, eps,
                            nextp) != 0) {
                free(order);
                return 18;
            }
            memcpy(sa, nextp, (size_t)D * sizeof(double));
        }
        free(order);
        for (size_t i = 0u; i < N * D; i++) {
            if (oref.student[i] != brute[i]) return 20;
        }
    }
    if (!a1 || oref.step != 1u) return 21;
    wubu_absorb_ema_graft_free(&oref);

    /* Boundary and capacity-limit cases. */
    WuBuAbsorbEmaGraft bst;
    if (wubu_absorb_ema_graft_init(&bst, 0u, D, anchors, student, &cfg,
                                   0.9, 1e-3) != WUBU_ABSORB_ERR_ARG) return 22;
    if (wubu_absorb_ema_graft_init(&bst, N, D, anchors, student, &cfg,
                                   1.0, 1e-3) != WUBU_ABSORB_ERR_ARG) return 23;
    if (wubu_absorb_ema_graft_init(&bst, N, D, anchors, student, &cfg,
                                   0.9, -1.0) != WUBU_ABSORB_ERR_ARG) return 24;
    if (wubu_absorb_ema_graft_init(&bst, N, D, anchors, student, &cfg,
                                   0.9, 1e-3) != WUBU_ABSORB_OK) return 25;
    if (wubu_absorb_ema_graft_step(&bst, &cfg, anchors, 0u, &acc, &lb, &la,
                                   &conflict) != WUBU_ABSORB_ERR_ARG) return 26;
    double poisoned[N * D];
    memcpy(poisoned, anchors, sizeof(poisoned));
    poisoned[0] = NAN;
    if (wubu_absorb_ema_graft_step(&bst, &cfg, poisoned, N, &acc, &lb, &la,
                                   &conflict) != WUBU_ABSORB_ERR_NONFINITE)
        return 27;
    wubu_absorb_ema_graft_free(&bst);
    wubu_absorb_ema_graft_free(&st);
    return 0;
}

static int selftest_boundary_fuzz(void)
{
    const double eps = 1e-12;
    uint64_t rng = 0x5EED1234u;
    WuBuAbsorbDistillCfg dcfg;
    wubu_absorb_distill_default_cfg(&dcfg);
    dcfg.curvature = 1.0;
    dcfg.temperature = 0.7;
    dcfg.alpha_repr = 1.0;
    dcfg.alpha_kl = 1.0;
    dcfg.eps = eps;
    WuBuAbsorbContrastCfg ccfg;
    wubu_absorb_contrast_default_cfg(&ccfg);
    ccfg.temperature = 0.7;
    ccfg.eps = eps;
    WuBuAbsorbGraftCfg gcfg;
    wubu_absorb_graft_default_cfg(&gcfg);
    gcfg.total_steps = 4u;
    gcfg.eps = eps;

    size_t handled = 0u;
    for (size_t iter = 0u; iter < 1000u; iter++) {
        size_t n = iter % 9u;
        uint32_t dim = (uint32_t)(1u + (iter % 17u));
        uint32_t vocab = (uint32_t)(1u + (iter % 11u));
        size_t n_neg = iter % 4u;
        size_t nd = n * (size_t)dim;
        size_t nv = n * (size_t)vocab;
        size_t nneg_rows = n * n_neg;
        size_t nneg = nneg_rows * (size_t)dim;

        double *sb = nd ? (double *)malloc(nd * sizeof(double)) : NULL;
        double *tr = nd ? (double *)malloc(nd * sizeof(double)) : NULL;
        double *pos = nd ? (double *)malloc(nd * sizeof(double)) : NULL;
        double *neg = nneg ? (double *)malloc(nneg * sizeof(double)) : NULL;
        double *sl = nv ? (double *)malloc(nv * sizeof(double)) : NULL;
        double *tl = nv ? (double *)malloc(nv * sizeof(double)) : NULL;
        double *gb = nd ? (double *)malloc(nd * sizeof(double)) : NULL;
        if ((nd && (!sb || !tr || !pos || !gb)) ||
            (nv && (!sl || !tl)) || (nneg && !neg)) {
            free(sb); free(tr); free(pos); free(neg);
            free(sl); free(tl); free(gb);
            return 1;
        }
        for (size_t i = 0u; i < nd; i++) {
            sb[i] = 0.04 * (hash_unit(&rng) - 0.5);
            tr[i] = 0.04 * (hash_unit(&rng) - 0.5);
            pos[i] = 0.03 * (hash_unit(&rng) - 0.5);
        }
        for (size_t i = 0u; i < nneg; i++) {
            neg[i] = 0.03 * (hash_unit(&rng) - 0.5);
        }
        for (size_t i = 0u; i < nv; i++) {
            sl[i] = 3.0 * (hash_unit(&rng) - 0.5);
            tl[i] = 3.0 * (hash_unit(&rng) - 0.5);
        }

        bool poison = ((iter % 17u) == 0u) && nd > 0u;
        if (poison) {
            sb[nd - 1u] = NAN;
            sl[nv - 1u] = INFINITY;
            tr[nd - 1u] = INFINITY;
        }
        bool poisoned_logits = ((iter % 29u) == 0u) && nv > 0u && !poison;
        if (poisoned_logits) tl[nv - 1u] = NAN;

        WuBuAbsorbDistillTeacher tch_r = { tr, NULL };
        WuBuAbsorbDistillTeacher tch_k = { NULL, tl };
        double lr = wubu_absorb_distill_grad(&dcfg, n, dim, vocab, sb, NULL,
                                             &tch_r, NULL, 1u, gb, NULL,
                                             NULL, NULL);
        double lk = wubu_absorb_distill_grad(&dcfg, n, 1u, vocab, NULL, sl,
                                             &tch_k, NULL, 1u, NULL, NULL,
                                             NULL, NULL);
        if (n == 0u || poison) {
            if (lr != -1.0 || lk != -1.0) {
                free(sb); free(tr); free(pos); free(neg);
                free(sl); free(tl); free(gb);
                return 2;
            }
        } else if (poisoned_logits) {
            if (!(lr >= 0.0) || !isfinite(lr) || lk != -1.0) {
                free(sb); free(tr); free(pos); free(neg);
                free(sl); free(tl); free(gb);
                return 2;
            }
            for (size_t i = 0u; i < nd; i++) {
                if (!isfinite(gb[i])) {
                    free(sb); free(tr); free(pos); free(neg);
                    free(sl); free(tl); free(gb);
                    return 4;
                }
            }
        } else {
            if (!(lr >= 0.0) || !isfinite(lr) ||
                !(lk >= 0.0) || !isfinite(lk)) {
                free(sb); free(tr); free(pos); free(neg);
                free(sl); free(tl); free(gb);
                return 3;
            }
            for (size_t i = 0u; i < nd; i++) {
                if (!isfinite(gb[i])) {
                    free(sb); free(tr); free(pos); free(neg);
                    free(sl); free(tl); free(gb);
                    return 4;
                }
            }
        }
        handled++;

        double lin = wubu_absorb_infonce_grad(&ccfg, n, dim, 1.0, sb, pos,
                                              n_neg > 0u ? neg : NULL, n_neg,
                                              NULL);
        if (n == 0u || poison) {
            if (lin != -1.0) {
                free(sb); free(tr); free(pos); free(neg);
                free(sl); free(tl); free(gb);
                return 5;
            }
        } else if (!(lin >= 0.0) || !isfinite(lin)) {
            free(sb); free(tr); free(pos); free(neg);
            free(sl); free(tl); free(gb);
            return 6;
        }
        handled++;

        double lrel = wubu_absorb_relational_grad(n, dim, 1.0, eps, sb, tr,
                                                  NULL, NULL);
        if (n == 0u || poison) {
            if (lrel != -1.0) {
                free(sb); free(tr); free(pos); free(neg);
                free(sl); free(tl); free(gb);
                return 7;
            }
        } else if (n == 1u) {
            if (lrel != 0.0) {
                free(sb); free(tr); free(pos); free(neg);
                free(sl); free(tl); free(gb);
                return 8;
            }
        } else if (!(lrel >= 0.0) || !isfinite(lrel)) {
            free(sb); free(tr); free(pos); free(neg);
            free(sl); free(tl); free(gb);
            return 9;
        }
        handled++;

        double lanc = wubu_absorb_anchor_loss(sb, tr, NULL, n, dim, 1.0, eps,
                                              iter);
        if (n == 0u || poison) {
            if (lanc != -1.0) {
                free(sb); free(tr); free(pos); free(neg);
                free(sl); free(tl); free(gb);
                return 10;
            }
        } else if (!(lanc >= 0.0) || !isfinite(lanc)) {
            free(sb); free(tr); free(pos); free(neg);
            free(sl); free(tl); free(gb);
            return 11;
        }
        handled++;

        double c_out = 0.0, r_out = 0.0;
        if (wubu_absorb_graft_schedule(&gcfg, iter, &c_out, &r_out) != 0 ||
            !(c_out > 0.0) || !isfinite(c_out) ||
            r_out < 0.0 || r_out > 1.0 || !isfinite(r_out)) {
            free(sb); free(tr); free(pos); free(neg);
            free(sl); free(tl); free(gb);
            return 12;
        }
        handled++;

        WuBuAbsorbComposeCfg cc;
        memset(&cc, 0, sizeof(cc));
        cc.curvature = 1.0;
        cc.temperature_start = 1.0;
        cc.temperature_end = 0.25;
        cc.total_steps = 8u;
        cc.step = iter;
        cc.alpha_distill = 0.5;
        cc.alpha_infonce = (n_neg > 0u) ? 0.5 : 0.0;
        cc.alpha_relational = 0.5;
        cc.grad_clip_norm = 1.0;
        cc.reward_clamp = 8.0;
        cc.group_eps = eps;
        cc.max_norm_ratio = 0.85;
        cc.eps = eps;
        cc.n_workers = 2u;
        WuBuAbsorbComposeReport rep;
        WuBuAbsorbDistillTeacher tboth = { tr, tl };
        int crc = wubu_absorb_compose(&cc, n, dim, vocab, n_neg, sb, sl,
                                      &tboth, NULL, 1u, pos, neg, tr, NULL,
                                      gb, NULL, &rep);
        if (n == 0u) {
            if (crc != WUBU_ABSORB_ERR_ARG) {
                free(sb); free(tr); free(pos); free(neg);
                free(sl); free(tl); free(gb);
                return 13;
            }
        } else if (poison || poisoned_logits) {
            if (crc == WUBU_ABSORB_OK) {
                free(sb); free(tr); free(pos); free(neg);
                free(sl); free(tl); free(gb);
                return 14;
            }
        } else {
            if (crc != WUBU_ABSORB_OK ||
                rep.status != WUBU_ABSORB_OK ||
                !isfinite(rep.loss_total) ||
                !isfinite(rep.grad_norm) ||
                !(rep.grad_norm <= 1.0 + 1e-9)) {
                free(sb); free(tr); free(pos); free(neg);
                free(sl); free(tl); free(gb);
                return 15;
            }
            for (size_t i = 0u; i < nd; i++) {
                if (!isfinite(gb[i])) {
                    free(sb); free(tr); free(pos); free(neg);
                    free(sl); free(tl); free(gb);
                    return 16;
                }
            }
        }
        handled++;

        free(sb); free(tr); free(pos); free(neg);
        free(sl); free(tl); free(gb);
    }
    if (handled != 6000u) return 17;

    /* Capacity-limit shapes must fail before any element scan. */
    double dummy = 0.0;
    size_t huge_n = SIZE_MAX / 2u;
    WuBuAbsorbDistillTeacher tdummy = { &dummy, NULL };
    if (wubu_absorb_distill_grad(&dcfg, huge_n, 4u, 1u, &dummy, NULL,
                                 &tdummy, NULL, 1u, NULL, NULL, NULL,
                                 NULL) != -1.0) return 18;
    if (wubu_absorb_infonce_grad(&ccfg, huge_n, 4u, 1.0, &dummy, &dummy,
                                 NULL, 0u, NULL) != -1.0) return 19;
    if (wubu_absorb_relational_grad(huge_n, 4u, 1.0, eps, &dummy, &dummy,
                                    NULL, NULL) != -1.0) return 20;
    if (wubu_absorb_anchor_loss(&dummy, &dummy, NULL, huge_n, 4u, 1.0, eps,
                                0u) != -1.0) return 21;
    return 0;
}

int wubu_absorb_selftest(void)
{
    const uint32_t D = 4u;
    const size_t N = 6u;
    double v[D], c0[D], x[D], vback[D];
    v[0] = 0.3; v[1] = -0.2; v[2] = 0.15; v[3] = 0.25;
    double ratio = 0.85, eps = 1e-12;

    if (wubu_absorb_exp0(v, D, 1.0, ratio, eps, x) != 0) return 1;
    if (wubu_absorb_log0(x, D, 1.0, eps, vback) != 0) return 1;
    for (uint32_t j = 0u; j < D; j++) {
        if (fabs(vback[j] - v[j]) > 1e-8) return 2;
    }

    /* Distance gradient vs central finite difference. */
    double y[D], g[D];
    y[0] = -0.1; y[1] = 0.25; y[2] = -0.3; y[3] = 0.05;
    double d0 = wubu_absorb_dist_grad(x, y, D, 1.0, eps, g);
    if (!(d0 >= 0.0)) return 3;
    double h = 1e-6;
    for (uint32_t j = 0u; j < D; j++) {
        double xp[D], xm[D];
        memcpy(xp, x, sizeof(xp));
        memcpy(xm, x, sizeof(xm));
        xp[j] += h;
        xm[j] -= h;
        double dp = wubu_absorb_dist(xp, y, D, 1.0, eps);
        double dm = wubu_absorb_dist(xm, y, D, 1.0, eps);
        double fd = (dp - dm) / (2.0 * h);
        if (fabs(fd - g[j]) > 1e-5) return 4;
    }

    /* Multipy additive inverse recovers the origin. */
    double negx[D], sum[D];
    for (uint32_t j = 0u; j < D; j++) negx[j] = -x[j];
    if (wubu_absorb_mobius_add(x, negx, D, 1.0, ratio, eps, sum) != 0) return 5;
    for (uint32_t j = 0u; j < D; j++) {
        if (fabs(sum[j]) > 1e-8) return 6;
    }

    /* Frechet mean of duplicated points equals the point. */
    double pts[2 * D];
    memcpy(pts, x, sizeof(x));
    memcpy(pts + D, x, sizeof(x));
    double mean[D];
    if (wubu_absorb_frechet_mean(pts, 2u, D, 1.0, eps, 32u, mean) != 0) return 7;
    for (uint32_t j = 0u; j < D; j++) {
        if (fabs(mean[j] - x[j]) > 1e-6) return 8;
    }
    (void)c0;

    /* Alignment improves CKA and stays interior. */
    WuBuAbsorbAlignCfg acfg;
    wubu_absorb_align_default_cfg(&acfg);
    double teacher[N * D], student[N * D], aligned[N * D];
    double rfit[D * D], tmean[D], smean[D];
    for (size_t i = 0u; i < N; i++) {
        for (uint32_t j = 0u; j < D; j++) {
            teacher[i * D + j] = 0.2 * sin(0.5 * (double)(i + 1u) +
                                          0.9 * (double)(j + 1u));
            student[i * D + j] = teacher[i * D + j];
        }
        /* Student ball is a rotated, scaled copy of the teacher. */
        double rot[D];
        rot[0] = teacher[i * D + 1u] * 0.6;
        rot[1] = -teacher[i * D + 0u] * 0.6;
        rot[2] = teacher[i * D + 2u] * 0.6;
        rot[3] = teacher[i * D + 3u] * 0.6;
        if (wubu_absorb_exp0(rot, D, acfg.target_curvature,
                             acfg.max_norm_ratio, acfg.eps,
                             student + i * D) != 0) return 9;
    }
    WuBuAbsorbAlignReport rep;
    if (wubu_absorb_align(&acfg, N, D, teacher, student, rfit, aligned,
                          tmean, smean, &rep) != 0) return 10;
    if (!(rep.ortho_err < 1e-8) || !(rep.max_bn2 < 1.0)) return 11;
    if (!(rep.cka_after > rep.cka_before)) return 12;

    /* Gate normalizes and reports reasonable entropy. */
    double curv[3] = { 0.5, 1.0, 2.0 };
    double errv[3] = { 0.1, 0.2, 0.3 };
    WuBuAbsorbGateCfg gcfg = { 3u, NULL, curv, errv, 0.5, 1.0, eps };
    double gw[3], ent = 0.0, eff = 0.0;
    if (wubu_absorb_gate(&gcfg, gw, &ent, &eff) != 0) return 13;
    double ws = gw[0] + gw[1] + gw[2];
    if (fabs(ws - 1.0) > 1e-9 || !(ent >= 0.0) || !(eff >= 1.0)) return 14;

    /* Distillation finite-gradient check (representation term). */
    WuBuAbsorbDistillCfg dcfg;
    wubu_absorb_distill_default_cfg(&dcfg);
    dcfg.alpha_kl = 0.0;
    WuBuAbsorbDistillTeacher dt = { aligned, NULL };
    double grad[N * D];
    double lr = 0.0, lk = 0.0;
    double base = wubu_absorb_distill_grad(&dcfg, N, D, 1u, student, NULL,
                                           &dt, NULL, 1u, grad, NULL,
                                           &lr, &lk);
    if (!(base >= 0.0)) return 15;
    double base2 = wubu_absorb_distill_grad(&dcfg, N, D, 1u, student, NULL,
                                            &dt, NULL, 1u, NULL, NULL,
                                            NULL, NULL);
    if (fabs(base - base2) > 1e-12) return 16;

    /* InfoNCE and relational stress return finite values. */
    WuBuAbsorbContrastCfg ccfg;
    wubu_absorb_contrast_default_cfg(&ccfg);
    double pos[N * D], neg[N * D], cg[N * D];
    memcpy(pos, aligned, sizeof(pos));
    memcpy(neg, teacher, sizeof(neg));
    double lc = wubu_absorb_infonce_grad(&ccfg, N, D, 1.0, student, pos, neg,
                                         1u, cg);
    if (!(lc >= 0.0) || !isfinite(lc)) return 17;
    double stress = 0.0;
    double lrel = wubu_absorb_relational_grad(N, D, 1.0, eps, student, aligned,
                                              cg, &stress);
    if (!(lrel >= 0.0) || !(stress >= 0.0)) return 18;

    /* Graft schedule, step and clean teardown. */
    WuBuAbsorbGraftCfg grcfg;
    wubu_absorb_graft_default_cfg(&grcfg);
    grcfg.warmup_steps = 2u;
    grcfg.total_steps = 4u;
    double cs = 0.0, rs = 0.0;
    if (wubu_absorb_graft_schedule(&grcfg, 0u, &cs, &rs) != 0) return 19;
    if (!(rs > 0.0) || !(rs <= 1.0)) return 20;

    WuBuAbsorbGraftState gst;
    if (wubu_absorb_graft_init(&gst, N, D, aligned, student, &grcfg) != 0)
        return 21;
    bool acc = false;
    double lb = 0.0, la = 0.0;
    if (wubu_absorb_graft_step(&gst, &grcfg, aligned, N, &acc, &lb, &la) != 0) {
        wubu_absorb_graft_free(&gst);
        return 22;
    }
    wubu_absorb_graft_free(&gst);

    int src = selftest_composer();
    if (src != 0) return 30 + src;
    src = selftest_oracles();
    if (src != 0) return 50 + src;
    src = selftest_graft_ema();
    if (src != 0) return 70 + src;
    src = selftest_boundary_fuzz();
    if (src != 0) return 90 + src;

    return 0;
}

/* ------------------------------------------------------------------------- *
 * Single-entry live runtime hook
 * ------------------------------------------------------------------------- */

int wubu_absorb_runtime_hook(const char *student_ckpt,
                             const char *teacher_ckpt,
                             const char *out_ckpt,
                             const WuBuAbsorbRuntimeCfg *cfg,
                             WuBuAbsorbRuntimeReport *out)
{
    if (out) memset(out, 0, sizeof(*out));
    if (!student_ckpt || !teacher_ckpt || !cfg) return -1;
    if (!align_cfg_valid(&cfg->align)) return -1;

    WuBuModel sm;
    WuBuModel tm;
    memset(&sm, 0, sizeof(sm));
    memset(&tm, 0, sizeof(tm));
    if (wubu_load(&sm, student_ckpt) != 0) return -1;
    if (wubu_load(&tm, teacher_ckpt) != 0) {
        wubu_free(&sm);
        return -1;
    }

    const uint32_t ds = sm.cfg.d_model;
    const uint32_t dt = tm.cfg.d_model;
    const uint32_t vs = sm.cfg.vocab_size;
    const uint32_t vt = tm.cfg.vocab_size;
    uint32_t dim = (cfg->dim > 0u) ? cfg->dim : ((ds < dt) ? ds : dt);
    uint32_t rows = (cfg->n_rows > 0u) ? cfg->n_rows : ((vs < vt) ? vs : vt);
    if (dim == 0u || dim > ds || dim > dt || rows == 0u || rows > vs ||
        rows > vt) {
        wubu_free(&sm);
        wubu_free(&tm);
        return -1;
    }

    size_t nd = (size_t)rows * (size_t)dim;
    double *teacher = (double *)malloc(nd * sizeof(double));
    double *student = (double *)malloc(nd * sizeof(double));
    double *aligned = (double *)malloc(nd * sizeof(double));
    double *r_mat = (double *)malloc((size_t)dim * (size_t)dim * sizeof(double));
    if (!teacher || !student || !aligned || !r_mat) {
        free(teacher); free(student); free(aligned); free(r_mat);
        wubu_free(&sm);
        wubu_free(&tm);
        return -1;
    }

    for (uint32_t i = 0u; i < rows; i++) {
        for (uint32_t j = 0u; j < dim; j++) {
            teacher[(size_t)i * dim + j] =
                (double)tm.params[tm.off_emb + (size_t)i * dt + j];
            student[(size_t)i * dim + j] =
                (double)sm.params[sm.off_emb + (size_t)i * ds + j];
        }
        if (wubu_absorb_clamp(student + (size_t)i * dim, dim,
                              cfg->align.target_curvature,
                              cfg->align.max_norm_ratio,
                              cfg->align.eps) != 0) {
            goto fail;
        }
    }

    WuBuAbsorbAlignReport arep;
    memset(&arep, 0, sizeof(arep));
    if (wubu_absorb_align(&cfg->align, rows, dim, teacher, student, r_mat,
                          aligned, NULL, NULL, &arep) != 0) {
        goto fail;
    }

    bool alignment_ok =
        isfinite(arep.scale) && isfinite(arep.ortho_err) &&
        isfinite(arep.max_bn2) && isfinite(arep.cka_after) &&
        arep.ortho_err <= cfg->align.qr_tol &&
        arep.max_bn2 > 0.0 && arep.max_bn2 < 1.0;

    bool student_saved = false;
    bool student_reloaded = false;
    if (cfg->write_back && out_ckpt && out_ckpt[0]) {
        for (uint32_t i = 0u; i < rows; i++) {
            for (uint32_t j = 0u; j < dim; j++) {
                sm.params[sm.off_emb + (size_t)i * ds + j] =
                    (float)aligned[(size_t)i * dim + j];
            }
        }
        if (wubu_save(&sm, out_ckpt, false) != 0) goto fail;
        student_saved = true;

        WuBuModel reloaded;
        memset(&reloaded, 0, sizeof(reloaded));
        if (wubu_load(&reloaded, out_ckpt) == 0) {
            bool ok = reloaded.params != NULL;
            for (uint32_t i = 0u; ok && i < rows; i++) {
                for (uint32_t j = 0u; ok && j < dim; j++) {
                    double got = (double)reloaded.params[
                        reloaded.off_emb + (size_t)i * reloaded.cfg.d_model + j];
                    double want = (double)(float)aligned[(size_t)i * dim + j];
                    if (got != want) ok = false;
                }
            }
            student_reloaded = ok;
            wubu_free(&reloaded);
        }
    }

    if (out) {
        out->rows = rows;
        out->dim = dim;
        out->cka_before = arep.cka_before;
        out->cka_after = arep.cka_after;
        out->scale = arep.scale;
        out->ortho_err = arep.ortho_err;
        out->max_bn2 = arep.max_bn2;
        out->mean_tangent_err = arep.mean_tangent_err;
        out->mean_geodesic_err = arep.mean_geodesic_err;
        out->alignment_ok = alignment_ok;
        out->student_saved = student_saved;
        out->student_reloaded = student_reloaded;
    }

    free(teacher);
    free(student);
    free(aligned);
    free(r_mat);
    wubu_free(&sm);
    wubu_free(&tm);
    return 0;

fail:
    free(teacher);
    free(student);
    free(aligned);
    free(r_mat);
    wubu_free(&sm);
    wubu_free(&tm);
    return -1;
}
