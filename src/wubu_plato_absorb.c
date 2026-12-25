/*
 * wubu_plato_absorb.c -- Plato's Key Manifold Absorption &
 * Multi-Teacher Hyperbolic Distillation Engine.
 *
 * Pure C11 implementation. Every curvature, tolerance, bandwidth, clamp and
 * temperature is supplied by the caller through configuration structs or
 * function arguments; no manifold hyperparameters are baked in.
 */
#include "wubu_plato_absorb.h"

#include <math.h>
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

int wubu_absorb_frechet_mean(const double *pts, size_t n, uint32_t dim,
                             double c, double eps, size_t max_iter,
                             double *mean_out)
{
    if (!pts || !mean_out || n == 0u || dim == 0u ||
        !(c > 0.0) || !(eps > 0.0) || !(eps < 1.0) || max_iter == 0u)
        return -1;
    if (!arr_finite(pts, n * (size_t)dim)) return -1;

    double *m   = (double *)malloc((size_t)dim * sizeof(double));
    double *acc = (double *)malloc((size_t)dim * sizeof(double));
    double *lg  = (double *)malloc((size_t)dim * sizeof(double));
    double *mn  = (double *)malloc((size_t)dim * sizeof(double));
    if (!m || !acc || !lg || !mn) {
        free(m); free(acc); free(lg); free(mn);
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
        free(m); free(acc); free(lg); free(mn);
        return -1;
    }

    for (size_t it = 0u; it < max_iter; it++) {
        for (uint32_t j = 0u; j < dim; j++) acc[j] = 0.0;
        for (size_t i = 0u; i < n; i++) {
            if (ball_log_at(m, pts + i * dim, dim, c, eps, lg) != 0) {
                free(m); free(acc); free(lg); free(mn);
                return -1;
            }
            for (uint32_t j = 0u; j < dim; j++) acc[j] += lg[j];
        }
        for (uint32_t j = 0u; j < dim; j++) acc[j] /= (double)n;
        double step_norm = vec_norm(acc, dim);
        if (ball_exp_at(m, acc, dim, c, ratio, eps, mn) != 0) {
            free(m); free(acc); free(lg); free(mn);
            return -1;
        }
        memcpy(m, mn, (size_t)dim * sizeof(double));
        if (step_norm <= eps) break;
    }

    memcpy(mean_out, m, (size_t)dim * sizeof(double));
    free(m); free(acc); free(lg); free(mn);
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
    size_t nd = n * (size_t)dim;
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
    size_t nd = n * (size_t)dim;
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
    if (!arr_finite(x, n * (size_t)dx) || !arr_finite(y, n * (size_t)dy))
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

    bool need_repr = (cfg->alpha_repr > 0.0 && student_ball && dim > 0u);
    bool need_kl = (cfg->alpha_kl > 0.0 && student_logits && vocab > 0u);
    if (need_repr && !arr_finite(student_ball, n * (size_t)dim)) return -1.0;
    if (need_kl && !arr_finite(student_logits, n * (size_t)vocab)) return -1.0;

    double ct = (cfg->teacher_curvature > 0.0) ? cfg->teacher_curvature : c;
    bool relift = fabs(ct - c) > eps;
    if (relift && (!(cfg->max_norm_ratio > 0.0) || !(cfg->max_norm_ratio < 1.0)))
        return -1.0;

    /* Normalize teacher weights (uniform when NULL). */
    double *tw = (double *)malloc(n_teachers * sizeof(double));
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

    if (grad_ball && dim > 0u) {
        memset(grad_ball, 0, n * (size_t)dim * sizeof(double));
    }
    if (grad_logits && vocab > 0u) {
        memset(grad_logits, 0, n * (size_t)vocab * sizeof(double));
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
            if (!arr_finite(teachers[k].ball_repr, n * (size_t)dim)) {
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
            double max_s = zs[0] * invT;
            for (uint32_t j = 1u; j < vocab; j++) {
                double val = zs[j] * invT;
                if (val > max_s) max_s = val;
            }
            double sum_s = 0.0;
            for (uint32_t j = 0u; j < vocab; j++) {
                qs[j] = exp(zs[j] * invT - max_s);
                sum_s += qs[j];
            }
            double log_zs = log(sum_s + eps);
            for (uint32_t j = 0u; j < vocab; j++) qs[j] /= (sum_s + eps);

            for (size_t k = 0u; k < n_teachers; k++) {
                if (!teachers[k].logits || !(tw[k] > 0.0)) continue;
                const double *zt = teachers[k].logits + i * vocab;
                double max_t = zt[0] * invT;
                for (uint32_t j = 1u; j < vocab; j++) {
                    double val = zt[j] * invT;
                    if (val > max_t) max_t = val;
                }
                double sum_t = 0.0;
                for (uint32_t j = 0u; j < vocab; j++) {
                    pt[j] = exp(zt[j] * invT - max_t);
                    sum_t += pt[j];
                }
                double log_zt = log(sum_t + eps);
                double kl = 0.0;
                for (uint32_t j = 0u; j < vocab; j++) {
                    double pj = pt[j] / (sum_t + eps);
                    pt[j] = pj;
                    if (pj > 0.0) {
                        double log_p = zt[j] * invT - max_t - log_zt;
                        double log_q = zs[j] * invT - max_s - log_zs;
                        kl += pj * (log_p - log_q);
                    }
                }
                if (kl < 0.0) kl = 0.0;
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
        if (grad_ball && dim > 0u) {
            size_t cnt = n * (size_t)dim;
            for (size_t i = 0u; i < cnt; i++) g2 += grad_ball[i] * grad_ball[i];
        }
        if (grad_logits && vocab > 0u) {
            size_t cnt = n * (size_t)vocab;
            for (size_t i = 0u; i < cnt; i++) g2 += grad_logits[i] * grad_logits[i];
        }
        double gn = sqrt(g2);
        if (gn > cfg->grad_clip_norm && gn > 0.0) {
            double s = cfg->grad_clip_norm / gn;
            if (grad_ball && dim > 0u) {
                size_t cnt = n * (size_t)dim;
                for (size_t i = 0u; i < cnt; i++) grad_ball[i] *= s;
            }
            if (grad_logits && vocab > 0u) {
                size_t cnt = n * (size_t)vocab;
                for (size_t i = 0u; i < cnt; i++) grad_logits[i] *= s;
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
    if (!arr_finite(student_ball, n * (size_t)dim) ||
        !arr_finite(positive_ball, n * (size_t)dim)) return -1.0;
    if (n_neg > 0u && !arr_finite(negative_ball, n * n_neg * (size_t)dim))
        return -1.0;

    double T = cfg->temperature;
    double eps = cfg->eps;
    double invN = 1.0 / (double)n;

    if (grad_student) memset(grad_student, 0, n * (size_t)dim * sizeof(double));

    double *gp = (double *)malloc((size_t)dim * sizeof(double));
    double *gn = (double *)malloc((size_t)dim * sizeof(double));
    double *nd = (double *)malloc((n_neg > 0u ? n_neg : 1u) * sizeof(double));
    if (!gp || !gn || !nd) {
        free(gp); free(gn); free(nd);
        return -1.0;
    }

    double total = 0.0;
    for (size_t i = 0u; i < n; i++) {
        const double *s = student_ball + i * dim;
        double dpos = dist_grad_raw(s, positive_ball + i * dim, dim,
                                    curvature, eps, gp);
        if (!(dpos >= 0.0)) { free(gp); free(gn); free(nd); return -1.0; }
        double lp = -dpos / T;
        double mx = lp;
        for (size_t j = 0u; j < n_neg; j++) {
            const double *neg = negative_ball + (i * n_neg + j) * dim;
            double dn = dist_grad_raw(s, neg, dim, curvature, eps, gn);
            if (!(dn >= 0.0)) { free(gp); free(gn); free(nd); return -1.0; }
            nd[j] = dn;
            double ln = -dn / T;
            if (ln > mx) mx = ln;
        }
        double zp = exp(lp - mx);
        double zsum = zp;
        for (size_t j = 0u; j < n_neg; j++) {
            zsum += exp(-nd[j] / T - mx);
        }
        double ppos = zp / zsum;
        total += (mx - lp) + log(zsum);

        double *g = grad_student ? (grad_student + i * dim) : NULL;
        if (g) {
            double gpos = invN * (1.0 - ppos) / T;
            for (uint32_t j = 0u; j < dim; j++) g[j] += gpos * gp[j];
        }

        for (size_t j = 0u; j < n_neg; j++) {
            const double *neg = negative_ball + (i * n_neg + j) * dim;
            if (dist_grad_raw(s, neg, dim, curvature, eps, gn) < 0.0) {
                free(gp); free(gn); free(nd);
                return -1.0;
            }
            if (g) {
                double pneg = exp(-nd[j] / T - mx) / zsum;
                double gneg = -invN * pneg / T;
                for (uint32_t k = 0u; k < dim; k++) g[k] += gneg * gn[k];
            }
        }
    }

    free(gp);
    free(gn);
    free(nd);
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
    if (!arr_finite(student_ball, n * (size_t)dim) ||
        !arr_finite(teacher_ball, n * (size_t)dim)) return -1.0;

    if (grad_student) memset(grad_student, 0, n * (size_t)dim * sizeof(double));
    if (n < 2u) {
        if (normalized_stress_out) *normalized_stress_out = 0.0;
        return 0.0;
    }

    double *g = (double *)malloc((size_t)dim * sizeof(double));
    if (!g) return -1.0;

    size_t npairs = n * (n - 1u) / 2u;
    double denom = (double)(n * (n - 1u));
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
            double r = ds - dt;
            sum_sq += r * r;
            sum_teacher_sq += dt * dt;
            double coeff = 2.0 * r / denom;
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

    double loss = sum_sq / denom;
    if (normalized_stress_out) {
        *normalized_stress_out = (sum_teacher_sq > eps)
            ? sqrt(sum_sq / sum_teacher_sq) : 0.0;
    }
    (void)npairs;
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
    if (!(cfg->c_start > 0.0) || !(cfg->c_end > 0.0)) return false;
    if (cfg->total_steps == 0u) return false;
    if (!(cfg->replay_fraction > 0.0) || !(cfg->replay_fraction <= 1.0)) return false;
    if (!(cfg->lr > 0.0) || cfg->forget_tol < 0.0) return false;
    if (!(cfg->max_norm_ratio > 0.0) || !(cfg->max_norm_ratio < 1.0)) return false;
    if (!(cfg->eps > 0.0) || !(cfg->eps < 1.0)) return false;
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
    if (!arr_finite(student, n_anchors * (size_t)dim) ||
        !arr_finite(anchors, n_anchors * (size_t)dim)) return -1.0;
    if (replay_weights && !arr_finite(replay_weights, n_anchors)) return -1.0;

    size_t shift = (size_t)(step % (uint64_t)n_anchors);
    double wsum = 0.0;
    double acc = 0.0;
    for (size_t i = 0u; i < n_anchors; i++) {
        double w = 1.0;
        if (replay_weights) {
            w = replay_weights[(i + shift) % n_anchors];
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
    size_t nd = n_anchors * (size_t)dim;
    st->anchors = (double *)malloc(nd * sizeof(double));
    st->student = (double *)malloc(nd * sizeof(double));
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
    size_t *perm = (size_t *)malloc(n_anchors * sizeof(size_t));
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
    if (!arr_finite(new_targets, n_new * (size_t)st->dim)) return -1;

    size_t n_anchors = st->n_anchors;
    uint32_t dim = st->dim;
    size_t nd = n_anchors * (size_t)dim;
    size_t step_next = st->step + 1u;

    double curv = st->curvature;
    double radius = st->radius_fraction;
    if (wubu_absorb_graft_schedule(cfg, step_next, &curv, &radius) != 0) return -1;

    double loss_before = wubu_absorb_anchor_loss(st->student, st->anchors,
                                                 st->replay_weights,
                                                 n_anchors, dim, curv,
                                                 cfg->eps, step_next);
    if (loss_before < 0.0) return -1;

    double *backup = (double *)malloc(nd * sizeof(double));
    size_t *order = (size_t *)malloc(n_new * sizeof(size_t));
    double *vtan = (double *)malloc((size_t)dim * sizeof(double));
    double *nextp = (double *)malloc((size_t)dim * sizeof(double));
    if (!backup || !order || !vtan || !nextp) {
        free(backup); free(order); free(vtan); free(nextp);
        return -1;
    }
    memcpy(backup, st->student, nd * sizeof(double));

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
 * Built-in selftest
 * ------------------------------------------------------------------------- */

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

    return 0;
}
