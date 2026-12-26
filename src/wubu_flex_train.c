/*
 * wubu_flex_train.c -- Self-contained flexible training primitives on nested
 * Poincare balls. Pure C11 (libc + libm only).
 */
#include "wubu_flex_train.h"

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* ==========================================================================
 * Small internal helpers
 * ========================================================================== */

static const double kFlexPi = 3.14159265358979323846;

/* Deterministic status codes shared by the flexible-training primitives. */
enum {
    kFlexOk = 0,
    kFlexErrArgs = -1,
    kFlexErrNonFinite = -2,
    kFlexErrAlloc = -3,
    kFlexErrNumeric = -4
};

static double flex_clamp(double v, double lo, double hi) {
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

/* Largest component magnitude, used to evaluate norms without overflow. */
static double flex_absmax(const double *x, size_t n) {
    double m = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double a = fabs(x[i]);
        if (a > m) m = a;
    }
    return m;
}

/* Squared norm of the unit-scaled vector; *out_scale receives the factor that
 * was divided out so callers can project or rescale without intermediate
 * overflow at extreme scales. Non-finite components yield a zero sum. */
static double flex_scaled_sq_sum(const double *x, size_t n, double *out_scale) {
    double m = flex_absmax(x, n);
    if (out_scale) *out_scale = m;
    if (!(m > 0.0) || !isfinite(m)) return 0.0;
    double sum = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double t = x[i] / m;
        sum += t * t;
    }
    return isfinite(sum) ? sum : 0.0;
}

/* Overflow-safe squared norm; saturates at DBL_MAX instead of Inf. */
static double flex_safe_norm_sq(const double *x, size_t n) {
    double m = 0.0;
    double sum = flex_scaled_sq_sum(x, n, &m);
    if (!(m > 0.0) || !(sum > 0.0)) return 0.0;
    double limit = sqrt(DBL_MAX / sum);
    if (m > limit) return DBL_MAX;
    return sum * m * m;
}

/* Conformal factor (1 - c ||x||^2) clamped to an epsilon floor. This is the
 * scale-invariant gradient recovery factor near the Poincare boundary. */
static double flex_conformal_scale(double c, const double *x, size_t n) {
    if (!(c > 0.0) || !isfinite(c)) return 1.0;
    double ns = wubu_flex_norm_sq(x, n);
    if (!isfinite(ns)) return DBL_EPSILON;
    double nu = 1.0 - c * ns;
    if (!(nu > DBL_EPSILON)) nu = DBL_EPSILON;
    if (nu > 1.0) nu = 1.0;
    return nu;
}

/* Parameter update that keeps every component finite even when step * grad
 * overflows for extreme learning rates. */
static int flex_apply_update(double *p, const double *g, size_t n, double step) {
    if (!p || !g) return kFlexErrArgs;
    if (!isfinite(step)) step = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (!isfinite(p[i])) p[i] = 0.0;
        double gi = isfinite(g[i]) ? g[i] : 0.0;
        double delta = step * gi;
        if (!isfinite(delta)) {
            delta = gi > 0.0 ? DBL_MAX : (gi < 0.0 ? -DBL_MAX : 0.0);
        }
        double v = p[i] - delta;
        if (!isfinite(v)) {
            v = p[i] > 0.0 ? DBL_MAX / 4.0
                           : (p[i] < 0.0 ? -DBL_MAX / 4.0 : 0.0);
        }
        p[i] = v;
    }
    return kFlexOk;
}

static int softmax_stable(const double *logits, size_t n, double *probs) {
    if (!logits || !probs || n == 0) return -1;
    double mx = logits[0];
    for (size_t i = 1; i < n; ++i) {
        if (logits[i] > mx) mx = logits[i];
    }
    if (!isfinite(mx)) return -1;
    double sum = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double e = exp(logits[i] - mx);
        probs[i] = e;
        sum += e;
    }
    if (!(sum > 0.0) || !isfinite(sum)) return -1;
    double inv = 1.0 / sum;
    for (size_t i = 0; i < n; ++i) probs[i] *= inv;
    return 0;
}

static void matvec(const double *w, const double *x, double *out,
                   size_t rows, size_t cols) {
    for (size_t r = 0; r < rows; ++r) {
        const double *row = w + r * cols;
        double acc = 0.0;
        for (size_t c = 0; c < cols; ++c) acc += row[c] * x[c];
        out[r] = acc;
    }
}

/* ==========================================================================
 * RNG and scalar/vector helpers
 * ========================================================================== */

uint64_t wubu_flex_splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

double wubu_flex_uniform01(uint64_t *state) {
    return (double)(wubu_flex_splitmix64(state) >> 11) * (1.0 / 9007199254740992.0);
}

double wubu_flex_gaussian(uint64_t *state) {
    double u1 = wubu_flex_uniform01(state);
    double u2 = wubu_flex_uniform01(state);
    if (u1 < 1e-300) u1 = 1e-300;
    return sqrt(-2.0 * log(u1)) * cos(2.0 * kFlexPi * u2);
}

double wubu_flex_dot(const double *a, const double *b, size_t n) {
    double acc = 0.0;
    for (size_t i = 0; i < n; ++i) acc += a[i] * b[i];
    return acc;
}

double wubu_flex_norm_sq(const double *a, size_t n) {
    if (!a || n == 0) return 0.0;
    return flex_safe_norm_sq(a, n);
}

int wubu_flex_all_finite(const double *x, size_t n) {
    if (!x) return n == 0;
    for (size_t i = 0; i < n; ++i) {
        if (!isfinite(x[i])) return 0;
    }
    return 1;
}

int wubu_flex_softmax(const double *logits, size_t n, double *probs) {
    return softmax_stable(logits, n, probs);
}

int wubu_flex_argmax(const double *x, size_t n, size_t *out_idx) {
    if (!x || !out_idx || n == 0) return -1;
    size_t best = 0;
    for (size_t i = 1; i < n; ++i) {
        if (x[i] > x[best]) best = i;
    }
    *out_idx = best;
    return 0;
}

/* Cyclic Jacobi eigen-decomposition of a symmetric n x n matrix (row-major).
 * On return eigenvectors are stored columnwise in v (v[row*n + col]). */
static int jacobi_sym(double *a, size_t n, double *evals, double *v) {
    if (!a || !evals || !v || n == 0) return kFlexErrArgs;
    memset(v, 0, n * n * sizeof(double));
    for (size_t i = 0; i < n; ++i) v[i * n + i] = 1.0;
    for (size_t sweep = 0; sweep < 100; ++sweep) {
        double off = 0.0;
        for (size_t p = 0; p < n; ++p) {
            for (size_t q = p + 1; q < n; ++q) {
                off += a[p * n + q] * a[p * n + q];
            }
        }
        if (!isfinite(off)) return kFlexErrNumeric;
        if (off < 1e-30) break;
        for (size_t p = 0; p < n; ++p) {
            for (size_t q = p + 1; q < n; ++q) {
                double apq = a[p * n + q];
                if (fabs(apq) < 1e-300) continue;
                double app = a[p * n + p];
                double aqq = a[q * n + q];
                double theta = (aqq - app) / (2.0 * apq);
                double t;
                if (theta >= 0.0) {
                    t = 1.0 / (theta + sqrt(theta * theta + 1.0));
                } else {
                    t = -1.0 / (-theta + sqrt(theta * theta + 1.0));
                }
                double cs = 1.0 / sqrt(t * t + 1.0);
                double sn = t * cs;
                for (size_t r = 0; r < n; ++r) {
                    double arp = a[r * n + p];
                    double arq = a[r * n + q];
                    a[r * n + p] = cs * arp - sn * arq;
                    a[r * n + q] = sn * arp + cs * arq;
                }
                for (size_t c = 0; c < n; ++c) {
                    double apc = a[p * n + c];
                    double aqc = a[q * n + c];
                    a[p * n + c] = cs * apc - sn * aqc;
                    a[q * n + c] = sn * apc + cs * aqc;
                }
                for (size_t r = 0; r < n; ++r) {
                    double vrp = v[r * n + p];
                    double vrq = v[r * n + q];
                    v[r * n + p] = cs * vrp - sn * vrq;
                    v[r * n + q] = sn * vrp + cs * vrq;
                }
            }
        }
    }
    for (size_t i = 0; i < n; ++i) {
        if (!isfinite(a[i * n + i])) return kFlexErrNumeric;
        evals[i] = a[i * n + i];
    }
    return kFlexOk;
}

int wubu_flex_svd_rank_k(const double *a, size_t m, size_t n, size_t k,
                         double *out_approx, double *out_rel_err,
                         double *out_singular_values) {
    if (!a || m == 0 || n == 0) return kFlexErrArgs;
    if (n > SIZE_MAX / n || m > SIZE_MAX / n) return kFlexErrArgs;
    size_t total = m * n;
    if (!wubu_flex_all_finite(a, total)) return kFlexErrNonFinite;
    /* Capacity-limit: rank is clamped to the matrix rank capacity. */
    size_t rank_cap = m < n ? m : n;
    if (k > rank_cap) k = rank_cap;

    double amax = flex_absmax(a, total);
    if (!(amax > 0.0)) {
        if (out_approx) memset(out_approx, 0, total * sizeof(double));
        if (out_singular_values) memset(out_singular_values, 0, n * sizeof(double));
        if (out_rel_err) *out_rel_err = 0.0;
        return kFlexOk;
    }

    double *gram = (double *)calloc(n * n, sizeof(double));
    double *vecs = (double *)calloc(n * n, sizeof(double));
    double *evals = (double *)calloc(n, sizeof(double));
    size_t *order = (size_t *)calloc(n, sizeof(size_t));
    double *proj = (double *)calloc(k > 0 ? k : 1, sizeof(double));
    if (!gram || !vecs || !evals || !order || !proj) {
        free(gram); free(vecs); free(evals); free(order); free(proj);
        return kFlexErrAlloc;
    }

    /* Build the Gram matrix on the unit-scaled input so arbitrary scale
     * extremes cannot overflow the quadratic form. */
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < n; ++j) {
            double acc = 0.0;
            for (size_t r = 0; r < m; ++r) {
                double ai = a[r * n + i] / amax;
                double aj = a[r * n + j] / amax;
                acc += ai * aj;
            }
            gram[i * n + j] = acc;
        }
    }
    int jrc = jacobi_sym(gram, n, evals, vecs);
    if (jrc != kFlexOk) {
        free(gram); free(vecs); free(evals); free(order); free(proj);
        return jrc;
    }
    for (size_t i = 0; i < n; ++i) order[i] = i;
    for (size_t i = 1; i < n; ++i) {
        size_t key = order[i];
        size_t j = i;
        while (j > 0 && evals[order[j - 1]] < evals[key]) {
            order[j] = order[j - 1];
            --j;
        }
        order[j] = key;
    }
    if (out_singular_values) {
        for (size_t i = 0; i < n; ++i) {
            double lam = evals[order[i]];
            double sv = sqrt(lam > 0.0 ? lam : 0.0) * amax;
            if (!isfinite(sv)) sv = DBL_MAX;
            out_singular_values[i] = sv;
        }
    }
    double norm_a2 = 0.0;
    double diff2 = 0.0;
    for (size_t r = 0; r < m; ++r) {
        const double *row = a + r * n;
        for (size_t l = 0; l < n; ++l) {
            double q = row[l] / amax;
            norm_a2 += q * q;
        }
        for (size_t c = 0; c < k; ++c) {
            size_t col = order[c];
            double acc = 0.0;
            for (size_t l = 0; l < n; ++l) {
                acc += (row[l] / amax) * vecs[l * n + col];
            }
            proj[c] = acc;
        }
        for (size_t l = 0; l < n; ++l) {
            double approx = 0.0;
            for (size_t c = 0; c < k; ++c) {
                approx += proj[c] * vecs[l * n + order[c]];
            }
            if (out_approx) {
                double val = approx * amax;
                if (!isfinite(val)) val = approx > 0.0 ? DBL_MAX
                                                      : (approx < 0.0 ? -DBL_MAX : 0.0);
                out_approx[r * n + l] = val;
            }
            double d = row[l] / amax - approx;
            diff2 += d * d;
        }
    }
    if (out_rel_err) {
        double rel = 0.0;
        if (norm_a2 > 0.0 && isfinite(norm_a2) && isfinite(diff2)) {
            rel = sqrt(diff2 / norm_a2);
        }
        if (!isfinite(rel) || rel < 0.0) rel = DBL_MAX;
        *out_rel_err = rel;
    }
    free(gram); free(vecs); free(evals); free(order); free(proj);
    return kFlexOk;
}

/* ==========================================================================
 * Poincare ball primitives
 * ========================================================================== */

void wubu_flex_mobius_add(double c, const double *u, const double *v,
                          double *out, size_t d) {
    if (!out || d == 0) return;
    if (!u || !v || !isfinite(c) || c < 0.0 ||
        !wubu_flex_all_finite(u, d) || !wubu_flex_all_finite(v, d)) {
        memset(out, 0, d * sizeof(double));
        return;
    }
    double uv = wubu_flex_dot(u, v, d);
    double uu = wubu_flex_norm_sq(u, d);
    double vv = wubu_flex_norm_sq(v, d);
    double a = 1.0 + 2.0 * c * uv + c * vv;
    double b = 1.0 - c * uu;
    double den = 1.0 + 2.0 * c * uv + c * c * uu * vv;
    if (!isfinite(den) || den <= DBL_MIN) den = DBL_MIN;
    for (size_t i = 0; i < d; ++i) {
        double val = (a * u[i] + b * v[i]) / den;
        out[i] = isfinite(val) ? val : 0.0;
    }
}

void wubu_flex_exp0(double c, const double *v, double *out, size_t d) {
    if (!out || d == 0) return;
    if (!v || !isfinite(c) || c < 0.0 || !wubu_flex_all_finite(v, d)) {
        memset(out, 0, d * sizeof(double));
        return;
    }
    double vv = wubu_flex_norm_sq(v, d);
    double r = sqrt(c * vv);
    double k;
    if (r < 1e-8) {
        k = 0.5 - (c * vv) / 24.0;
    } else if (!isfinite(r)) {
        k = 0.0;
    } else {
        k = tanh(0.5 * r) / r;
    }
    for (size_t i = 0; i < d; ++i) {
        double val = k * v[i];
        out[i] = isfinite(val) ? val : 0.0;
    }
}

void wubu_flex_log0(double c, const double *y, double *out, size_t d) {
    if (!out || d == 0) return;
    if (!y || !isfinite(c) || c < 0.0 || !wubu_flex_all_finite(y, d)) {
        memset(out, 0, d * sizeof(double));
        return;
    }
    double yy = wubu_flex_norm_sq(y, d);
    double r = sqrt(c * yy);
    double k;
    if (r < 1e-8) {
        k = 2.0 * (1.0 + (c * yy) / 3.0);
    } else {
        if (!isfinite(r) || r >= 1.0) r = 1.0 - 1e-15;
        k = 2.0 * atanh(r) / r;
    }
    for (size_t i = 0; i < d; ++i) {
        double val = k * y[i];
        out[i] = isfinite(val) ? val : 0.0;
    }
}

/* Projection status helper. Sanitises non-finite components, clamps invalid
 * curvature to the Euclidean limit, bounds the target radius by nextafter()
 * of the interior curvature limit, and reports whether the projection was
 * active through *out_saturated. Returns kFlexOk or kFlexErrNonFinite when a
 * non-finite component had to be recovered (the vector is finite either way). */
static int flex_ball_project_status(double c, double *x, size_t d,
                                    double max_norm_sq, int *out_saturated) {
    if (out_saturated) *out_saturated = 0;
    if (!x) return kFlexErrArgs;
    if (d == 0) return kFlexOk;
    int recovered = 0;
    for (size_t i = 0; i < d; ++i) {
        if (!isfinite(x[i])) {
            x[i] = 0.0;
            recovered = 1;
        }
    }
    double cc = c;
    if (!isfinite(cc) || !(cc > 0.0)) {
        cc = 0.0;
        recovered = 1;
    }
    double limit = max_norm_sq;
    if (!isfinite(limit) || limit < 0.0) {
        limit = (cc > 0.0) ? nextafter(1.0 / cc, 0.0) : 1.0;
        recovered = 1;
    }
    if (cc > 0.0) {
        double interior = nextafter(1.0 / cc, 0.0);
        if (limit > interior) limit = interior;
    }
    if (!(limit > 0.0)) {
        for (size_t i = 0; i < d; ++i) x[i] = 0.0;
        if (out_saturated) *out_saturated = 1;
        return recovered ? kFlexErrNonFinite : kFlexOk;
    }
    double m = 0.0;
    double sum = flex_scaled_sq_sum(x, d, &m);
    if (!(m > 0.0) || !(sum > 0.0)) {
        return recovered ? kFlexErrNonFinite : kFlexOk;
    }
    /* Scale-invariant comparison: only rescale when ||x||^2 > limit. */
    double scale = sqrt(limit / sum) / m;
    if (!isfinite(scale)) {
        return recovered ? kFlexErrNonFinite : kFlexOk;
    }
    if (scale < 1.0) {
        for (size_t i = 0; i < d; ++i) {
            double v = x[i] * scale;
            x[i] = isfinite(v) ? v : 0.0;
        }
        if (out_saturated) *out_saturated = 1;
    }
    return recovered ? kFlexErrNonFinite : kFlexOk;
}

void wubu_flex_ball_project(double c, double *x, size_t d, double max_norm_sq) {
    (void)flex_ball_project_status(c, x, d, max_norm_sq, NULL);
}

static double flex_euclidean_dist(const double *u, const double *v, size_t d) {
    double m = 0.0;
    for (size_t i = 0; i < d; ++i) {
        double au = fabs(u[i]);
        double av = fabs(v[i]);
        if (au > m) m = au;
        if (av > m) m = av;
    }
    if (!(m > 0.0) || !isfinite(m)) return 0.0;
    double sum = 0.0;
    for (size_t i = 0; i < d; ++i) {
        double t = u[i] / m - v[i] / m;
        sum += t * t;
    }
    if (!(sum > 0.0) || !isfinite(sum)) return 0.0;
    double limit = sqrt(DBL_MAX / sum);
    if (m > limit) return DBL_MAX;
    return sqrt(sum) * m;
}

double wubu_flex_poincare_dist(double c, const double *u, const double *v, size_t d) {
    if (!u || !v) return 0.0;
    if (d == 0) return 0.0;
    for (size_t i = 0; i < d; ++i) {
        if (!isfinite(u[i]) || !isfinite(v[i])) return 0.0;
    }
    if (!isfinite(c) || !(c > 0.0)) {
        return flex_euclidean_dist(u, v, d);
    }
    double m = 0.0;
    for (size_t i = 0; i < d; ++i) {
        double au = fabs(u[i]);
        double av = fabs(v[i]);
        if (au > m) m = au;
        if (av > m) m = av;
    }
    if (!(m > 0.0)) return 0.0;
    double su = 0.0, sv = 0.0, sd = 0.0;
    for (size_t i = 0; i < d; ++i) {
        double a = u[i] / m;
        double b = v[i] / m;
        su += a * a;
        sv += b * b;
        double t = a - b;
        sd += t * t;
    }
    double cm = c * m;
    double cuu = isfinite(cm) ? cm * m * su : INFINITY;
    double cvv = isfinite(cm) ? cm * m * sv : INFINITY;
    double au = 1.0 - cuu;
    double av = 1.0 - cvv;
    if (!(au > DBL_EPSILON)) au = DBL_EPSILON;
    if (!(av > DBL_EPSILON)) av = DBL_EPSILON;
    double den = au * av;
    if (!(den > DBL_MIN)) den = DBL_MIN;
    double alpha_m1 = 0.0;
    double cm2 = isfinite(cm) ? cm * m : INFINITY;
    if (isfinite(cm2)) {
        alpha_m1 = 2.0 * cm2 * sd / den;
    } else {
        alpha_m1 = DBL_MAX / 8.0;
    }
    if (!isfinite(alpha_m1) || alpha_m1 < 0.0) alpha_m1 = DBL_MAX / 8.0;
    double alpha = 1.0 + alpha_m1;
    if (!isfinite(alpha) || alpha < 1.0) alpha = DBL_MAX / 8.0;
    double sqrtc = sqrt(c);
    if (!(sqrtc > 0.0) || !isfinite(sqrtc)) return flex_euclidean_dist(u, v, d);
    double dist = acosh(alpha) / sqrtc;
    if (!isfinite(dist) || dist < 0.0) dist = DBL_MAX;
    return dist;
}

double wubu_flex_max_norm_sq(const double *x, size_t n, size_t dim) {
    if (!x || n == 0 || dim == 0) return 0.0;
    double worst = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double *row = x + i * dim;
        if (!wubu_flex_all_finite(row, dim)) return DBL_MAX;
        double ns = wubu_flex_norm_sq(row, dim);
        if (ns > worst) worst = ns;
    }
    return worst;
}

/* Gradient of the Poincare distance with respect to u. */
static void poincare_dist_grad_u(double c, const double *u, const double *v,
                                 size_t d, double *grad) {
    if (!grad || d == 0) return;
    if (!u || !v || !isfinite(c) || !(c > 0.0)) {
        memset(grad, 0, d * sizeof(double));
        return;
    }
    for (size_t i = 0; i < d; ++i) {
        if (!isfinite(u[i]) || !isfinite(v[i])) {
            memset(grad, 0, d * sizeof(double));
            return;
        }
    }
    double uu = wubu_flex_norm_sq(u, d);
    double vv = wubu_flex_norm_sq(v, d);
    double diff2 = 0.0;
    for (size_t i = 0; i < d; ++i) {
        double t = u[i] - v[i];
        diff2 += t * t;
    }
    double au = 1.0 - c * uu;
    double av = 1.0 - c * vv;
    if (!(au > DBL_EPSILON)) au = DBL_EPSILON;
    if (!(av > DBL_EPSILON)) av = DBL_EPSILON;
    double den = au * av;
    if (!(den > DBL_MIN)) den = DBL_MIN;
    double alpha = 1.0 + 2.0 * c * diff2 / den;
    double inner = alpha * alpha - 1.0;
    if (!isfinite(alpha) || !isfinite(inner) || inner < 1e-24) {
        memset(grad, 0, d * sizeof(double));
        return;
    }
    double fac = 1.0 / (sqrt(c) * sqrt(inner));
    double inv_den = 1.0 / den;
    double inv_au2 = 1.0 / (au * au);
    for (size_t i = 0; i < d; ++i) {
        double g = 4.0 * c * (u[i] - v[i]) * inv_den
                 + 4.0 * c * c * diff2 * u[i] * inv_au2 / av;
        double gi = fac * g;
        grad[i] = isfinite(gi) ? gi : 0.0;
    }
}

/* ==========================================================================
 * MLA: Multi-head Latent Attention on the Poincare ball
 * ========================================================================== */

void wubu_mla_default_cfg(WuBuMlaCfg *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->d_model = 32;
    cfg->n_heads = 4;
    cfg->d_head = 8;
    cfg->d_latent = 8;
    cfg->d_rope = 4;
    cfg->c = 0.25;
    cfg->ball_radius_sq = 0.72;
    cfg->rope_base = 10000.0;
    cfg->rope_scale = 1.0;
    cfg->lift_scale = 0.5;
    cfg->content_scale = 1.0;
    cfg->position_scale = 1.0;
    cfg->init_std = 0.2;
    cfg->causal = 1;
}

static int mla_dims_valid(const WuBuMlaCfg *cfg) {
    if (!cfg) return 0;
    if (cfg->d_model == 0 || cfg->n_heads == 0 || cfg->d_head == 0) return 0;
    if (cfg->d_latent == 0 || cfg->d_rope == 0 || (cfg->d_rope % 2) != 0) return 0;
    if (!isfinite(cfg->c) || !(cfg->c > 0.0)) return 0;
    if (!isfinite(cfg->ball_radius_sq) || !(cfg->ball_radius_sq > 0.0)) return 0;
    if (!isfinite(cfg->rope_base) || !(cfg->rope_base > 0.0)) return 0;
    if (!isfinite(cfg->rope_scale) || !isfinite(cfg->lift_scale) ||
        !isfinite(cfg->content_scale) || !isfinite(cfg->position_scale)) {
        return 0;
    }
    if (cfg->n_heads > SIZE_MAX / cfg->d_head) return 0;
    if (cfg->d_model > SIZE_MAX / cfg->d_latent) return 0;
    return 1;
}

/* Config-derived latent/KV norm clamp with an epsilon floor on curvature.
 * Normal training activations sit far below this cap; it only engages for
 * extreme-scale inputs so NaNs/Infs cannot propagate into the ball. */
static double mla_norm_limit_sq(const WuBuMlaCfg *cfg) {
    double radius = (isfinite(cfg->ball_radius_sq) && cfg->ball_radius_sq > 0.0)
                  ? cfg->ball_radius_sq : 1.0;
    double c_floor = (isfinite(cfg->c) && cfg->c > DBL_EPSILON)
                   ? cfg->c : DBL_EPSILON;
    double dims = (double)cfg->d_model * (double)cfg->d_latent;
    double limit = radius * dims / c_floor;
    if (!isfinite(limit) || !(limit > 0.0)) limit = DBL_MAX / 8.0;
    return limit;
}

/* Clamp a finite vector inside a config-derived squared-norm budget. */
static int flex_clamp_norm_sq(double *x, size_t n, double limit_sq) {
    if (!x) return kFlexErrArgs;
    if (n == 0) return kFlexOk;
    for (size_t i = 0; i < n; ++i) {
        if (!isfinite(x[i])) return kFlexErrNonFinite;
    }
    if (!(limit_sq > 0.0) || !isfinite(limit_sq)) return kFlexOk;
    double m = 0.0;
    double sum = flex_scaled_sq_sum(x, n, &m);
    if (!(m > 0.0) || !(sum > 0.0)) return kFlexOk;
    double scale = sqrt(limit_sq / sum) / m;
    if (isfinite(scale) && scale < 1.0) {
        for (size_t i = 0; i < n; ++i) {
            double v = x[i] * scale;
            x[i] = isfinite(v) ? v : 0.0;
        }
    }
    return kFlexOk;
}

int wubu_mla_init(WuBuMla *mla, const WuBuMlaCfg *cfg, uint64_t seed) {
    if (!mla || !mla_dims_valid(cfg)) return -1;
    memset(mla, 0, sizeof(*mla));
    mla->cfg = *cfg;
    size_t nd = cfg->n_heads * cfg->d_head;
    size_t nq = cfg->n_heads * cfg->d_rope;
    mla->w_dkv = (double *)calloc(cfg->d_latent * cfg->d_model, sizeof(double));
    mla->w_uk  = (double *)calloc(nd * cfg->d_latent, sizeof(double));
    mla->w_uv  = (double *)calloc(nd * cfg->d_latent, sizeof(double));
    mla->w_q   = (double *)calloc(nd * cfg->d_model, sizeof(double));
    mla->w_qr  = (double *)calloc(nq * cfg->d_model, sizeof(double));
    mla->w_kr  = (double *)calloc(cfg->d_rope * cfg->d_model, sizeof(double));
    mla->w_o   = (double *)calloc(cfg->d_model * nd, sizeof(double));
    if (!mla->w_dkv || !mla->w_uk || !mla->w_uv || !mla->w_q ||
        !mla->w_qr || !mla->w_kr || !mla->w_o) {
        wubu_mla_destroy(mla);
        return -1;
    }
    uint64_t rng = seed ? seed : 0x9E3779B97F4A7C15ULL;
    double *all[7] = {mla->w_dkv, mla->w_uk, mla->w_uv, mla->w_q,
                      mla->w_qr, mla->w_kr, mla->w_o};
    size_t sizes[7] = {cfg->d_latent * cfg->d_model, nd * cfg->d_latent,
                       nd * cfg->d_latent, nd * cfg->d_model,
                       nq * cfg->d_model, cfg->d_rope * cfg->d_model,
                       cfg->d_model * nd};
    for (size_t k = 0; k < 7; ++k) {
        for (size_t i = 0; i < sizes[k]; ++i) {
            all[k][i] = cfg->init_std * wubu_flex_gaussian(&rng);
        }
    }
    return 0;
}

void wubu_mla_destroy(WuBuMla *mla) {
    if (!mla) return;
    free(mla->w_dkv);
    free(mla->w_uk);
    free(mla->w_uv);
    free(mla->w_q);
    free(mla->w_qr);
    free(mla->w_kr);
    free(mla->w_o);
    memset(mla, 0, sizeof(*mla));
}

size_t wubu_mla_kv_cache_elements(const WuBuMlaCfg *cfg) {
    if (!cfg) return 0;
    if (cfg->d_latent > SIZE_MAX - cfg->d_rope) return 0;
    return cfg->d_latent + cfg->d_rope;
}

double wubu_mla_kv_compression_ratio(const WuBuMlaCfg *cfg) {
    if (!cfg || cfg->n_heads == 0 || cfg->d_head == 0) return 0.0;
    if (cfg->d_head > SIZE_MAX / 2 || cfg->n_heads > SIZE_MAX / (2 * cfg->d_head)) {
        return 0.0;
    }
    size_t full = 2 * cfg->n_heads * cfg->d_head;
    size_t cache = wubu_mla_kv_cache_elements(cfg);
    if (cache == 0) return 0.0;
    double ratio = (double)full / (double)cache;
    return isfinite(ratio) ? ratio : 0.0;
}

int wubu_mla_compress(const WuBuMla *mla, const double *h, double *latent) {
    if (!mla || !h || !latent || !mla_dims_valid(&mla->cfg)) return kFlexErrArgs;
    const WuBuMlaCfg *cfg = &mla->cfg;
    if (!wubu_flex_all_finite(h, cfg->d_model)) return kFlexErrNonFinite;
    matvec(mla->w_dkv, h, latent, cfg->d_latent, cfg->d_model);
    if (!wubu_flex_all_finite(latent, cfg->d_latent)) return kFlexErrNumeric;
    if (flex_clamp_norm_sq(latent, cfg->d_latent, mla_norm_limit_sq(cfg)) != kFlexOk) {
        return kFlexErrNumeric;
    }
    return kFlexOk;
}

int wubu_mla_expand_kv(const WuBuMla *mla, const double *latent,
                       double *k, double *v) {
    if (!mla || !latent || !k || !v || !mla_dims_valid(&mla->cfg)) {
        return kFlexErrArgs;
    }
    const WuBuMlaCfg *cfg = &mla->cfg;
    if (!wubu_flex_all_finite(latent, cfg->d_latent)) return kFlexErrNonFinite;
    size_t nd = cfg->n_heads * cfg->d_head;
    matvec(mla->w_uk, latent, k, nd, cfg->d_latent);
    matvec(mla->w_uv, latent, v, nd, cfg->d_latent);
    if (!wubu_flex_all_finite(k, nd) || !wubu_flex_all_finite(v, nd)) {
        return kFlexErrNumeric;
    }
    double limit = mla_norm_limit_sq(cfg);
    flex_clamp_norm_sq(k, nd, limit);
    flex_clamp_norm_sq(v, nd, limit);
    return kFlexOk;
}

int wubu_mla_dense_kv(const WuBuMla *mla, const double *h, double *k, double *v) {
    if (!mla || !h || !k || !v || !mla_dims_valid(&mla->cfg)) return kFlexErrArgs;
    const WuBuMlaCfg *cfg = &mla->cfg;
    if (!wubu_flex_all_finite(h, cfg->d_model)) return kFlexErrNonFinite;
    size_t nd = cfg->n_heads * cfg->d_head;
    double *absorbed = (double *)calloc(nd * cfg->d_model, sizeof(double));
    if (!absorbed) return kFlexErrAlloc;
    /* Absorbed dense matrix: W_abs = W_up * W_down (MLA absorption identity). */
    for (size_t r = 0; r < nd; ++r) {
        for (size_t j = 0; j < cfg->d_model; ++j) {
            double acc = 0.0;
            for (size_t p = 0; p < cfg->d_latent; ++p) {
                acc += mla->w_uk[r * cfg->d_latent + p]
                     * mla->w_dkv[p * cfg->d_model + j];
            }
            absorbed[r * cfg->d_model + j] = acc;
        }
    }
    matvec(absorbed, h, k, nd, cfg->d_model);
    for (size_t r = 0; r < nd; ++r) {
        for (size_t j = 0; j < cfg->d_model; ++j) {
            double acc = 0.0;
            for (size_t p = 0; p < cfg->d_latent; ++p) {
                acc += mla->w_uv[r * cfg->d_latent + p]
                     * mla->w_dkv[p * cfg->d_model + j];
            }
            absorbed[r * cfg->d_model + j] = acc;
        }
    }
    matvec(absorbed, h, v, nd, cfg->d_model);
    free(absorbed);
    if (!wubu_flex_all_finite(k, nd) || !wubu_flex_all_finite(v, nd)) {
        return kFlexErrNumeric;
    }
    return kFlexOk;
}

double wubu_mla_reconstruction_error(const WuBuMla *mla, const double *h, size_t T) {
    if (!mla || !h || T == 0) return -1.0;
    const WuBuMlaCfg *cfg = &mla->cfg;
    size_t nd = cfg->n_heads * cfg->d_head;
    double *latent = (double *)calloc(cfg->d_latent, sizeof(double));
    double *k_rec = (double *)calloc(nd, sizeof(double));
    double *v_rec = (double *)calloc(nd, sizeof(double));
    double *k_ref = (double *)calloc(nd, sizeof(double));
    double *v_ref = (double *)calloc(nd, sizeof(double));
    if (!latent || !k_rec || !v_rec || !k_ref || !v_ref) {
        free(latent); free(k_rec); free(v_rec); free(k_ref); free(v_ref);
        return -1.0;
    }
    double max_err = 0.0;
    double max_ref = 0.0;
    for (size_t t = 0; t < T; ++t) {
        if (wubu_mla_compress(mla, h + t * cfg->d_model, latent) != 0 ||
            wubu_mla_expand_kv(mla, latent, k_rec, v_rec) != 0 ||
            wubu_mla_dense_kv(mla, h + t * cfg->d_model, k_ref, v_ref) != 0) {
            free(latent); free(k_rec); free(v_rec); free(k_ref); free(v_ref);
            return -1.0;
        }
        for (size_t i = 0; i < nd; ++i) {
            double ek = fabs(k_ref[i] - k_rec[i]);
            double ev = fabs(v_ref[i] - v_rec[i]);
            if (ek > max_err) max_err = ek;
            if (ev > max_err) max_err = ev;
            double ak = fabs(k_ref[i]);
            double av = fabs(v_ref[i]);
            if (ak > max_ref) max_ref = ak;
            if (av > max_ref) max_ref = av;
        }
    }
    free(latent); free(k_rec); free(v_rec); free(k_ref); free(v_ref);
    if (max_ref < 1e-12) max_ref = 1e-12;
    return max_err / max_ref;
}

int wubu_mla_gyro_rope_tangent(const WuBuMlaCfg *cfg, const double *key,
                               size_t pos, double *out_tangent) {
    if (!cfg || !key || !out_tangent) return kFlexErrArgs;
    if (cfg->d_rope == 0 || (cfg->d_rope % 2) != 0) return kFlexErrArgs;
    if (!isfinite(cfg->rope_base) || !(cfg->rope_base > 0.0)) return kFlexErrArgs;
    if (!isfinite(cfg->rope_scale)) return kFlexErrArgs;
    if (!wubu_flex_all_finite(key, cfg->d_rope)) return kFlexErrNonFinite;
    size_t pairs = cfg->d_rope / 2;
    for (size_t p = 0; p < pairs; ++p) {
        double freq = 1.0 / pow(cfg->rope_base,
                                (2.0 * (double)p) / (double)cfg->d_rope);
        double angle = (double)pos * cfg->rope_scale * freq;
        if (!isfinite(freq) || !isfinite(angle)) angle = 0.0;
        double cs = cos(angle);
        double sn = sin(angle);
        double a = key[2 * p];
        double b = key[2 * p + 1];
        double r0 = a * cs - b * sn;
        double r1 = a * sn + b * cs;
        out_tangent[2 * p]     = isfinite(r0) ? r0 : 0.0;
        out_tangent[2 * p + 1] = isfinite(r1) ? r1 : 0.0;
    }
    return kFlexOk;
}

int wubu_mla_gyro_rope(const WuBuMla *mla, const double *key, size_t pos,
                       double *out_point) {
    if (!mla || !key || !out_point || !mla_dims_valid(&mla->cfg)) {
        return kFlexErrArgs;
    }
    size_t dr = mla->cfg.d_rope;
    double *tan = (double *)calloc(dr, sizeof(double));
    if (!tan) return kFlexErrAlloc;
    int rc = wubu_mla_gyro_rope_tangent(&mla->cfg, key, pos, tan);
    if (rc == kFlexOk) {
        wubu_flex_exp0(mla->cfg.c, tan, out_point, dr);
        wubu_flex_ball_project(mla->cfg.c, out_point, dr, mla->cfg.ball_radius_sq);
        if (!wubu_flex_all_finite(out_point, dr)) {
            memset(out_point, 0, dr * sizeof(double));
            rc = kFlexErrNumeric;
        }
    }
    free(tan);
    return rc;
}

static void mla_lift(const WuBuMlaCfg *cfg, const double *x, double *out, size_t dim) {
    double *tan = (double *)calloc(dim, sizeof(double));
    if (!tan) {
        memset(out, 0, dim * sizeof(double));
        return;
    }
    int finite = wubu_flex_all_finite(x, dim);
    for (size_t i = 0; i < dim; ++i) {
        tan[i] = finite ? cfg->lift_scale * x[i] : 0.0;
    }
    wubu_flex_exp0(cfg->c, tan, out, dim);
    wubu_flex_ball_project(cfg->c, out, dim, cfg->ball_radius_sq);
    free(tan);
}

/* Cached compressed latent + decoupled RoPE key per token. This is the only
 * per-token state retained by the absorbed inference path: full expanded K/V
 * is never cached (cache elements = d_latent + d_rope). */
typedef struct {
    size_t n_tokens;
    size_t d_latent;
    size_t d_rope;
    double *latent;
    double *k_rope;
} WuBuMlaLatentCache;

static void mla_latent_cache_free(WuBuMlaLatentCache *cache) {
    if (!cache) return;
    free(cache->latent);
    free(cache->k_rope);
    memset(cache, 0, sizeof(*cache));
}

static int mla_latent_cache_init(WuBuMlaLatentCache *cache,
                                 const WuBuMlaCfg *cfg, size_t T) {
    if (!cache || !cfg || T == 0) return kFlexErrArgs;
    memset(cache, 0, sizeof(*cache));
    if (T > SIZE_MAX / cfg->d_latent || T > SIZE_MAX / cfg->d_rope) {
        return kFlexErrArgs;
    }
    cache->n_tokens = T;
    cache->d_latent = cfg->d_latent;
    cache->d_rope = cfg->d_rope;
    cache->latent = (double *)calloc(T * cfg->d_latent, sizeof(double));
    cache->k_rope = (double *)calloc(T * cfg->d_rope, sizeof(double));
    if (!cache->latent || !cache->k_rope) {
        mla_latent_cache_free(cache);
        return kFlexErrAlloc;
    }
    return kFlexOk;
}

static int mla_weights_finite(const WuBuMla *mla) {
    if (!mla) return 0;
    const WuBuMlaCfg *cfg = &mla->cfg;
    size_t nd = cfg->n_heads * cfg->d_head;
    size_t nq = cfg->n_heads * cfg->d_rope;
    if (!mla->w_dkv || !mla->w_uk || !mla->w_uv || !mla->w_q ||
        !mla->w_qr || !mla->w_kr || !mla->w_o) {
        return 0;
    }
    return wubu_flex_all_finite(mla->w_dkv, cfg->d_latent * cfg->d_model) &&
           wubu_flex_all_finite(mla->w_uk, nd * cfg->d_latent) &&
           wubu_flex_all_finite(mla->w_uv, nd * cfg->d_latent) &&
           wubu_flex_all_finite(mla->w_q, nd * cfg->d_model) &&
           wubu_flex_all_finite(mla->w_qr, nq * cfg->d_model) &&
           wubu_flex_all_finite(mla->w_kr, cfg->d_rope * cfg->d_model) &&
           wubu_flex_all_finite(mla->w_o, cfg->d_model * nd);
}

/* Absorbed value midpoint: rebuild one head's value ball points from cached
 * latents on demand and accumulate the weighted Einstein midpoint without
 * materialising a full T x n_heads*d_head K/V cache. */
static int mla_absorbed_midpoint(const WuBuMlaCfg *cfg, const WuBuMla *mla,
                                 const double *latents, size_t nkeys,
                                 size_t head, const double *weights,
                                 double *out) {
    size_t dh = cfg->d_head;
    size_t dl = cfg->d_latent;
    double *acc = (double *)calloc(dh, sizeof(double));
    double *vtan = (double *)calloc(dh, sizeof(double));
    double *vball = (double *)calloc(dh, sizeof(double));
    if (!acc || !vtan || !vball) {
        free(acc); free(vtan); free(vball);
        return kFlexErrAlloc;
    }
    double wsum = 0.0;
    for (size_t s = 0; s < nkeys; ++s) {
        const double *z = latents + s * dl;
        for (size_t r = 0; r < dh; ++r) {
            const double *wrow = mla->w_uv + (head * dh + r) * dl;
            double a = 0.0;
            for (size_t p = 0; p < dl; ++p) a += wrow[p] * z[p];
            vtan[r] = a * cfg->lift_scale;
        }
        wubu_flex_exp0(cfg->c, vtan, vball, dh);
        wubu_flex_ball_project(cfg->c, vball, dh, cfg->ball_radius_sq);
        double ns = wubu_flex_norm_sq(vball, dh);
        double denom = 1.0 + cfg->c * ns;
        double w = weights[s];
        double fac = (isfinite(denom) && denom > 0.0 && isfinite(w))
                   ? 2.0 * w / denom : 0.0;
        for (size_t r = 0; r < dh; ++r) acc[r] += fac * vball[r];
        wsum += isfinite(w) ? w : 0.0;
    }
    int rc = kFlexOk;
    if (!(wsum > 0.0) || !isfinite(wsum)) {
        memset(out, 0, dh * sizeof(double));
    } else {
        double nk = wubu_flex_norm_sq(acc, dh) / (wsum * wsum);
        double arg = 1.0 - cfg->c * nk;
        if (arg < 0.0) arg = 0.0;
        double denom = wsum * (1.0 + sqrt(arg));
        if (!(denom > 0.0) || !isfinite(denom)) {
            memset(out, 0, dh * sizeof(double));
            rc = kFlexErrNumeric;
        } else {
            for (size_t r = 0; r < dh; ++r) {
                double v = acc[r] / denom;
                out[r] = isfinite(v) ? v : 0.0;
            }
        }
    }
    free(acc); free(vtan); free(vball);
    return rc;
}

int wubu_mla_forward(const WuBuMla *mla, const double *h, size_t T,
                     double *out, double *out_max_bn2) {
    if (!mla || !h || !out || T == 0 || !mla_dims_valid(&mla->cfg)) {
        return kFlexErrArgs;
    }
    const WuBuMlaCfg *cfg = &mla->cfg;
    size_t dm = cfg->d_model;
    size_t nh = cfg->n_heads;
    size_t dh = cfg->d_head;
    size_t nd = nh * dh;
    size_t dr = cfg->d_rope;
    size_t nq = nh * dr;
    size_t dl = cfg->d_latent;

    if (T > SIZE_MAX / dm || T > SIZE_MAX / nd || T > SIZE_MAX / nq ||
        T > SIZE_MAX / dr) {
        return kFlexErrArgs;
    }
    if (!mla_weights_finite(mla)) return kFlexErrNonFinite;
    if (!wubu_flex_all_finite(h, T * dm)) return kFlexErrNonFinite;

    int rc = kFlexErrNumeric;
    WuBuMlaLatentCache cache;
    memset(&cache, 0, sizeof(cache));
    double *q_tan = NULL, *qr = NULL, *kr = NULL;
    double *q_ball = NULL, *q_log = NULL, *q_pos = NULL;
    double *q_abs = NULL, *scores = NULL, *weights = NULL, *mid = NULL;
    double *head_out = NULL, *tmp = NULL;

    if (mla_latent_cache_init(&cache, cfg, T) != kFlexOk) {
        return kFlexErrAlloc;
    }
    q_tan   = (double *)calloc(nd, sizeof(double));
    qr      = (double *)calloc(nq, sizeof(double));
    kr      = (double *)calloc(dr, sizeof(double));
    q_ball  = (double *)calloc(T * nd, sizeof(double));
    q_log   = (double *)calloc(T * nd, sizeof(double));
    q_pos   = (double *)calloc(T * nq, sizeof(double));
    q_abs   = (double *)calloc(dl, sizeof(double));
    scores  = (double *)calloc(T, sizeof(double));
    weights = (double *)calloc(T, sizeof(double));
    mid     = (double *)calloc(dh, sizeof(double));
    head_out = (double *)calloc(nd, sizeof(double));
    tmp     = (double *)calloc(dh, sizeof(double));
    if (!q_tan || !qr || !kr || !q_ball || !q_log || !q_pos || !q_abs ||
        !scores || !weights || !mid || !head_out || !tmp) {
        rc = kFlexErrAlloc;
        goto cleanup;
    }

    /* Prefill: cache only compressed latents and decoupled RoPE keys. */
    double max_bn2 = 0.0;
    for (size_t t = 0; t < T; ++t) {
        const double *ht = h + t * dm;
        double *zt = cache.latent + t * dl;
        matvec(mla->w_dkv, ht, zt, dl, dm);
        if (!wubu_flex_all_finite(zt, dl)) { rc = kFlexErrNumeric; goto cleanup; }
        flex_clamp_norm_sq(zt, dl, mla_norm_limit_sq(cfg));

        matvec(mla->w_kr, ht, kr, dr, dm);
        if (wubu_mla_gyro_rope_tangent(cfg, kr, t,
                                       cache.k_rope + t * dr) != kFlexOk) {
            rc = kFlexErrNumeric;
            goto cleanup;
        }

        matvec(mla->w_q, ht, q_tan, nd, dm);
        matvec(mla->w_qr, ht, qr, nq, dm);
        for (size_t i = 0; i < nh; ++i) {
            if (wubu_mla_gyro_rope_tangent(cfg, qr + i * dr, t,
                                           q_pos + t * nq + i * dr) != kFlexOk) {
                rc = kFlexErrNumeric;
                goto cleanup;
            }
            double *qb = q_ball + t * nd + i * dh;
            mla_lift(cfg, q_tan + i * dh, qb, dh);
            wubu_flex_log0(cfg->c, qb, q_log + t * nd + i * dh, dh);
            double n1 = wubu_flex_norm_sq(qb, dh);
            if (n1 > max_bn2) max_bn2 = n1;
        }
    }

    double inv_sqrt_dh = 1.0 / sqrt((double)dh);
    double inv_sqrt_dr = 1.0 / sqrt((double)dr);
    for (size_t t = 0; t < T; ++t) {
        for (size_t i = 0; i < nh; ++i) {
            size_t nkeys = cfg->causal ? (t + 1) : T;
            const double *qlog = q_log + t * nd + i * dh;
            const double *qp = q_pos + t * nq + i * dr;
            /* Absorbed query projection: q_abs = W_uk^T q_log (d_latent). */
            for (size_t p = 0; p < dl; ++p) {
                double acc = 0.0;
                for (size_t r = 0; r < dh; ++r) {
                    acc += mla->w_uk[(i * dh + r) * dl + p] * qlog[r];
                }
                q_abs[p] = isfinite(acc) ? acc : 0.0;
            }
            bool saturated = false;
            for (size_t s = 0; s < nkeys; ++s) {
                const double *zs = cache.latent + s * dl;
                const double *kp = cache.k_rope + s * dr;
                double content = wubu_flex_dot(q_abs, zs, dl)
                               * cfg->content_scale * inv_sqrt_dh;
                double position = wubu_flex_dot(qp, kp, dr)
                                * cfg->position_scale * inv_sqrt_dr;
                double score = content + position;
                if (!isfinite(score)) {
                    saturated = true;
                    score = 0.0;
                }
                scores[s] = score;
            }
            if (saturated) {
                /* Conformal recovery shrinks rotated tangents near the rim. */
                double nu = flex_conformal_scale(cfg->c, q_ball + t * nd + i * dh, dh);
                for (size_t s = 0; s < nkeys; ++s) scores[s] *= nu;
            }
            if (softmax_stable(scores, nkeys, weights) != 0) goto cleanup;
            if (mla_absorbed_midpoint(cfg, mla, cache.latent, nkeys, i,
                                      weights, mid) != kFlexOk) {
                goto cleanup;
            }
            double nmid = wubu_flex_norm_sq(mid, dh);
            if (nmid > max_bn2) max_bn2 = nmid;
            wubu_flex_log0(cfg->c, mid, tmp, dh);
            for (size_t j = 0; j < dh; ++j) head_out[i * dh + j] = tmp[j];
        }
        matvec(mla->w_o, head_out, out + t * dm, dm, nd);
    }
    if (!wubu_flex_all_finite(out, T * dm)) {
        memset(out, 0, T * dm * sizeof(double));
        rc = kFlexErrNumeric;
        goto cleanup;
    }
    if (out_max_bn2) *out_max_bn2 = max_bn2;
    rc = kFlexOk;

cleanup:
    mla_latent_cache_free(&cache);
    free(q_tan); free(qr); free(kr);
    free(q_ball); free(q_log); free(q_pos);
    free(q_abs); free(scores); free(weights); free(mid);
    free(head_out); free(tmp);
    return rc;
}

/* ==========================================================================
 * MTP: Multi-Token Prediction
 * ========================================================================== */

void wubu_mtp_default_cfg(WuBuMtpCfg *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->vocab_size = 16;
    cfg->d_model = 16;
    cfg->n_heads = 3;
    cfg->context_window = 4;
    cfg->loss_weight = 1.0;
    cfg->init_std = 0.05;
}

static int mtp_dims_valid(const WuBuMtpCfg *cfg) {
    if (!cfg) return 0;
    if (cfg->vocab_size == 0 || cfg->d_model == 0 || cfg->n_heads == 0) return 0;
    if (!isfinite(cfg->loss_weight) || !(cfg->loss_weight > 0.0)) return 0;
    if (!isfinite(cfg->init_std) || cfg->init_std < 0.0) return 0;
    if (cfg->d_model > SIZE_MAX / cfg->vocab_size) return 0;
    if (cfg->n_heads > SIZE_MAX / (cfg->vocab_size * cfg->d_model)) return 0;
    if (cfg->context_window > SIZE_MAX / cfg->d_model) return 0;
    return 1;
}

/* Lightweight per-horizon telemetry for the optional total-variation MTP
 * objective: expected draft acceptance (mean p_target) and entropy. */
typedef struct {
    size_t n_heads;
    double entropy[32];
    double acceptance[32];
    double tv[32];
} WuBuMtpTelemetry;

static WuBuMtpTelemetry g_mtp_telemetry;

/* Optional TV objective blend, selectable through the environment so the
 * default cross-entropy behaviour is unchanged. */
static double mtp_tv_weight(void) {
    const char *env = getenv("WUBU_MTP_TV_WEIGHT");
    if (!env || !*env) return 0.0;
    char *end = NULL;
    double w = strtod(env, &end);
    if (end == env || !isfinite(w) || w < 0.0) return 0.0;
    if (w > 1.0) w = 1.0;
    return w;
}

/* Config-derived parameter bound; only engages at extreme scales. */
static double mtp_param_limit(const WuBuMtpCfg *cfg) {
    double scale = (isfinite(cfg->init_std) && cfg->init_std > 0.0)
                 ? cfg->init_std : 1.0;
    double dims = (double)cfg->d_model * (double)cfg->vocab_size;
    double limit = (1.0 + dims) / scale;
    if (!isfinite(limit) || !(limit > 0.0)) limit = DBL_MAX / 8.0;
    return limit;
}

static int mtp_params_finite(const WuBuMtp *m) {
    if (!m || !mtp_dims_valid(&m->cfg)) return 0;
    const WuBuMtpCfg *cfg = &m->cfg;
    size_t V = cfg->vocab_size;
    size_t d = cfg->d_model;
    size_t H = cfg->n_heads;
    size_t W = cfg->context_window;
    if (!m->embed || !m->ctx_w || !m->w_head || !m->b_head) return 0;
    size_t n_embed = V * d;
    size_t n_ctx = W * d;
    size_t n_w = H * V * d;
    size_t n_b = H * V;
    return wubu_flex_all_finite(m->embed, n_embed) &&
           wubu_flex_all_finite(m->ctx_w, n_ctx) &&
           wubu_flex_all_finite(m->w_head, n_w) &&
           wubu_flex_all_finite(m->b_head, n_b);
}

int wubu_mtp_init(WuBuMtp *m, const WuBuMtpCfg *cfg, uint64_t seed) {
    if (!m || !mtp_dims_valid(cfg)) return -1;
    memset(m, 0, sizeof(*m));
    m->cfg = *cfg;
    size_t V = cfg->vocab_size;
    size_t d = cfg->d_model;
    size_t H = cfg->n_heads;
    size_t W = cfg->context_window;
    size_t n_embed = V * d;
    size_t n_ctx = W * d;
    size_t n_w = H * V * d;
    size_t n_b = H * V;
    size_t total = n_embed + n_ctx + n_w + n_b;
    m->embed  = (double *)calloc(n_embed, sizeof(double));
    m->ctx_w  = (double *)calloc(n_ctx > 0 ? n_ctx : 1, sizeof(double));
    m->w_head = (double *)calloc(n_w, sizeof(double));
    m->b_head = (double *)calloc(n_b, sizeof(double));
    m->g_embed  = (double *)calloc(n_embed, sizeof(double));
    m->g_ctx_w  = (double *)calloc(n_ctx > 0 ? n_ctx : 1, sizeof(double));
    m->g_w_head = (double *)calloc(n_w, sizeof(double));
    m->g_b_head = (double *)calloc(n_b, sizeof(double));
    m->adam_m = (double *)calloc(total, sizeof(double));
    m->adam_v = (double *)calloc(total, sizeof(double));
    if (!m->embed || !m->ctx_w || !m->w_head || !m->b_head || !m->g_embed ||
        !m->g_ctx_w || !m->g_w_head || !m->g_b_head || !m->adam_m || !m->adam_v) {
        wubu_mtp_destroy(m);
        return -1;
    }
    uint64_t rng = seed ? seed : 0x9E3779B97F4A7C15ULL;
    for (size_t i = 0; i < n_embed; ++i) m->embed[i] = cfg->init_std * wubu_flex_gaussian(&rng);
    for (size_t i = 0; i < n_ctx; ++i) m->ctx_w[i] = cfg->init_std * wubu_flex_gaussian(&rng);
    for (size_t i = 0; i < n_w; ++i) m->w_head[i] = cfg->init_std * wubu_flex_gaussian(&rng);
    m->adam_t = 0;
    return 0;
}

void wubu_mtp_destroy(WuBuMtp *m) {
    if (!m) return;
    free(m->embed);
    free(m->ctx_w);
    free(m->w_head);
    free(m->b_head);
    free(m->g_embed);
    free(m->g_ctx_w);
    free(m->g_w_head);
    free(m->g_b_head);
    free(m->adam_m);
    free(m->adam_v);
    memset(m, 0, sizeof(*m));
}

int wubu_mtp_zero_grad(WuBuMtp *m) {
    if (!m || !m->g_embed || !m->g_ctx_w || !m->g_w_head || !m->g_b_head) {
        return kFlexErrArgs;
    }
    if (!mtp_dims_valid(&m->cfg)) return kFlexErrArgs;
    size_t V = m->cfg.vocab_size;
    size_t d = m->cfg.d_model;
    size_t H = m->cfg.n_heads;
    size_t W = m->cfg.context_window;
    memset(m->g_embed, 0, V * d * sizeof(double));
    memset(m->g_ctx_w, 0, W * d * sizeof(double));
    memset(m->g_w_head, 0, H * V * d * sizeof(double));
    memset(m->g_b_head, 0, H * V * sizeof(double));
    return kFlexOk;
}

static int mtp_compute(WuBuMtp *m, const uint32_t *tokens, size_t T,
                       double *out_loss, double *out_per_head, int need_grad) {
    if (!m || !tokens || T == 0 || !mtp_dims_valid(&m->cfg)) return kFlexErrArgs;
    if (!mtp_params_finite(m)) return kFlexErrNonFinite;
    const WuBuMtpCfg *cfg = &m->cfg;
    size_t V = cfg->vocab_size;
    size_t d = cfg->d_model;
    size_t H = cfg->n_heads;
    size_t W = cfg->context_window;
    if (T > SIZE_MAX / d) return kFlexErrArgs;
    for (size_t t = 0; t < T; ++t) {
        if (tokens[t] >= V) return kFlexErrArgs;
    }
    double *hidden = (double *)calloc(T * d, sizeof(double));
    double *g_hidden = need_grad ? (double *)calloc(T * d, sizeof(double)) : NULL;
    double *logits = (double *)calloc(V, sizeof(double));
    double *probs = (double *)calloc(V, sizeof(double));
    if (!hidden || !logits || !probs || (need_grad && !g_hidden)) {
        free(hidden); free(g_hidden); free(logits); free(probs);
        return kFlexErrAlloc;
    }

    /* Causal multi-token context: hidden state at t mixes the current token
     * embedding with a learned depthwise kernel over the preceding W tokens. */
    for (size_t t = 0; t < T; ++t) {
        const double *e_cur = m->embed + (size_t)tokens[t] * d;
        double *h_t = hidden + t * d;
        for (size_t j = 0; j < d; ++j) h_t[j] = e_cur[j];
        size_t wmax = (W < t) ? W : t;
        for (size_t w = 1; w <= wmax; ++w) {
            const double *e_prev = m->embed + (size_t)tokens[t - w] * d;
            const double *cw = m->ctx_w + (w - 1) * d;
            for (size_t j = 0; j < d; ++j) h_t[j] += cw[j] * e_prev[j];
        }
    }
    if (!wubu_flex_all_finite(hidden, T * d)) {
        free(hidden); free(g_hidden); free(logits); free(probs);
        return kFlexErrNumeric;
    }

    memset(&g_mtp_telemetry, 0, sizeof(g_mtp_telemetry));
    g_mtp_telemetry.n_heads = H < 32 ? H : (size_t)32;
    double tv_w = mtp_tv_weight();

    double total = 0.0;
    int any_head = 0;
    for (size_t h = 0; h < H; ++h) {
        size_t k = h + 1;
        size_t N = 0;
        size_t offset = 0;
        if (T > k) {
            N = T - k;
            offset = k;
        } else if (T == 1 && h == 0) {
            /* Singleton scalar fallback: self-prediction with head 0. */
            N = 1;
            offset = 0;
        } else {
            if (out_per_head) out_per_head[h] = 0.0;
            continue;
        }
        any_head = 1;
        double head_loss = 0.0;
        double head_entropy = 0.0;
        double head_accept = 0.0;
        double scale = cfg->loss_weight / (double)H / (double)N;
        for (size_t t = 0; t < N; ++t) {
            const double *hidden_t = hidden + t * d;
            for (size_t v = 0; v < V; ++v) {
                const double *row = m->w_head + (h * V + v) * d;
                double z = m->b_head[h * V + v] + wubu_flex_dot(row, hidden_t, d);
                if (!isfinite(z)) {
                    free(hidden); free(g_hidden); free(logits); free(probs);
                    return kFlexErrNumeric;
                }
                logits[v] = z;
            }
            if (softmax_stable(logits, V, probs) != 0) {
                free(hidden); free(g_hidden); free(logits); free(probs);
                return kFlexErrNumeric;
            }
            uint32_t target = tokens[t + offset];
            double pt = probs[target];
            if (pt < 1e-300) pt = 1e-300;
            double ce = -log(pt);
            double tv = 1.0 - pt;
            if (tv < 0.0) tv = 0.0;
            head_loss += (tv_w > 0.0) ? ((1.0 - tv_w) * ce + tv_w * tv) : ce;
            double entropy = 0.0;
            for (size_t v = 0; v < V; ++v) {
                double pv = probs[v];
                if (pv > 0.0) entropy -= pv * log(pv > 1e-300 ? pv : 1e-300);
            }
            if (!isfinite(entropy)) entropy = 0.0;
            head_entropy += entropy;
            head_accept += probs[target];
            if (need_grad) {
                double *gh = g_hidden + t * d;
                double dcoef = (tv_w > 0.0)
                             ? ((1.0 - tv_w) + tv_w * probs[target]) : 1.0;
                for (size_t v = 0; v < V; ++v) {
                    double dl = (probs[v] - (v == (size_t)target ? 1.0 : 0.0))
                              * scale * dcoef;
                    m->g_b_head[h * V + v] += dl;
                    double *grow = m->g_w_head + (h * V + v) * d;
                    const double *wrow = m->w_head + (h * V + v) * d;
                    for (size_t j = 0; j < d; ++j) {
                        grow[j] += dl * hidden_t[j];
                        gh[j] += dl * wrow[j];
                    }
                }
            }
        }
        head_loss /= (double)N;
        head_entropy /= (double)N;
        head_accept /= (double)N;
        if (h < 32) {
            g_mtp_telemetry.entropy[h] = head_entropy;
            g_mtp_telemetry.acceptance[h] = head_accept;
            g_mtp_telemetry.tv[h] = tv_w > 0.0 ? 1.0 - head_accept : 0.0;
        }
        if (out_per_head) out_per_head[h] = head_loss;
        total += (cfg->loss_weight / (double)H) * head_loss;
    }

    /* Backpropagate the causal context mixing into embeddings and kernel. */
    if (need_grad) {
        for (size_t t = 0; t < T; ++t) {
            const double *gh = g_hidden + t * d;
            double *ge_cur = m->g_embed + (size_t)tokens[t] * d;
            for (size_t j = 0; j < d; ++j) ge_cur[j] += gh[j];
            size_t wmax = (W < t) ? W : t;
            for (size_t w = 1; w <= wmax; ++w) {
                const double *e_prev = m->embed + (size_t)tokens[t - w] * d;
                const double *cw = m->ctx_w + (w - 1) * d;
                double *gcw = m->g_ctx_w + (w - 1) * d;
                double *ge_prev = m->g_embed + (size_t)tokens[t - w] * d;
                for (size_t j = 0; j < d; ++j) {
                    gcw[j] += gh[j] * e_prev[j];
                    ge_prev[j] += gh[j] * cw[j];
                }
            }
        }
    }

    free(hidden);
    free(g_hidden);
    free(logits);
    free(probs);
    if (!any_head) return kFlexErrArgs;
    if (!isfinite(total)) return kFlexErrNumeric;
    if (out_loss) *out_loss = total;
    return kFlexOk;
}

int wubu_mtp_forward(const WuBuMtp *m, const uint32_t *tokens, size_t T,
                     double *out_loss, double *out_per_head) {
    if (!m || !tokens || T == 0 || !mtp_dims_valid(&m->cfg)) return kFlexErrArgs;
    WuBuMtp *mut = (WuBuMtp *)m; /* never writes gradients when need_grad = 0 */
    return mtp_compute(mut, tokens, T, out_loss, out_per_head, 0);
}

int wubu_mtp_loss_and_grad(WuBuMtp *m, const uint32_t *tokens, size_t T,
                           double *out_loss, double *out_per_head) {
    if (!m || !tokens || T == 0 || !mtp_dims_valid(&m->cfg)) return kFlexErrArgs;
    if (wubu_mtp_zero_grad(m) != kFlexOk) return kFlexErrAlloc;
    return mtp_compute(m, tokens, T, out_loss, out_per_head, 1);
}

static int adam_update_array(double *p, const double *g, double *mom, double *var,
                             size_t n, double lr, double b1, double b2,
                             double eps, double wd, double bc1, double bc2,
                             double limit) {
    if (!p || !g || !mom || !var) return kFlexErrArgs;
    if (!isfinite(bc1) || !(bc1 > 0.0)) bc1 = 1.0;
    if (!isfinite(bc2) || !(bc2 > 0.0)) bc2 = 1.0;
    for (size_t i = 0; i < n; ++i) {
        double gi = isfinite(g[i]) ? g[i] : 0.0;
        double prev_m = isfinite(mom[i]) ? mom[i] : 0.0;
        double prev_v = isfinite(var[i]) && var[i] >= 0.0 ? var[i] : 0.0;
        double mi = b1 * prev_m + (1.0 - b1) * gi;
        double vi = b2 * prev_v + (1.0 - b2) * gi * gi;
        if (!isfinite(mi)) mi = 0.0;
        if (!isfinite(vi) || vi < 0.0) vi = 0.0;
        mom[i] = mi;
        var[i] = vi;
        double mhat = mi / bc1;
        double vhat = vi / bc2;
        double denom = sqrt(vhat) + eps;
        if (!isfinite(denom) || !(denom > 0.0)) denom = eps;
        double prev_p = isfinite(p[i]) ? p[i] : 0.0;
        double val = prev_p - lr * (mhat / denom + wd * prev_p);
        if (!isfinite(val)) val = prev_p;
        if (isfinite(limit) && fabs(val) > limit) {
            val = val > 0.0 ? limit : -limit;
        }
        p[i] = val;
    }
    return kFlexOk;
}

int wubu_mtp_adam_step(WuBuMtp *m, double lr, double beta1, double beta2,
                       double eps, double weight_decay) {
    if (!m || !m->g_embed || !m->g_ctx_w || !m->g_w_head || !m->g_b_head) {
        return kFlexErrArgs;
    }
    if (!m->adam_m || !m->adam_v) return kFlexErrArgs;
    if (!mtp_dims_valid(&m->cfg)) return kFlexErrArgs;
    if (!isfinite(lr)) return kFlexErrNonFinite;
    if (lr < 0.0) lr = 0.0;
    if (!isfinite(beta1) || beta1 < 0.0) beta1 = 0.0;
    if (!isfinite(beta2) || beta2 < 0.0) beta2 = 0.0;
    if (beta1 >= 0.999999) beta1 = 0.999999;
    if (beta2 >= 0.999999) beta2 = 0.999999;
    if (!isfinite(eps) || eps < DBL_EPSILON) eps = DBL_EPSILON;
    if (!isfinite(weight_decay) || weight_decay < 0.0) weight_decay = 0.0;
    if (weight_decay > 1.0) weight_decay = 1.0;
    size_t V = m->cfg.vocab_size;
    size_t d = m->cfg.d_model;
    size_t H = m->cfg.n_heads;
    size_t W = m->cfg.context_window;
    size_t n_embed = V * d;
    size_t n_ctx = W * d;
    size_t n_w = H * V * d;
    size_t n_b = H * V;
    m->adam_t += 1;
    double bc1 = 1.0 - pow(beta1, (double)m->adam_t);
    double bc2 = 1.0 - pow(beta2, (double)m->adam_t);
    if (!(bc1 > DBL_EPSILON)) bc1 = 1.0;
    if (!(bc2 > DBL_EPSILON)) bc2 = 1.0;
    double limit = mtp_param_limit(&m->cfg);
    double *mm = m->adam_m;
    double *vv = m->adam_v;
    int rc = adam_update_array(m->embed, m->g_embed, mm, vv, n_embed,
                               lr, beta1, beta2, eps, weight_decay, bc1, bc2,
                               limit);
    mm += n_embed; vv += n_embed;
    if (rc == kFlexOk) {
        rc = adam_update_array(m->ctx_w, m->g_ctx_w, mm, vv, n_ctx,
                               lr, beta1, beta2, eps, weight_decay, bc1, bc2,
                               limit);
    }
    mm += n_ctx; vv += n_ctx;
    if (rc == kFlexOk) {
        rc = adam_update_array(m->w_head, m->g_w_head, mm, vv, n_w,
                               lr, beta1, beta2, eps, weight_decay, bc1, bc2,
                               limit);
    }
    mm += n_w; vv += n_w;
    if (rc == kFlexOk) {
        rc = adam_update_array(m->b_head, m->g_b_head, mm, vv, n_b,
                               lr, beta1, beta2, eps, weight_decay, bc1, bc2,
                               limit);
    }
    if (rc != kFlexOk) return rc;
    if (!mtp_params_finite(m)) return kFlexErrNumeric;
    return wubu_mtp_zero_grad(m);
}

/* ==========================================================================
 * GRPO RL: verifiable reward oracle
 * ========================================================================== */

void wubu_reward_default_cfg(WuBuRewardCfg *cfg) {
    if (!cfg) return;
    cfg->n_values = 8;
    cfg->w_arithmetic = 0.7;
    cfg->w_format = 0.2;
    cfg->w_logic = 0.1;
}

uint32_t wubu_reward_reference_value(const WuBuRlPrompt *prompt, size_t n_values) {
    if (!prompt || n_values == 0) return 0;
    uint64_t l = (uint64_t)prompt->left % (uint64_t)n_values;
    uint64_t r = (uint64_t)prompt->right % (uint64_t)n_values;
    uint64_t v = 0;
    switch (prompt->op) {
        case WUBU_REWARD_OP_ADD: v = (l + r) % (uint64_t)n_values; break;
        case WUBU_REWARD_OP_SUB: v = (l + (uint64_t)n_values - r) % (uint64_t)n_values; break;
        case WUBU_REWARD_OP_MUL: v = (l * r) % (uint64_t)n_values; break;
        default: v = 0; break;
    }
    return (uint32_t)v;
}

int wubu_reward_oracle(const WuBuRewardCfg *cfg, const WuBuRlPrompt *prompt,
                       size_t action, WuBuRewardBreakdown *out) {
    if (!cfg || !prompt || !out || cfg->n_values == 0) return -1;
    size_t A = 2 * cfg->n_values;
    if (action >= A) return -1;
    double wsum = cfg->w_arithmetic + cfg->w_format + cfg->w_logic;
    if (!(wsum > 0.0)) return -1;
    size_t value = action % cfg->n_values;
    int formatted = action >= cfg->n_values;
    uint32_t ref = wubu_reward_reference_value(prompt, cfg->n_values);
    double arithmetic = (value == (size_t)ref) ? 1.0 : 0.0;
    double format = formatted ? 1.0 : 0.0;
    double logic = ((value & 1u) == ((size_t)ref & 1u)) ? 1.0 : 0.0;
    out->arithmetic = arithmetic;
    out->format = format;
    out->logic = logic;
    out->total = (cfg->w_arithmetic * arithmetic +
                  cfg->w_format * format +
                  cfg->w_logic * logic) / wsum;
    return 0;
}

/* ==========================================================================
 * GRPO RL: policy, grouping, PPO clip, KL, multi-stage updates
 * ========================================================================== */

size_t wubu_grpo_prompt_feature_count(size_t n_values) {
    (void)n_values;
    return 6;
}

int wubu_grpo_prompt_features(const WuBuRlPrompt *prompt, size_t n_values,
                              double *out) {
    if (!prompt || !out || n_values == 0) return -1;
    memset(out, 0, 6 * sizeof(double));
    double denom = (n_values > 1) ? (double)(n_values - 1) : 1.0;
    size_t l = (size_t)prompt->left % n_values;
    size_t r = (size_t)prompt->right % n_values;
    out[0] = (double)l / denom;
    out[1] = (double)r / denom;
    size_t op = (size_t)prompt->op;
    if (op > 2) op = 2;
    out[2 + op] = 1.0;
    out[5] = 1.0;
    return 0;
}

void wubu_grpo_policy_default_cfg(WuBuGrpoPolicyCfg *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->n_prompts = 24;
    cfg->n_values = 8;
    cfg->d_state = 16;
    cfg->c = 0.25;
    cfg->ball_radius_sq = 0.72;
    cfg->logit_scale = 4.0;
    cfg->init_std = 0.05;
    cfg->n_features = 0;
}

int wubu_grpo_policy_init(WuBuGrpoPolicy *p, const WuBuGrpoPolicyCfg *cfg,
                          uint64_t seed) {
    if (!p || !cfg || cfg->n_prompts == 0 || cfg->n_values == 0 ||
        cfg->d_state == 0 || !isfinite(cfg->c) || !(cfg->c > 0.0) ||
        !isfinite(cfg->ball_radius_sq) || !(cfg->ball_radius_sq > 0.0)) {
        return kFlexErrArgs;
    }
    if (!isfinite(cfg->logit_scale) || !isfinite(cfg->init_std) ||
        cfg->init_std < 0.0) {
        return kFlexErrNonFinite;
    }
    if (cfg->n_values > SIZE_MAX / 2) return kFlexErrArgs;
    if (cfg->n_prompts > SIZE_MAX / cfg->d_state) return kFlexErrArgs;
    memset(p, 0, sizeof(*p));
    p->cfg = *cfg;
    p->n_actions = 2 * cfg->n_values;
    p->state = (double *)calloc(cfg->n_prompts * cfg->d_state, sizeof(double));
    p->action = (double *)calloc(p->n_actions * cfg->d_state, sizeof(double));
    if (cfg->n_features > 0) {
        p->feature_w = (double *)calloc(p->n_actions * cfg->n_features,
                                        sizeof(double));
    }
    if (!p->state || !p->action || (cfg->n_features > 0 && !p->feature_w)) {
        wubu_grpo_policy_destroy(p);
        return kFlexErrAlloc;
    }
    p->rng = seed ? seed : 0x9E3779B97F4A7C15ULL;
    for (size_t i = 0; i < cfg->n_prompts * cfg->d_state; ++i) {
        p->state[i] = cfg->init_std * wubu_flex_gaussian(&p->rng);
    }
    for (size_t i = 0; i < p->n_actions * cfg->d_state; ++i) {
        p->action[i] = cfg->init_std * wubu_flex_gaussian(&p->rng);
    }
    if (p->feature_w) {
        size_t nf = p->n_actions * cfg->n_features;
        for (size_t i = 0; i < nf; ++i) {
            p->feature_w[i] = cfg->init_std * wubu_flex_gaussian(&p->rng);
        }
    }
    for (size_t q = 0; q < cfg->n_prompts; ++q) {
        wubu_flex_ball_project(cfg->c, p->state + q * cfg->d_state,
                               cfg->d_state, cfg->ball_radius_sq);
    }
    for (size_t a = 0; a < p->n_actions; ++a) {
        wubu_flex_ball_project(cfg->c, p->action + a * cfg->d_state,
                               cfg->d_state, cfg->ball_radius_sq);
    }
    return kFlexOk;
}

void wubu_grpo_policy_destroy(WuBuGrpoPolicy *p) {
    if (!p) return;
    free(p->state);
    free(p->action);
    free(p->feature_w);
    memset(p, 0, sizeof(*p));
}

static int grpo_feature_probs(const WuBuGrpoPolicy *p, const double *f,
                              double *logits, double *probs) {
    if (!p || !f || !logits || !probs) return kFlexErrArgs;
    size_t A = p->n_actions;
    size_t F = p->cfg.n_features;
    if (!p->feature_w || F == 0 || A == 0) return kFlexErrArgs;
    if (!wubu_flex_all_finite(f, F)) return kFlexErrNonFinite;
    for (size_t a = 0; a < A; ++a) {
        double z = p->cfg.logit_scale
                 * wubu_flex_dot(p->feature_w + a * F, f, F);
        if (!isfinite(z)) return kFlexErrNonFinite;
        logits[a] = z;
    }
    return softmax_stable(logits, A, probs);
}

static int grpo_state_probs(const WuBuGrpoPolicy *p, const double *s,
                            double *logits, double *probs) {
    if (!p || !s || !logits || !probs || !p->action) return kFlexErrArgs;
    size_t A = p->n_actions;
    size_t d = p->cfg.d_state;
    if (A == 0 || d == 0) return kFlexErrArgs;
    if (!wubu_flex_all_finite(s, d)) return kFlexErrNonFinite;
    for (size_t a = 0; a < A; ++a) {
        double z = p->cfg.logit_scale * wubu_flex_dot(s, p->action + a * d, d);
        if (!isfinite(z)) return kFlexErrNonFinite;
        logits[a] = z;
    }
    return softmax_stable(logits, A, probs);
}

static int grpo_logits_probs(const WuBuGrpoPolicy *p, size_t prompt,
                             double *logits, double *probs) {
    size_t d = p->cfg.d_state;
    return grpo_state_probs(p, p->state + prompt * d, logits, probs);
}

static int grpo_prompt_probs(const WuBuGrpoPolicy *p, const WuBuRlPrompt *prompts,
                             size_t q, double *feat_buf, double *logits,
                             double *probs) {
    if (p->cfg.n_features > 0) {
        if (wubu_grpo_prompt_features(&prompts[q], p->cfg.n_values, feat_buf) != 0) {
            return kFlexErrArgs;
        }
        return grpo_feature_probs(p, feat_buf, logits, probs);
    }
    return grpo_logits_probs(p, q, logits, probs);
}

int wubu_grpo_policy_logits(const WuBuGrpoPolicy *p, size_t prompt, double *logits) {
    if (!p || !logits || !p->state || !p->action ||
        prompt >= p->cfg.n_prompts || p->n_actions == 0) {
        return kFlexErrArgs;
    }
    size_t A = p->n_actions;
    size_t d = p->cfg.d_state;
    const double *s = p->state + prompt * d;
    if (!wubu_flex_all_finite(s, d)) return kFlexErrNonFinite;
    for (size_t a = 0; a < A; ++a) {
        double z = p->cfg.logit_scale * wubu_flex_dot(s, p->action + a * d, d);
        if (!isfinite(z)) return kFlexErrNonFinite;
        logits[a] = z;
    }
    return kFlexOk;
}

int wubu_grpo_policy_probs(const WuBuGrpoPolicy *p, size_t prompt, double *probs) {
    if (!p || !probs || !p->state || !p->action ||
        prompt >= p->cfg.n_prompts || p->n_actions == 0) {
        return kFlexErrArgs;
    }
    double *logits = (double *)calloc(p->n_actions, sizeof(double));
    if (!logits) return kFlexErrAlloc;
    int rc = grpo_logits_probs(p, prompt, logits, probs);
    free(logits);
    return rc;
}

double wubu_grpo_expected_reward(const WuBuGrpoPolicy *p,
                                 const WuBuRlPrompt *prompts, size_t n_prompts,
                                 const WuBuRewardCfg *reward_cfg) {
    if (!p || !prompts || !reward_cfg || n_prompts == 0) return -1.0;
    if (reward_cfg->n_values != p->cfg.n_values) return -1.0;
    if (p->cfg.n_features == 0 && n_prompts != p->cfg.n_prompts) return -1.0;
    size_t F = p->cfg.n_features;
    double *probs = (double *)calloc(p->n_actions, sizeof(double));
    double *logits = (double *)calloc(p->n_actions, sizeof(double));
    double *feat = (F > 0) ? (double *)calloc(F, sizeof(double)) : NULL;
    if (!probs || !logits || (F > 0 && !feat)) {
        free(probs); free(logits); free(feat);
        return -1.0;
    }
    double sum = 0.0;
    for (size_t q = 0; q < n_prompts; ++q) {
        int prc;
        if (F > 0) {
            if (wubu_grpo_prompt_features(&prompts[q], p->cfg.n_values, feat) != 0) {
                free(probs); free(logits); free(feat);
                return -1.0;
            }
            prc = grpo_feature_probs(p, feat, logits, probs);
        } else {
            prc = wubu_grpo_policy_probs(p, q, probs);
        }
        if (prc != 0) {
            free(probs); free(logits); free(feat);
            return -1.0;
        }
        double er = 0.0;
        for (size_t a = 0; a < p->n_actions; ++a) {
            WuBuRewardBreakdown bd;
            if (wubu_reward_oracle(reward_cfg, &prompts[q], a, &bd) != 0) {
                free(probs); free(logits); free(feat);
                return -1.0;
            }
            er += probs[a] * bd.total;
        }
        sum += er;
    }
    free(probs);
    free(logits);
    free(feat);
    return sum / (double)n_prompts;
}

double wubu_grpo_policy_max_bn2(const WuBuGrpoPolicy *p) {
    if (!p || !p->state) return -1.0;
    double a = wubu_flex_max_norm_sq(p->state, p->cfg.n_prompts, p->cfg.d_state);
    double b = wubu_flex_max_norm_sq(p->action, p->n_actions, p->cfg.d_state);
    return a > b ? a : b;
}

int wubu_grpo_policy_all_finite(const WuBuGrpoPolicy *p) {
    if (!p || !p->state || !p->action) return 0;
    int ok = wubu_flex_all_finite(p->state, p->cfg.n_prompts * p->cfg.d_state) &&
             wubu_flex_all_finite(p->action, p->n_actions * p->cfg.d_state);
    if (ok && p->feature_w && p->cfg.n_features > 0) {
        ok = wubu_flex_all_finite(p->feature_w,
                                  p->n_actions * p->cfg.n_features);
    }
    return ok;
}

double wubu_ppo_clipped_surrogate(double ratio, double advantage, double clip_eps) {
    double lo = 1.0 - clip_eps;
    double hi = 1.0 + clip_eps;
    double clipped = flex_clamp(ratio, lo, hi);
    double a = ratio * advantage;
    double b = clipped * advantage;
    return a < b ? a : b;
}

int wubu_grpo_kl_divergence(const double *p, const double *p_ref, size_t n,
                            double *out_kl) {
    if (!p || !p_ref || !out_kl || n == 0) return kFlexErrArgs;
    *out_kl = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (!isfinite(p[i]) || !isfinite(p_ref[i])) return kFlexErrNonFinite;
    }
    double eps_floor = DBL_EPSILON;
    double kl = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double pi = p[i];
        if (pi <= 0.0) continue;
        double log_pi = log(pi > eps_floor ? pi : eps_floor);
        double pr = p_ref[i] > eps_floor ? p_ref[i] : eps_floor;
        double term = pi * (log_pi - log(pr));
        if (!isfinite(term)) return kFlexErrNumeric;
        kl += term;
    }
    double cap = (double)n * 1024.0;
    if (!isfinite(cap)) cap = DBL_MAX / 8.0;
    if (!isfinite(kl) || kl > cap) kl = cap;
    if (kl < 0.0) kl = 0.0;
    *out_kl = kl;
    return kFlexOk;
}

static double grpo_reward_clamp(double r) {
    if (isfinite(r)) return r;
    if (isnan(r)) return 0.0;
    return r > 0.0 ? DBL_MAX / 16.0 : -DBL_MAX / 16.0;
}

/* Group-relative advantages. eps >= 0 selects the classic per-group
 * normalized estimator; eps < 0 selects the mean-only Dr. GRPO estimator
 * (|eps| is the epsilon floor). Both are scale-invariant, clamp non-finite
 * rewards, and use overflow-safe mean/variance accumulation. */
int wubu_grpo_group_advantages(const double *rewards, size_t n, double eps,
                               double *out_adv) {
    if (!rewards || !out_adv || n == 0) return kFlexErrArgs;
    double abs_eps = fabs(eps);
    if (!isfinite(abs_eps)) abs_eps = 0.0;
    double eps_floor = abs_eps > DBL_EPSILON ? abs_eps : DBL_EPSILON;
    int mean_only = (eps < 0.0);
    if (n == 1) {
        out_adv[0] = 0.0;
        return kFlexOk;
    }
    double rmax = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double ar = fabs(grpo_reward_clamp(rewards[i]));
        if (ar > rmax) rmax = ar;
    }
    double mean = 0.0;
    if (rmax > 0.0) {
        double sum = 0.0;
        for (size_t i = 0; i < n; ++i) {
            sum += grpo_reward_clamp(rewards[i]) / rmax;
        }
        mean = (sum / (double)n) * rmax;
        if (!isfinite(mean)) mean = 0.0;
    }
    if (mean_only) {
        for (size_t i = 0; i < n; ++i) {
            double r = grpo_reward_clamp(rewards[i]);
            double d = r - mean;
            if (!isfinite(d)) d = r > mean ? rmax : -rmax;
            out_adv[i] = isfinite(d) ? d : 0.0;
        }
        return kFlexOk;
    }
    double var = 0.0;
    if (rmax > 0.0) {
        double inv_r = 1.0 / rmax;
        double mean_scaled = mean * inv_r;
        for (size_t i = 0; i < n; ++i) {
            double q = grpo_reward_clamp(rewards[i]) * inv_r;
            double d = q - mean_scaled;
            var += d * d;
        }
        var /= (double)n;
    }
    if (!isfinite(var) || var < 0.0) var = 0.0;
    double sd = sqrt(var) * rmax;
    if (!isfinite(sd)) sd = DBL_MAX / 32.0;
    double denom = sd + eps_floor;
    if (!isfinite(denom) || !(denom > 0.0)) denom = eps_floor;
    for (size_t i = 0; i < n; ++i) {
        double r = grpo_reward_clamp(rewards[i]);
        double d = r - mean;
        if (!isfinite(d)) d = r > mean ? DBL_MAX / 16.0 : -DBL_MAX / 16.0;
        double adv = d / denom;
        if (!isfinite(adv)) adv = d > 0.0 ? 1.0 : (d < 0.0 ? -1.0 : 0.0);
        out_adv[i] = adv;
    }
    return kFlexOk;
}

/* Config-derived norm clamp for the unconstrained feature-matrix parameters.
 * Sized so it only prevents overflow at extreme scales and never impedes
 * normal optimisation. */
static double grpo_feature_limit_sq(const WuBuGrpoPolicyCfg *cfg) {
    double nf = cfg->n_features > 0 ? (double)cfg->n_features : 1.0;
    double dims = 2.0 * (double)cfg->n_values * nf;
    if (!isfinite(dims) || dims < 1.0) dims = 1.0;
    double limit = DBL_MAX / (16.0 * (1.0 + dims));
    if (!isfinite(limit) || !(limit > 0.0)) limit = DBL_MAX / 64.0;
    return limit;
}

void wubu_grpo_stage_default_cfg(WuBuGrpoStageCfg *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->group_size = 16;
    cfg->ppo_epochs = 2;
    cfg->clip_eps = 0.2;
    cfg->kl_coef = 0.01;
    cfg->lr = 0.5;
    cfg->advantage_eps = 1e-8;
    cfg->grad_clip = 10.0;
    cfg->max_norm_sq = 0.72;
}

/* Project both policy tables into the ball, apply conformal recovery to any
 * vector that saturated, and bound the feature matrix. Returns the number of
 * parameter vectors that hit the boundary during this projection. */
static size_t grpo_project_policy(WuBuGrpoPolicy *p, double max_norm_sq) {
    if (!p) return 0;
    size_t saturated = 0;
    double limit = max_norm_sq;
    if (!isfinite(limit) || limit < 0.0) {
        limit = (isfinite(p->cfg.ball_radius_sq) && p->cfg.ball_radius_sq > 0.0)
              ? p->cfg.ball_radius_sq : 0.0;
    }
    for (size_t q = 0; q < p->cfg.n_prompts; ++q) {
        double *s = p->state + q * p->cfg.d_state;
        int sat = 0;
        flex_ball_project_status(p->cfg.c, s, p->cfg.d_state, limit, &sat);
        if (sat) {
            saturated++;
            double nu = flex_conformal_scale(p->cfg.c, s, p->cfg.d_state);
            for (size_t j = 0; j < p->cfg.d_state; ++j) s[j] *= nu;
        }
    }
    for (size_t a = 0; a < p->n_actions; ++a) {
        double *s = p->action + a * p->cfg.d_state;
        int sat = 0;
        flex_ball_project_status(p->cfg.c, s, p->cfg.d_state, limit, &sat);
        if (sat) {
            saturated++;
            double nu = flex_conformal_scale(p->cfg.c, s, p->cfg.d_state);
            for (size_t j = 0; j < p->cfg.d_state; ++j) s[j] *= nu;
        }
    }
    if (p->feature_w && p->cfg.n_features > 0) {
        size_t nf = p->n_actions * p->cfg.n_features;
        for (size_t i = 0; i < nf; ++i) {
            if (!isfinite(p->feature_w[i])) p->feature_w[i] = 0.0;
        }
        flex_clamp_norm_sq(p->feature_w, nf, grpo_feature_limit_sq(&p->cfg));
    }
    return saturated;
}

/* Sample one action from a categorical distribution using the policy RNG. */
static size_t grpo_sample_action(uint64_t *rng, const double *probs, size_t n) {
    double u = wubu_flex_uniform01(rng);
    double acc = 0.0;
    for (size_t i = 0; i + 1 < n; ++i) {
        acc += probs[i];
        if (u < acc) return i;
    }
    return n - 1;
}

int wubu_grpo_update(WuBuGrpoPolicy *policy,
                     const WuBuRlPrompt *prompts, size_t n_prompts,
                     const WuBuRewardCfg *reward_cfg,
                     const WuBuGrpoStageCfg *stage_cfg,
                     const double *ref_state, const double *ref_action,
                     WuBuGrpoStats *stats) {
    if (!policy || !prompts || !reward_cfg || !stage_cfg) return kFlexErrArgs;
    if (n_prompts != policy->cfg.n_prompts || n_prompts == 0) return kFlexErrArgs;
    if (reward_cfg->n_values != policy->cfg.n_values) return kFlexErrArgs;
    if (!wubu_grpo_policy_all_finite(policy)) return kFlexErrNonFinite;
    if (!isfinite(stage_cfg->lr) || !isfinite(stage_cfg->kl_coef) ||
        !isfinite(stage_cfg->clip_eps) || !isfinite(stage_cfg->grad_clip) ||
        !isfinite(stage_cfg->max_norm_sq)) {
        return kFlexErrNonFinite;
    }
    size_t G = stage_cfg->group_size;
    if (G == 0) return kFlexErrArgs;
    size_t P = n_prompts;
    size_t A = policy->n_actions;
    size_t d = policy->cfg.d_state;
    size_t F = policy->cfg.n_features;
    size_t epochs = stage_cfg->ppo_epochs > 0 ? stage_cfg->ppo_epochs : 1;
    int use_ref = (ref_state && ref_action) ? 1 : 0;
    if ((ref_state == NULL) != (ref_action == NULL)) return kFlexErrArgs;
    double kl_coef = stage_cfg->kl_coef < 0.0 ? 0.0 : stage_cfg->kl_coef;
    double clip_eps = flex_clamp(stage_cfg->clip_eps, 0.0, 1.0);
    double grad_clip = stage_cfg->grad_clip > 0.0 ? stage_cfg->grad_clip : 0.0;
    double max_norm = stage_cfg->max_norm_sq > 0.0 ? stage_cfg->max_norm_sq
                                                  : policy->cfg.ball_radius_sq;

    int rc = kFlexErrNumeric;
    double *probs = NULL, *logits = NULL, *logp = NULL;
    double *dlogits = NULL, *dstate = NULL, *daction = NULL;
    double *dfeature = NULL, *feat_buf = NULL;
    double *logp_ref = NULL;
    size_t *sampled = NULL;
    double *rewards = NULL, *adv = NULL, *old_logp = NULL, *token_mask = NULL;
    double *self_state = NULL, *self_action = NULL, *self_feature = NULL;
    const double *rstate = ref_state;
    const double *raction = ref_action;
    const double *rfeature = NULL;

    probs    = (double *)calloc(A, sizeof(double));
    logits   = (double *)calloc(A, sizeof(double));
    logp     = (double *)calloc(A, sizeof(double));
    dlogits  = (double *)calloc(A, sizeof(double));
    dstate   = (double *)calloc(P * d, sizeof(double));
    daction  = (double *)calloc(A * d, sizeof(double));
    if (F > 0) {
        dfeature = (double *)calloc(A * F, sizeof(double));
        feat_buf = (double *)calloc(F, sizeof(double));
    }
    sampled    = (size_t *)calloc(P * G, sizeof(size_t));
    rewards    = (double *)calloc(P * G, sizeof(double));
    adv        = (double *)calloc(P * G, sizeof(double));
    old_logp   = (double *)calloc(P * G, sizeof(double));
    token_mask = (double *)calloc(P * G, sizeof(double));
    if (!probs || !logits || !logp || !dlogits || !dstate || !daction ||
        (F > 0 && (!dfeature || !feat_buf)) ||
        !sampled || !rewards || !adv || !old_logp || !token_mask) {
        goto cleanup;
    }
    for (size_t i = 0; i < P * G; ++i) token_mask[i] = 1.0;

    /* Reference-policy snapshot for the KL penalty: use the caller-provided
     * frozen pair, or take an internal snapshot when no reference is given
     * but a KL coefficient is active (prevents stale-probability KL). */
    if (!use_ref && kl_coef > 0.0) {
        if (F > 0 && policy->feature_w) {
            self_feature = (double *)calloc(A * F, sizeof(double));
            if (!self_feature) goto cleanup;
            memcpy(self_feature, policy->feature_w, A * F * sizeof(double));
            rfeature = self_feature;
            use_ref = 1;
        } else if (F == 0) {
            self_state = (double *)calloc(P * d, sizeof(double));
            self_action = (double *)calloc(A * d, sizeof(double));
            if (!self_state || !self_action) goto cleanup;
            memcpy(self_state, policy->state, P * d * sizeof(double));
            memcpy(self_action, policy->action, A * d * sizeof(double));
            rstate = self_state;
            raction = self_action;
            use_ref = 1;
        }
    }
    if (use_ref) {
        logp_ref = (double *)calloc(P * A, sizeof(double));
        if (!logp_ref) goto cleanup;
    }

    /* Reference log-probabilities (frozen policy for the KL penalty). */
    if (use_ref) {
        for (size_t q = 0; q < P; ++q) {
            if (F > 0 && rfeature) {
                if (wubu_grpo_prompt_features(&prompts[q], policy->cfg.n_values,
                                              feat_buf) != kFlexOk) {
                    goto cleanup;
                }
                for (size_t a = 0; a < A; ++a) {
                    logits[a] = policy->cfg.logit_scale
                              * wubu_flex_dot(rfeature + a * F, feat_buf, F);
                }
            } else {
                const double *s = rstate + q * d;
                for (size_t a = 0; a < A; ++a) {
                    logits[a] = policy->cfg.logit_scale
                              * wubu_flex_dot(s, raction + a * d, d);
                }
            }
            if (softmax_stable(logits, A, probs) != 0) goto cleanup;
            for (size_t a = 0; a < A; ++a) {
                logp_ref[q * A + a] = log(probs[a] > 1e-300 ? probs[a] : 1e-300);
            }
        }
    }

    /* Sampling phase: batched group rollouts + group-relative advantages. */
    double reward_sum = 0.0;
    for (size_t q = 0; q < P; ++q) {
        if (grpo_prompt_probs(policy, prompts, q, feat_buf, logits, probs) != kFlexOk) {
            goto cleanup;
        }
        for (size_t a = 0; a < A; ++a) {
            logp[a] = log(probs[a] > 1e-300 ? probs[a] : 1e-300);
        }
        for (size_t i = 0; i < G; ++i) {
            size_t a = grpo_sample_action(&policy->rng, probs, A);
            sampled[q * G + i] = a;
            old_logp[q * G + i] = logp[a];
            WuBuRewardBreakdown bd;
            if (wubu_reward_oracle(reward_cfg, &prompts[q], a, &bd) != 0) goto cleanup;
            double rv = grpo_reward_clamp(bd.total);
            rewards[q * G + i] = rv;
            reward_sum += rv;
        }
        if (wubu_grpo_group_advantages(rewards + q * G, G,
                                       stage_cfg->advantage_eps,
                                       adv + q * G) != kFlexOk) {
            goto cleanup;
        }
    }

    double stat_loss = 0.0, stat_kl = 0.0, stat_clip = 0.0, stat_entropy = 0.0;
    const double invP = 1.0 / (double)P;
    const double invG = 1.0 / (double)G;

    for (size_t ep = 0; ep < epochs; ++ep) {
        memset(dstate, 0, P * d * sizeof(double));
        memset(daction, 0, A * d * sizeof(double));
        if (dfeature) memset(dfeature, 0, A * F * sizeof(double));
        double ep_loss = 0.0;
        double ep_kl = 0.0;
        double ep_entropy = 0.0;
        size_t clip_count = 0;

        for (size_t q = 0; q < P; ++q) {
            if (grpo_prompt_probs(policy, prompts, q, feat_buf, logits, probs) != kFlexOk) {
                goto cleanup;
            }
            for (size_t a = 0; a < A; ++a) {
                logp[a] = log(probs[a] > 1e-300 ? probs[a] : 1e-300);
            }
            double entropy = 0.0;
            for (size_t a = 0; a < A; ++a) {
                if (probs[a] > 0.0) {
                    entropy -= probs[a] * log(probs[a] > 1e-300 ? probs[a] : 1e-300);
                }
                dlogits[a] = 0.0;
            }
            if (!isfinite(entropy)) entropy = 0.0;
            ep_entropy += entropy;

            double kl_q = 0.0;
            if (use_ref) {
                for (size_t a = 0; a < A; ++a) {
                    double g = logp[a] - logp_ref[q * A + a];
                    if (!isfinite(g)) g = 0.0;
                    if (g > 1024.0) g = 1024.0;
                    if (g < -1024.0) g = -1024.0;
                    kl_q += probs[a] * g;
                }
                double kl_cap = (double)A * 1024.0;
                if (!isfinite(kl_cap)) kl_cap = DBL_MAX / 8.0;
                if (!isfinite(kl_q) || kl_q > kl_cap) kl_q = kl_cap;
                if (kl_q < 0.0) kl_q = 0.0;
                for (size_t a = 0; a < A; ++a) {
                    double g = logp[a] - logp_ref[q * A + a];
                    if (!isfinite(g)) g = 0.0;
                    if (g > 1024.0) g = 1024.0;
                    if (g < -1024.0) g = -1024.0;
                    dlogits[a] = kl_coef * invP * probs[a] * (g - kl_q);
                }
            }
            ep_kl += kl_q;

            double prompt_surr = 0.0;
            for (size_t i = 0; i < G; ++i) {
                double mask = token_mask[q * G + i];
                if (!(mask > 0.0)) continue;
                size_t a = sampled[q * G + i];
                double advantage = adv[q * G + i];
                if (!isfinite(advantage)) advantage = 0.0;
                double ratio = exp(logp[a] - old_logp[q * G + i]);
                if (!isfinite(ratio)) ratio = 1.0;
                double clipped = flex_clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps);
                double surr = ratio * advantage < clipped * advantage
                            ? ratio * advantage : clipped * advantage;
                if (!isfinite(surr)) surr = 0.0;
                prompt_surr -= surr * invG * mask;
                int clip_active = (advantage >= 0.0)
                                ? (ratio > 1.0 + clip_eps)
                                : (ratio < 1.0 - clip_eps);
                if (clip_active) clip_count++;
                double dfdr = clip_active ? 0.0 : advantage;
                double coeff = -(dfdr * ratio) * invG * invP * mask;
                for (size_t m = 0; m < A; ++m) {
                    double indicator = (m == a) ? 1.0 : 0.0;
                    dlogits[m] += coeff * (indicator - probs[m]);
                }
            }
            ep_loss += prompt_surr + kl_coef * kl_q;

            if (F > 0) {
                for (size_t m = 0; m < A; ++m) {
                    double dz = policy->cfg.logit_scale * dlogits[m];
                    if (dz == 0.0) continue;
                    double *dw = dfeature + m * F;
                    for (size_t k = 0; k < F; ++k) dw[k] += dz * feat_buf[k];
                }
            } else {
                const double *s = policy->state + q * d;
                double *ds = dstate + q * d;
                for (size_t m = 0; m < A; ++m) {
                    double dz = dlogits[m];
                    if (dz == 0.0) continue;
                    const double *e = policy->action + m * d;
                    double *de = daction + m * d;
                    for (size_t j = 0; j < d; ++j) {
                        ds[j] += policy->cfg.logit_scale * dz * e[j];
                        de[j] += policy->cfg.logit_scale * dz * s[j];
                    }
                }
            }
        }
        ep_loss *= invP;
        ep_kl *= invP;
        ep_entropy *= invP;
        double ep_clip = (P * G > 0)
                       ? (double)clip_count / (double)(P * G) : 0.0;

        double gnorm_sq;
        if (F > 0) {
            gnorm_sq = wubu_flex_norm_sq(dfeature, A * F)
                     + wubu_flex_norm_sq(daction, A * d);
        } else {
            gnorm_sq = wubu_flex_norm_sq(dstate, P * d)
                     + wubu_flex_norm_sq(daction, A * d);
        }
        double gnorm = sqrt(gnorm_sq);
        double gscale = 1.0;
        if (!isfinite(gnorm)) {
            gscale = 0.0;
        } else if (grad_clip > 0.0 && gnorm > grad_clip) {
            gscale = grad_clip / gnorm;
        }
        double step = stage_cfg->lr * gscale;
        if (!isfinite(step)) step = 0.0;
        if (F > 0) {
            flex_apply_update(policy->feature_w, dfeature, A * F, step);
        } else {
            flex_apply_update(policy->state, dstate, P * d, step);
            flex_apply_update(policy->action, daction, A * d, step);
        }
        size_t saturated = grpo_project_policy(policy, max_norm);
        (void)saturated;

        stat_loss += ep_loss;
        stat_kl += ep_kl;
        stat_clip += ep_clip;
        stat_entropy += ep_entropy;
    }

    double invE = 1.0 / (double)epochs;
    if (stats) {
        stats->mean_reward = reward_sum / (double)(P * G);
        stats->mean_kl = stat_kl * invE;
        stats->clip_fraction = stat_clip * invE;
        stats->loss = stat_loss * invE;
        stats->max_bn2 = wubu_grpo_policy_max_bn2(policy);
        stats->finite = wubu_grpo_policy_all_finite(policy) &&
                        isfinite(stats->mean_reward) &&
                        isfinite(stats->mean_kl) &&
                        isfinite(stats->loss) &&
                        isfinite(stats->max_bn2) &&
                        isfinite(stat_entropy);
        stats->iterations = 1;
    }
    rc = kFlexOk;

cleanup:
    free(probs); free(logits); free(logp); free(dlogits);
    free(dstate); free(daction); free(dfeature); free(feat_buf); free(logp_ref);
    free(sampled); free(rewards); free(adv); free(old_logp); free(token_mask);
    free(self_state); free(self_action); free(self_feature);
    if (rc == kFlexOk && stats && !stats->finite) rc = kFlexErrNumeric;
    return rc;
}

int wubu_grpo_run_stage(WuBuGrpoPolicy *policy,
                        const WuBuRlPrompt *prompts, size_t n_prompts,
                        const WuBuRewardCfg *reward_cfg,
                        const WuBuGrpoStage *stage,
                        const double *ref_state, const double *ref_action,
                        WuBuGrpoStats *out_stats) {
    if (!policy || !prompts || !reward_cfg || !stage) return -1;
    if (stage->iterations == 0) return -1;
    double sum_reward = 0.0, sum_kl = 0.0, sum_loss = 0.0, sum_clip = 0.0;
    double max_bn2 = 0.0;
    int all_finite = 1;
    for (size_t it = 0; it < stage->iterations; ++it) {
        WuBuGrpoStats s;
        memset(&s, 0, sizeof(s));
        if (wubu_grpo_update(policy, prompts, n_prompts, reward_cfg,
                             &stage->stage, ref_state, ref_action, &s) != 0) {
            return -1;
        }
        sum_reward += s.mean_reward;
        sum_kl += s.mean_kl;
        sum_loss += s.loss;
        sum_clip += s.clip_fraction;
        if (s.max_bn2 > max_bn2) max_bn2 = s.max_bn2;
        if (!s.finite) all_finite = 0;
    }
    if (out_stats) {
        out_stats->mean_reward = sum_reward / (double)stage->iterations;
        out_stats->mean_kl = sum_kl / (double)stage->iterations;
        out_stats->clip_fraction = sum_clip / (double)stage->iterations;
        out_stats->loss = sum_loss / (double)stage->iterations;
        out_stats->max_bn2 = max_bn2;
        out_stats->finite = all_finite && wubu_grpo_policy_all_finite(policy);
        out_stats->iterations = stage->iterations;
    }
    return all_finite ? 0 : -1;
}

int wubu_grpo_cold_start(WuBuGrpoPolicy *policy,
                         const WuBuRlPrompt *prompts, const uint32_t *targets,
                         size_t n_prompts, double lr, size_t steps,
                         double max_norm_sq) {
    if (!policy || !targets || !prompts ||
        n_prompts != policy->cfg.n_prompts || steps == 0) {
        return kFlexErrArgs;
    }
    if (!isfinite(lr)) return kFlexErrNonFinite;
    if (!wubu_grpo_policy_all_finite(policy)) return kFlexErrNonFinite;
    if (!isfinite(max_norm_sq) || max_norm_sq < 0.0) {
        max_norm_sq = policy->cfg.ball_radius_sq;
    }
    size_t P = n_prompts;
    size_t A = policy->n_actions;
    size_t d = policy->cfg.d_state;
    size_t F = policy->cfg.n_features;
    double *probs = (double *)calloc(A, sizeof(double));
    double *logits = (double *)calloc(A, sizeof(double));
    double *dstate = (double *)calloc(P * d, sizeof(double));
    double *daction = (double *)calloc(A * d, sizeof(double));
    double *dfeature = (F > 0) ? (double *)calloc(A * F, sizeof(double)) : NULL;
    double *feat_buf = (F > 0) ? (double *)calloc(F, sizeof(double)) : NULL;
    if (!probs || !logits || !dstate || !daction ||
        (F > 0 && (!dfeature || !feat_buf))) {
        free(probs); free(logits); free(dstate); free(daction);
        free(dfeature); free(feat_buf);
        return kFlexErrAlloc;
    }
    int rc = kFlexOk;
    for (size_t step = 0; step < steps; ++step) {
        if (F > 0) memset(dfeature, 0, A * F * sizeof(double));
        memset(dstate, 0, P * d * sizeof(double));
        memset(daction, 0, A * d * sizeof(double));
        for (size_t q = 0; q < P; ++q) {
            if (targets[q] >= A) { rc = kFlexErrArgs; break; }
            if (grpo_prompt_probs(policy, prompts, q, feat_buf, logits, probs) != kFlexOk) {
                rc = kFlexErrNumeric;
                break;
            }
            double invP = 1.0 / (double)P;
            if (F > 0) {
                for (size_t m = 0; m < A; ++m) {
                    double dz = policy->cfg.logit_scale
                              * (probs[m] - (m == (size_t)targets[q] ? 1.0 : 0.0))
                              * invP;
                    if (dz == 0.0) continue;
                    double *dw = dfeature + m * F;
                    for (size_t k = 0; k < F; ++k) dw[k] += dz * feat_buf[k];
                }
            } else {
                double *ds = dstate + q * d;
                const double *s = policy->state + q * d;
                for (size_t m = 0; m < A; ++m) {
                    double dz = (probs[m] - (m == (size_t)targets[q] ? 1.0 : 0.0)) * invP;
                    const double *e = policy->action + m * d;
                    double *de = daction + m * d;
                    for (size_t j = 0; j < d; ++j) {
                        ds[j] += policy->cfg.logit_scale * dz * e[j];
                        de[j] += policy->cfg.logit_scale * dz * s[j];
                    }
                }
            }
        }
        if (rc != kFlexOk) break;
        if (F > 0) {
            flex_apply_update(policy->feature_w, dfeature, A * F, lr);
        } else {
            flex_apply_update(policy->state, dstate, P * d, lr);
            flex_apply_update(policy->action, daction, A * d, lr);
        }
        (void)grpo_project_policy(policy, max_norm_sq);
        if (!wubu_grpo_policy_all_finite(policy)) { rc = kFlexErrNumeric; break; }
    }
    free(probs); free(logits); free(dstate); free(daction);
    free(dfeature); free(feat_buf);
    return rc;
}

/* ==========================================================================
 * CanvasGPT: pages nested inside Poincare balls
 * ========================================================================== */

void wubu_canvas_default_cfg(WuBuCanvasCfg *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->grid_w = 8;
    cfg->grid_h = 8;
    cfg->cell_dim = 3;
    cfg->coord_dim = 4;
    cfg->max_pages = 64;
    cfg->max_depth = 8;
    cfg->max_children = 8;
    cfg->c_root = 0.25;
    cfg->c_depth_decay = 0.75;
    cfg->ball_radius_sq = 0.72;
    cfg->coord_scale = 0.6;
    cfg->coord_harmonic_decay = 0.15;
    cfg->coord_freq = 1.7;
    cfg->attn_temperature = 0.5;
}

static int canvas_dims_valid(const WuBuCanvasCfg *cfg) {
    if (!cfg) return 0;
    if (cfg->grid_w == 0 || cfg->grid_h == 0 || cfg->cell_dim == 0) return 0;
    if (cfg->coord_dim < 4 || (cfg->coord_dim % 2) != 0) return 0;
    if (cfg->max_pages == 0 || cfg->max_children == 0) return 0;
    if (!(cfg->c_root > 0.0) || !(cfg->c_depth_decay > 0.0)) return 0;
    if (!(cfg->ball_radius_sq > 0.0) || !(cfg->coord_scale > 0.0)) return 0;
    return 1;
}

int wubu_canvas_init(WuBuCanvas *cv, const WuBuCanvasCfg *cfg) {
    if (!cv || !canvas_dims_valid(cfg)) return -1;
    memset(cv, 0, sizeof(*cv));
    cv->cfg = *cfg;
    cv->pages = (WuBuCanvasPage *)calloc(cfg->max_pages, sizeof(WuBuCanvasPage));
    cv->children = (size_t *)calloc(cfg->max_pages * cfg->max_children, sizeof(size_t));
    cv->n_children = (size_t *)calloc(cfg->max_pages, sizeof(size_t));
    if (!cv->pages || !cv->children || !cv->n_children) {
        wubu_canvas_destroy(cv);
        return -1;
    }
    for (size_t i = 0; i < cfg->max_pages * cfg->max_children; ++i) {
        cv->children[i] = SIZE_MAX;
    }
    return 0;
}

void wubu_canvas_destroy(WuBuCanvas *cv) {
    if (!cv) return;
    if (cv->pages) {
        for (size_t i = 0; i < cv->n_pages; ++i) {
            free(cv->pages[i].cells);
            free(cv->pages[i].coords);
        }
    }
    free(cv->pages);
    free(cv->children);
    free(cv->n_children);
    memset(cv, 0, sizeof(*cv));
}

int wubu_canvas_coord_embed(const WuBuCanvas *cv, double c, double x, double y,
                            double *out_coord) {
    if (!cv || !out_coord || !(c > 0.0)) return -1;
    size_t cd = cv->cfg.coord_dim;
    double *tan = (double *)calloc(cd, sizeof(double));
    if (!tan) return -1;
    double scale = cv->cfg.coord_scale;
    tan[0] = scale * x;
    tan[1] = scale * y;
    double amp = 1.0;
    for (size_t k = 1; 2 * k + 1 < cd; ++k) {
        amp *= cv->cfg.coord_harmonic_decay;
        double freq = cv->cfg.coord_freq * (double)k;
        tan[2 * k]     = scale * amp * sin(freq * x);
        tan[2 * k + 1] = scale * amp * cos(freq * y);
    }
    wubu_flex_exp0(c, tan, out_coord, cd);
    wubu_flex_ball_project(c, out_coord, cd, cv->cfg.ball_radius_sq);
    free(tan);
    return 0;
}

int wubu_canvas_add_page(WuBuCanvas *cv, size_t parent, double anchor_x,
                         double anchor_y, size_t *out_id) {
    if (!cv || !out_id || !cv->pages) return -1;
    if (cv->n_pages >= cv->cfg.max_pages) return -1;
    size_t id = cv->n_pages;
    size_t depth;
    double c;
    if (id == 0) {
        if (parent != SIZE_MAX) return -1;
        depth = 0;
        c = cv->cfg.c_root;
        anchor_x = 0.0;
        anchor_y = 0.0;
    } else {
        if (parent >= id) return -1;
        if (cv->n_children[parent] >= cv->cfg.max_children) return -1;
        depth = cv->pages[parent].depth + 1;
        if (depth > cv->cfg.max_depth) return -1;
        c = cv->pages[parent].c * cv->cfg.c_depth_decay;
        if (!(c > 0.0)) return -1;
    }
    size_t n_cells = cv->cfg.grid_w * cv->cfg.grid_h;
    double *cells = (double *)calloc(n_cells * cv->cfg.cell_dim, sizeof(double));
    double *coords = (double *)calloc(n_cells * cv->cfg.coord_dim, sizeof(double));
    if (!cells || !coords) {
        free(cells);
        free(coords);
        return -1;
    }
    for (size_t y = 0; y < cv->cfg.grid_h; ++y) {
        for (size_t x = 0; x < cv->cfg.grid_w; ++x) {
            double ux = ((double)x + 0.5) / (double)cv->cfg.grid_w * 2.0 - 1.0;
            double uy = ((double)y + 0.5) / (double)cv->cfg.grid_h * 2.0 - 1.0;
            size_t idx = y * cv->cfg.grid_w + x;
            if (wubu_canvas_coord_embed(cv, c, ux, uy,
                                        coords + idx * cv->cfg.coord_dim) != 0) {
                free(cells);
                free(coords);
                return -1;
            }
        }
    }
    WuBuCanvasPage *pg = &cv->pages[id];
    memset(pg, 0, sizeof(*pg));
    pg->id = id;
    pg->parent = parent;
    pg->depth = depth;
    pg->grid_w = cv->cfg.grid_w;
    pg->grid_h = cv->cfg.grid_h;
    pg->cell_dim = cv->cfg.cell_dim;
    pg->coord_dim = cv->cfg.coord_dim;
    pg->c = c;
    pg->anchor_x = anchor_x;
    pg->anchor_y = anchor_y;
    pg->cells = cells;
    pg->coords = coords;
    if (parent != SIZE_MAX) {
        cv->children[parent * cv->cfg.max_children + cv->n_children[parent]] = id;
        cv->n_children[parent] += 1;
    }
    cv->n_pages = id + 1;
    *out_id = id;
    return 0;
}

int wubu_canvas_cursor_set(WuBuCanvas *cv, size_t page_id, size_t x, size_t y) {
    if (!cv || page_id >= cv->n_pages) return -1;
    if (x >= cv->cfg.grid_w || y >= cv->cfg.grid_h) return -1;
    cv->pages[page_id].cursor_x = x;
    cv->pages[page_id].cursor_y = y;
    return 0;
}

int wubu_canvas_patch_write(WuBuCanvas *cv, size_t page_id, size_t x, size_t y,
                            size_t w, size_t h, const double *data) {
    if (!cv || page_id >= cv->n_pages || !data) return -1;
    if (w == 0 || h == 0) return -1;
    if (x + w > cv->cfg.grid_w || y + h > cv->cfg.grid_h) return -1;
    WuBuCanvasPage *pg = &cv->pages[page_id];
    size_t cd = cv->cfg.cell_dim;
    for (size_t py = 0; py < h; ++py) {
        for (size_t px = 0; px < w; ++px) {
            size_t dst = ((y + py) * cv->cfg.grid_w + (x + px)) * cd;
            size_t src = (py * w + px) * cd;
            for (size_t k = 0; k < cd; ++k) pg->cells[dst + k] = data[src + k];
        }
    }
    pg->cursor_x = x;
    pg->cursor_y = y;
    return 0;
}

int wubu_canvas_patch_read(const WuBuCanvas *cv, size_t page_id, size_t x,
                           size_t y, size_t w, size_t h, double *out) {
    if (!cv || page_id >= cv->n_pages || !out) return -1;
    if (w == 0 || h == 0) return -1;
    if (x + w > cv->cfg.grid_w || y + h > cv->cfg.grid_h) return -1;
    const WuBuCanvasPage *pg = &cv->pages[page_id];
    size_t cd = cv->cfg.cell_dim;
    for (size_t py = 0; py < h; ++py) {
        for (size_t px = 0; px < w; ++px) {
            size_t src = ((y + py) * cv->cfg.grid_w + (x + px)) * cd;
            size_t dst = (py * w + px) * cd;
            for (size_t k = 0; k < cd; ++k) out[dst + k] = pg->cells[src + k];
        }
    }
    return 0;
}

int wubu_canvas_cursor_patch_write(WuBuCanvas *cv, size_t page_id, size_t w,
                                   size_t h, const double *data) {
    if (!cv || page_id >= cv->n_pages) return -1;
    return wubu_canvas_patch_write(cv, page_id, cv->pages[page_id].cursor_x,
                                   cv->pages[page_id].cursor_y, w, h, data);
}

int wubu_canvas_cursor_patch_read(const WuBuCanvas *cv, size_t page_id, size_t w,
                                  size_t h, double *out) {
    if (!cv || page_id >= cv->n_pages) return -1;
    return wubu_canvas_patch_read(cv, page_id, cv->pages[page_id].cursor_x,
                                  cv->pages[page_id].cursor_y, w, h, out);
}

int wubu_canvas_cell_write(WuBuCanvas *cv, size_t page_id, size_t x, size_t y,
                           const double *cell) {
    return wubu_canvas_patch_write(cv, page_id, x, y, 1, 1, cell);
}

int wubu_canvas_cell_read(const WuBuCanvas *cv, size_t page_id, size_t x,
                          size_t y, double *cell) {
    return wubu_canvas_patch_read(cv, page_id, x, y, 1, 1, cell);
}

int wubu_canvas_snapshot_take(const WuBuCanvas *cv, size_t page_id,
                              WuBuCanvasSnapshot *snap) {
    if (!cv || !snap || page_id >= cv->n_pages) return -1;
    memset(snap, 0, sizeof(*snap));
    const WuBuCanvasPage *pg = &cv->pages[page_id];
    size_t n_cells = cv->cfg.grid_w * cv->cfg.grid_h;
    size_t n_cell_vals = n_cells * cv->cfg.cell_dim;
    size_t n_coord_vals = n_cells * cv->cfg.coord_dim;
    snap->cells = (double *)calloc(n_cell_vals, sizeof(double));
    snap->coords = (double *)calloc(n_coord_vals, sizeof(double));
    if (!snap->cells || !snap->coords) {
        wubu_canvas_snapshot_destroy(snap);
        return -1;
    }
    memcpy(snap->cells, pg->cells, n_cell_vals * sizeof(double));
    memcpy(snap->coords, pg->coords, n_coord_vals * sizeof(double));
    snap->page_id = page_id;
    snap->grid_w = cv->cfg.grid_w;
    snap->grid_h = cv->cfg.grid_h;
    snap->cell_dim = cv->cfg.cell_dim;
    return 0;
}

void wubu_canvas_snapshot_destroy(WuBuCanvasSnapshot *snap) {
    if (!snap) return;
    free(snap->cells);
    free(snap->coords);
    memset(snap, 0, sizeof(*snap));
}

int wubu_canvas_snapshot_restore(WuBuCanvas *cv, const WuBuCanvasSnapshot *snap) {
    if (!cv || !snap || snap->page_id >= cv->n_pages) return -1;
    if (snap->grid_w != cv->cfg.grid_w || snap->grid_h != cv->cfg.grid_h ||
        snap->cell_dim != cv->cfg.cell_dim) {
        return -1;
    }
    WuBuCanvasPage *pg = &cv->pages[snap->page_id];
    size_t n_cells = cv->cfg.grid_w * cv->cfg.grid_h;
    memcpy(pg->cells, snap->cells, n_cells * cv->cfg.cell_dim * sizeof(double));
    memcpy(pg->coords, snap->coords, n_cells * cv->cfg.coord_dim * sizeof(double));
    return 0;
}

int wubu_canvas_diff(const WuBuCanvasSnapshot *snap, const WuBuCanvas *cv,
                     size_t page_id, double *out_cell_diff,
                     uint8_t *out_changed_mask) {
    if (!snap || !cv || page_id >= cv->n_pages || page_id != snap->page_id) return -1;
    const WuBuCanvasPage *pg = &cv->pages[page_id];
    size_t cd = cv->cfg.cell_dim;
    size_t n_cells = cv->cfg.grid_w * cv->cfg.grid_h;
    for (size_t c = 0; c < n_cells; ++c) {
        uint8_t changed = 0;
        for (size_t k = 0; k < cd; ++k) {
            size_t idx = c * cd + k;
            double d = pg->cells[idx] - snap->cells[idx];
            if (out_cell_diff) out_cell_diff[idx] = d;
            if (d != 0.0) changed = 1;
        }
        if (out_changed_mask) out_changed_mask[c] = changed;
    }
    return 0;
}

static size_t canvas_subtree_depth(const WuBuCanvas *cv, size_t id) {
    size_t best = cv->pages[id].depth;
    size_t nc = cv->n_children[id];
    for (size_t i = 0; i < nc; ++i) {
        size_t ch = cv->children[id * cv->cfg.max_children + i];
        size_t d = canvas_subtree_depth(cv, ch);
        if (d > best) best = d;
    }
    return best;
}

int wubu_canvas_retrieve(const WuBuCanvas *cv, const WuBuCanvasQuery *query,
                         size_t *out_page) {
    if (!cv || !query || !out_page || cv->n_pages == 0) return -1;
    if (query->depth > cv->cfg.max_depth) return -1;
    size_t cd = cv->cfg.coord_dim;
    double *qp = (double *)calloc(cd, sizeof(double));
    double *ap = (double *)calloc(cd, sizeof(double));
    if (!qp || !ap) {
        free(qp); free(ap);
        return -1;
    }
    size_t cur = 0;
    int rc = -1;
    while (cv->pages[cur].depth < query->depth) {
        size_t best_child = SIZE_MAX;
        double best_dist = 0.0;
        size_t nc = cv->n_children[cur];
        for (size_t i = 0; i < nc; ++i) {
            size_t ch = cv->children[cur * cv->cfg.max_children + i];
            if (canvas_subtree_depth(cv, ch) < query->depth) continue;
            const WuBuCanvasPage *child = &cv->pages[ch];
            if (wubu_canvas_coord_embed(cv, child->c, query->x, query->y, qp) != 0 ||
                wubu_canvas_coord_embed(cv, child->c, child->anchor_x,
                                        child->anchor_y, ap) != 0) {
                goto cleanup;
            }
            double dist = wubu_flex_poincare_dist(child->c, qp, ap, cd);
            if (best_child == SIZE_MAX || dist < best_dist) {
                best_dist = dist;
                best_child = ch;
            }
        }
        if (best_child == SIZE_MAX) goto cleanup;
        cur = best_child;
    }
    *out_page = cur;
    rc = 0;

cleanup:
    free(qp);
    free(ap);
    return rc;
}

int wubu_canvas_spatial_attention_fwd(const WuBuCanvasPage *page,
                                      const double *query_coord,
                                      double temperature, double *out_attended,
                                      double *out_weights) {
    if (!page || !query_coord || !out_attended || !(temperature > 0.0)) return -1;
    size_t n_cells = page->grid_w * page->grid_h;
    size_t cd = page->coord_dim;
    size_t vd = page->cell_dim;
    if (n_cells == 0 || cd == 0 || vd == 0) return -1;
    double *logits = (double *)calloc(n_cells, sizeof(double));
    double *weights = (double *)calloc(n_cells, sizeof(double));
    if (!logits || !weights) {
        free(logits); free(weights);
        return -1;
    }
    for (size_t j = 0; j < n_cells; ++j) {
        double dist = wubu_flex_poincare_dist(page->c, query_coord,
                                              page->coords + j * cd, cd);
        logits[j] = -dist / temperature;
    }
    if (softmax_stable(logits, n_cells, weights) != 0) {
        free(logits); free(weights);
        return -1;
    }
    for (size_t k = 0; k < vd; ++k) out_attended[k] = 0.0;
    for (size_t j = 0; j < n_cells; ++j) {
        for (size_t k = 0; k < vd; ++k) {
            out_attended[k] += weights[j] * page->cells[j * vd + k];
        }
    }
    if (out_weights) memcpy(out_weights, weights, n_cells * sizeof(double));
    free(logits);
    free(weights);
    return 0;
}

int wubu_canvas_spatial_attention_bwd(const WuBuCanvasPage *page,
                                      const double *query_coord,
                                      double temperature,
                                      const double *d_attended,
                                      double *d_query, double *d_cells) {
    if (!page || !query_coord || !d_attended || !d_query || !d_cells) return -1;
    if (!(temperature > 0.0)) return -1;
    size_t n_cells = page->grid_w * page->grid_h;
    size_t cd = page->coord_dim;
    size_t vd = page->cell_dim;
    if (n_cells == 0 || cd == 0 || vd == 0) return -1;
    double *logits = (double *)calloc(n_cells, sizeof(double));
    double *weights = (double *)calloc(n_cells, sizeof(double));
    double *dw = (double *)calloc(n_cells, sizeof(double));
    double *grad_u = (double *)calloc(cd, sizeof(double));
    if (!logits || !weights || !dw || !grad_u) {
        free(logits); free(weights); free(dw); free(grad_u);
        return -1;
    }
    for (size_t j = 0; j < n_cells; ++j) {
        double dist = wubu_flex_poincare_dist(page->c, query_coord,
                                              page->coords + j * cd, cd);
        logits[j] = -dist / temperature;
    }
    if (softmax_stable(logits, n_cells, weights) != 0) {
        free(logits); free(weights); free(dw); free(grad_u);
        return -1;
    }
    memset(d_cells, 0, n_cells * vd * sizeof(double));
    for (size_t j = 0; j < n_cells; ++j) {
        double dwj = 0.0;
        for (size_t k = 0; k < vd; ++k) {
            dwj += d_attended[k] * page->cells[j * vd + k];
            d_cells[j * vd + k] = weights[j] * d_attended[k];
        }
        dw[j] = dwj;
    }
    double wdw = 0.0;
    for (size_t j = 0; j < n_cells; ++j) wdw += weights[j] * dw[j];
    memset(d_query, 0, cd * sizeof(double));
    for (size_t j = 0; j < n_cells; ++j) {
        double dlogit = weights[j] * (dw[j] - wdw);
        poincare_dist_grad_u(page->c, query_coord,
                             page->coords + j * cd, cd, grad_u);
        double fac = -dlogit / temperature;
        for (size_t i = 0; i < cd; ++i) d_query[i] += fac * grad_u[i];
    }
    free(logits);
    free(weights);
    free(dw);
    free(grad_u);
    return 0;
}

double wubu_canvas_max_coord_bn2(const WuBuCanvas *cv, size_t page_id) {
    if (!cv || page_id >= cv->n_pages) return -1.0;
    size_t n_cells = cv->cfg.grid_w * cv->cfg.grid_h;
    return wubu_flex_max_norm_sq(cv->pages[page_id].coords, n_cells,
                                 cv->cfg.coord_dim);
}
