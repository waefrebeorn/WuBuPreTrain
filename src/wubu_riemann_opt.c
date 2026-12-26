#include "wubu_riemann_opt.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static const double k_pi = 3.14159265358979323846;

/* ======================================================================== */
/* Internal Poincare-ball geometry                                           */
/* ======================================================================== */

static double riem_norm2(const double *x, size_t d)
{
    double s = 0.0;
    for (size_t i = 0; i < d; i++) s += x[i] * x[i];
    return s;
}

static double riem_dot(const double *x, const double *y, size_t d)
{
    double s = 0.0;
    for (size_t i = 0; i < d; i++) s += x[i] * y[i];
    return s;
}

static double riem_tanh_over_u(double u)
{
    double u2 = u * u;
    if (u2 < 1e-6) return 1.0 - u2 / 3.0 + (2.0 / 15.0) * u2 * u2
                      - (17.0 / 315.0) * u2 * u2 * u2;
    return tanh(u) / u;
}

static double riem_atanh_over_u(double u)
{
    double u2 = u * u;
    if (u2 < 1e-6) return 1.0 + u2 / 3.0 + u2 * u2 / 5.0 + u2 * u2 * u2 / 7.0;
    return atanh(u) / u;
}

static double riem_acosh1p(double x)
{
    if (!(x > 0.0)) return 0.0;
    if (x < 1e-3) {
        double t = sqrt(2.0 * x);
        double c1 = x / 12.0;
        double c2 = x * x * (3.0 / 160.0);
        double c3 = x * x * x * (5.0 / 896.0);
        double c4 = x * x * x * x * (35.0 / 18432.0);
        return t * (1.0 - c1 + c2 - c3 + c4);
    }
    return acosh(1.0 + x);
}

double wubu_riem_conformal(double c, const double *x, size_t d)
{
    if (!x || d == 0u) return 2.0;
    double denom = 1.0 - c * riem_norm2(x, d);
    if (denom < 1e-12) denom = 1e-12;
    return 2.0 / denom;
}

void wubu_riem_project(double c, double *x, size_t d, double margin)
{
    if (!x || d == 0u) return;
    if (c <= 0.0) return;
    if (margin < 0.0) margin = 0.0;
    if (margin >= 1.0) margin = 0.999999;
    double n2 = riem_norm2(x, d);
    double limit = (1.0 - margin) / sqrt(c);
    double limit2 = limit * limit;
    if (n2 > limit2 && n2 > 0.0) {
        double s = limit / sqrt(n2);
        for (size_t i = 0; i < d; i++) x[i] *= s;
    }
}

static void riem_mobius_add(double c, const double *u, const double *v, double *out, size_t d)
{
    double uu = riem_norm2(u, d);
    double vv = riem_norm2(v, d);
    double uv = riem_dot(u, v, d);
    double A = 1.0 + 2.0 * c * uv + c * vv;
    double B = 1.0 - c * uu;
    double D = 1.0 + 2.0 * c * uv + c * c * uu * vv;
    if (D < 1e-12) D = 1e-12;
    double invD = 1.0 / D;
    double aD = A * invD;
    double bD = B * invD;
    for (size_t i = 0; i < d; i++) out[i] = aD * u[i] + bD * v[i];
}

static void riem_exp_zero(double c, const double *v, double *out, size_t d)
{
    if (c <= 0.0) {
        memcpy(out, v, d * sizeof(double));
        return;
    }
    double sc = sqrt(c);
    double nv = sqrt(riem_norm2(v, d));
    if (nv < 1e-15) {
        memset(out, 0, d * sizeof(double));
        return;
    }
    double factor = riem_tanh_over_u(sc * nv);
    for (size_t i = 0; i < d; i++) out[i] = factor * v[i];
}

static void riem_log_zero(double c, const double *y, double *out, size_t d)
{
    if (c <= 0.0) {
        memcpy(out, y, d * sizeof(double));
        return;
    }
    double sc = sqrt(c);
    double ny = sqrt(riem_norm2(y, d));
    if (ny < 1e-15) {
        memset(out, 0, d * sizeof(double));
        return;
    }
    double arg = sc * ny;
    if (arg >= 1.0 - 1e-12) arg = 1.0 - 1e-12;
    double factor = riem_atanh_over_u(arg);
    for (size_t i = 0; i < d; i++) out[i] = factor * y[i];
}

void wubu_riem_exp_map(double c, const double *x, const double *v, double *out, size_t d)
{
    if (!x || !v || !out || d == 0u) return;
    if (c <= 0.0) {
        for (size_t i = 0; i < d; i++) out[i] = x[i] + v[i];
        return;
    }
    double nv = sqrt(riem_norm2(v, d));
    if (nv < 1e-15) {
        memcpy(out, x, d * sizeof(double));
        return;
    }
    double sc = sqrt(c);
    double lam_x = wubu_riem_conformal(c, x, d);
    double u = 0.5 * sc * lam_x * nv;
    double coeff = (u < 1e-3) ? (0.5 * lam_x * riem_tanh_over_u(u))
                              : (tanh(u) / (sc * nv));
    double stack_second[256];
    double *second = (d <= 256u) ? stack_second : (double *)malloc(d * sizeof(double));
    if (!second) return;
    for (size_t i = 0; i < d; i++) second[i] = coeff * v[i];
    riem_mobius_add(c, x, second, out, d);
    if (second != stack_second) free(second);
}

void wubu_riem_log_map(double c, const double *x, const double *y, double *out, size_t d)
{
    if (!x || !y || !out || d == 0u) return;
    if (c <= 0.0) {
        for (size_t i = 0; i < d; i++) out[i] = y[i] - x[i];
        return;
    }
    double stack_nx[256], stack_u[256];
    double *neg_x = (d <= 256u) ? stack_nx : (double *)malloc(d * sizeof(double));
    double *u = (d <= 256u) ? stack_u : (double *)malloc(d * sizeof(double));
    if (!neg_x || !u) {
        if (neg_x != stack_nx) free(neg_x);
        if (u != stack_u) free(u);
        return;
    }
    for (size_t i = 0; i < d; i++) neg_x[i] = -x[i];
    riem_mobius_add(c, neg_x, y, u, d);
    double nu = sqrt(riem_norm2(u, d));
    double sc = sqrt(c);
    double lam_x = wubu_riem_conformal(c, x, d);
    double arg = sc * nu;
    if (arg >= 1.0 - 1e-12) arg = 1.0 - 1e-12;
    double coeff = (2.0 / lam_x) * riem_atanh_over_u(arg);
    for (size_t i = 0; i < d; i++) out[i] = coeff * u[i];
    if (neg_x != stack_nx) free(neg_x);
    if (u != stack_u) free(u);
}

static void riem_gyration(double c, const double *u, const double *v, const double *w,
                          double *out, size_t d)
{
    double uu = riem_norm2(u, d);
    double vv = riem_norm2(v, d);
    double uv = riem_dot(u, v, d);
    double uw = riem_dot(u, w, d);
    double vw = riem_dot(v, w, d);
    double c2 = c * c;
    double A = -c2 * uw * vv + c * vw + 2.0 * c2 * uv * vw;
    double B = -c2 * vw * uu - c * uw;
    double D = 1.0 + 2.0 * c * uv + c2 * uu * vv;
    if (D < 1e-12) D = 1e-12;
    double invD = 2.0 / D;
    for (size_t i = 0; i < d; i++) out[i] = w[i] + invD * (A * u[i] + B * v[i]);
}

void wubu_riem_parallel_transport(double c, const double *x, const double *y,
                                  const double *v, double *out, size_t d)
{
    if (!x || !y || !v || !out || d == 0u) return;
    if (c <= 0.0) {
        memcpy(out, v, d * sizeof(double));
        return;
    }
    double stack_nx[256], stack_gyr[256];
    double *neg_x = (d <= 256u) ? stack_nx : (double *)malloc(d * sizeof(double));
    double *gyr = (d <= 256u) ? stack_gyr : (double *)malloc(d * sizeof(double));
    if (!neg_x || !gyr) {
        if (neg_x != stack_nx) free(neg_x);
        if (gyr != stack_gyr) free(gyr);
        return;
    }
    for (size_t i = 0; i < d; i++) neg_x[i] = -x[i];
    riem_gyration(c, y, neg_x, v, gyr, d);
    double ratio = wubu_riem_conformal(c, x, d) / wubu_riem_conformal(c, y, d);
    for (size_t i = 0; i < d; i++) out[i] = ratio * gyr[i];
    if (neg_x != stack_nx) free(neg_x);
    if (gyr != stack_gyr) free(gyr);
}

double wubu_riem_distance(double c, const double *x, const double *y, size_t d)
{
    if (!x || !y || d == 0u) return 0.0;
    if (c <= 0.0) {
        double s = 0.0;
        for (size_t i = 0; i < d; i++) {
            double diff = x[i] - y[i];
            s += diff * diff;
        }
        return sqrt(s);
    }
    double xx = riem_norm2(x, d);
    double yy = riem_norm2(y, d);
    double dsq = 0.0;
    for (size_t i = 0; i < d; i++) {
        double diff = x[i] - y[i];
        dsq += diff * diff;
    }
    double d1 = 1.0 - c * xx;
    double d2 = 1.0 - c * yy;
    if (d1 < 1e-12) d1 = 1e-12;
    if (d2 < 1e-12) d2 = 1e-12;
    double delta = 2.0 * c * dsq / (d1 * d2);
    return (1.0 / sqrt(c)) * riem_acosh1p(delta);
}

double wubu_riem_tangent_norm(double c, const double *x, const double *v, size_t d)
{
    if (!x || !v || d == 0u) return 0.0;
    if (c <= 0.0) return sqrt(riem_norm2(v, d));
    return wubu_riem_conformal(c, x, d) * sqrt(riem_norm2(v, d));
}

double wubu_riem_einstein_midpoint(double c, const double *const *points,
                                   const double *weights, size_t n_points,
                                   double *out, size_t d)
{
    if (!points || !out || n_points == 0u || d == 0u) return 0.0;
    double *k_acc = (double *)calloc(d, sizeof(double));
    if (!k_acc) return 0.0;
    double denom = 0.0;
    for (size_t p = 0; p < n_points; p++) {
        const double *x = points[p];
        if (!x) continue;
        double xx = riem_norm2(x, d);
        double w = weights ? weights[p] : 1.0;
        double pk_scale = 2.0 / (1.0 + c * xx);
        double one_minus = 1.0 - c * xx;
        if (one_minus < 1e-12) one_minus = 1e-12;
        double gamma = (1.0 + c * xx) / one_minus;
        double wg = w * gamma;
        denom += wg;
        for (size_t i = 0; i < d; i++) k_acc[i] += wg * (pk_scale * x[i]);
    }
    if (fabs(denom) < 1e-15) denom = 1e-15;
    for (size_t i = 0; i < d; i++) k_acc[i] /= denom;
    double kk = riem_norm2(k_acc, d);
    double inside = 1.0 - c * kk;
    if (inside < 1e-15) inside = 1e-15;
    double kp_scale = 1.0 / (1.0 + sqrt(inside));
    for (size_t i = 0; i < d; i++) out[i] = kp_scale * k_acc[i];
    wubu_riem_project(c, out, d, 1e-12);
    free(k_acc);
    return 0.0;
}

/* ======================================================================== */
/* Riemannian AdamW (W2500-2600 .. W2500-2605)                              */
/* ======================================================================== */

void wubu_riem_adam_cfg_default(WuBuRiemAdamCfg *cfg)
{
    if (!cfg) return;
    cfg->beta1 = 0.9;
    cfg->beta2 = 0.999;
    cfg->eps = 1e-8;
    cfg->weight_decay = 0.01;
    cfg->max_tangent_norm = 1.0;
    cfg->ball_margin = 1e-6;
    cfg->use_amsgrad = 0;
}

int wubu_riem_adam_init(WuBuRiemAdam *st, const WuBuRiemAdamCfg *cfg, size_t dim)
{
    if (!st || !cfg || dim == 0u) return -1;
    if (cfg->beta1 < 0.0 || cfg->beta1 >= 1.0) return -1;
    if (cfg->beta2 < 0.0 || cfg->beta2 >= 1.0) return -1;
    if (!(cfg->eps > 0.0)) return -1;
    memset(st, 0, sizeof(*st));
    st->dim = dim;
    st->beta1 = cfg->beta1;
    st->beta2 = cfg->beta2;
    st->eps = cfg->eps;
    st->weight_decay = cfg->weight_decay;
    st->max_tangent_norm = cfg->max_tangent_norm;
    st->ball_margin = cfg->ball_margin;
    st->use_amsgrad = cfg->use_amsgrad;
    st->m = (double *)calloc(dim, sizeof(double));
    st->v_root = (double *)calloc(dim, sizeof(double));
    st->v_max = (double *)calloc(dim, sizeof(double));
    if (!st->m || !st->v_root || !st->v_max) {
        wubu_riem_adam_destroy(st);
        return -2;
    }
    return 0;
}

void wubu_riem_adam_destroy(WuBuRiemAdam *st)
{
    if (!st) return;
    free(st->m);
    free(st->v_root);
    free(st->v_max);
    memset(st, 0, sizeof(*st));
}

void wubu_riem_decoupled_weight_decay(double c, double *x, size_t d, double lr, double wd)
{
    if (!x || d == 0u || lr <= 0.0 || wd <= 0.0 || c <= 0.0) return;
    double keep = 1.0 - lr * wd;
    if (keep < 0.0) keep = 0.0;
    double stack_v[256];
    double *v = (d <= 256u) ? stack_v : (double *)malloc(d * sizeof(double));
    if (!v) return;
    riem_log_zero(c, x, v, d);
    for (size_t i = 0; i < d; i++) v[i] *= keep;
    riem_exp_zero(c, v, x, d);
    if (v != stack_v) free(v);
}

double wubu_riem_riemannian_grad(double c, const double *x, const double *euc_grad,
                                 double *g_riem, size_t d)
{
    if (!x || !euc_grad || !g_riem || d == 0u) return 0.0;
    double lam = wubu_riem_conformal(c, x, d);
    double inv_lam2 = 1.0 / (lam * lam);
    for (size_t i = 0; i < d; i++) g_riem[i] = euc_grad[i] * inv_lam2;
    return wubu_riem_tangent_norm(c, x, g_riem, d);
}

double wubu_riem_clip_tangent(double c, const double *x, double *g_riem,
                              size_t d, double max_norm)
{
    if (!x || !g_riem || d == 0u) return 0.0;
    double tn = wubu_riem_tangent_norm(c, x, g_riem, d);
    if (max_norm > 0.0 && tn > max_norm && tn > 1e-15) {
        double s = max_norm / tn;
        for (size_t i = 0; i < d; i++) g_riem[i] *= s;
        return max_norm;
    }
    return tn;
}

int wubu_riem_adam_rebind_curvature(WuBuRiemAdam *st, double c_new)
{
    if (!st || !(c_new > 0.0)) return -1;
    if (!(st->c_prev > 0.0)) {
        st->c_prev = c_new;
        return 0;
    }
    if (fabs(c_new - st->c_prev) <= 1e-15 * (c_new > st->c_prev ? c_new : st->c_prev)) {
        st->c_prev = c_new;
        return 0;
    }
    double factor = sqrt(st->c_prev / c_new);
    for (size_t i = 0; i < st->dim; i++) {
        st->m[i] *= factor;
        st->v_root[i] *= factor;
        st->v_max[i] *= factor * factor;
    }
    st->c_prev = c_new;
    return 0;
}

int wubu_riem_adam_step(WuBuRiemAdam *st, double c, double *x,
                        const double *euc_grad, double lr)
{
    if (!st || !x || !euc_grad || lr <= 0.0 || !(c > 0.0)) return -1;
    size_t d = st->dim;
    if (st->c_prev <= 0.0) {
        st->c_prev = c;
    } else if (fabs(c - st->c_prev) > 1e-15 * (c > st->c_prev ? c : st->c_prev)) {
        wubu_riem_adam_rebind_curvature(st, c);
    }

    double stack_old[256], stack_gr[256], stack_step[256], stack_mnew[256], stack_vnew[256];
    double *x_old = (d <= 256u) ? stack_old : (double *)malloc(d * sizeof(double));
    double *g_riem = (d <= 256u) ? stack_gr : (double *)malloc(d * sizeof(double));
    double *step = (d <= 256u) ? stack_step : (double *)malloc(d * sizeof(double));
    double *m_new = (d <= 256u) ? stack_mnew : (double *)malloc(d * sizeof(double));
    double *v_new = (d <= 256u) ? stack_vnew : (double *)malloc(d * sizeof(double));
    if (!x_old || !g_riem || !step || !m_new || !v_new) {
        if (x_old != stack_old) free(x_old);
        if (g_riem != stack_gr) free(g_riem);
        if (step != stack_step) free(step);
        if (m_new != stack_mnew) free(m_new);
        if (v_new != stack_vnew) free(v_new);
        return -2;
    }

    if (st->weight_decay > 0.0) {
        wubu_riem_decoupled_weight_decay(c, x, d, lr, st->weight_decay);
    }
    memcpy(x_old, x, d * sizeof(double));
    wubu_riem_riemannian_grad(c, x_old, euc_grad, g_riem, d);
    wubu_riem_clip_tangent(c, x_old, g_riem, d, st->max_tangent_norm);

    st->t++;
    double bc1 = 1.0 - pow(st->beta1, (double)st->t);
    double bc2 = 1.0 - pow(st->beta2, (double)st->t);
    if (bc1 < 1e-12) bc1 = 1e-12;
    if (bc2 < 1e-12) bc2 = 1e-12;

    for (size_t i = 0; i < d; i++) {
        double g = g_riem[i];
        double old_root = st->v_root[i];
        double sign = (old_root < 0.0) ? -1.0 : 1.0;
        double v = st->beta2 * old_root * old_root + (1.0 - st->beta2) * g * g;
        st->m[i] = st->beta1 * st->m[i] + (1.0 - st->beta1) * g;
        st->v_root[i] = sign * sqrt(v > 0.0 ? v : 0.0);
        if (st->use_amsgrad) {
            if (v > st->v_max[i]) st->v_max[i] = v;
            v_new[i] = st->v_max[i];
        } else {
            v_new[i] = v;
        }
        double mhat = st->m[i] / bc1;
        double denom = sqrt(v_new[i] / bc2) + st->eps;
        step[i] = -lr * mhat / denom;
    }
    wubu_riem_clip_tangent(c, x_old, step, d, st->max_tangent_norm);

    wubu_riem_exp_map(c, x_old, step, x, d);
    wubu_riem_project(c, x, d, st->ball_margin);

    wubu_riem_parallel_transport(c, x_old, x, st->m, m_new, d);
    wubu_riem_parallel_transport(c, x_old, x, st->v_root, v_new, d);
    memcpy(st->m, m_new, d * sizeof(double));
    memcpy(st->v_root, v_new, d * sizeof(double));

    if (x_old != stack_old) free(x_old);
    if (g_riem != stack_gr) free(g_riem);
    if (step != stack_step) free(step);
    if (m_new != stack_mnew) free(m_new);
    if (v_new != stack_vnew) free(v_new);
    return 0;
}

/* ======================================================================== */
/* Riemannian Muon + Newton-Schulz (W2500-2606 .. W2500-2610)               */
/* ======================================================================== */

void wubu_riem_ns_cfg_default(WuBuNsCfg *cfg)
{
    if (!cfg) return;
    cfg->steps = 5;
    cfg->a = 3.4445;
    cfg->b = -4.7750;
    cfg->c = 2.0315;
    cfg->eps = 1e-7;
}

void wubu_riem_muon_cfg_default(WuBuRiemMuonCfg *cfg)
{
    if (!cfg) return;
    cfg->beta1 = 0.95;
    cfg->eps = 1e-8;
    cfg->max_tangent_norm = 1.0;
    cfg->ball_margin = 1e-6;
    cfg->spectral_scale = 1.0;
    wubu_riem_ns_cfg_default(&cfg->ns);
}

int wubu_riem_muon_init(WuBuRiemMuon *st, const WuBuRiemMuonCfg *cfg,
                        size_t rows, size_t cols)
{
    if (!st || !cfg || rows == 0u || cols == 0u) return -1;
    if (rows > SIZE_MAX / cols) return -1;
    memset(st, 0, sizeof(*st));
    st->rows = rows;
    st->cols = cols;
    st->n = rows * cols;
    st->beta1 = cfg->beta1;
    st->eps = cfg->eps;
    st->max_tangent_norm = cfg->max_tangent_norm;
    st->ball_margin = cfg->ball_margin;
    st->spectral_scale = cfg->spectral_scale;
    st->ns = cfg->ns;
    st->mom = (double *)calloc(st->n, sizeof(double));
    if (!st->mom) return -2;
    return 0;
}

void wubu_riem_muon_destroy(WuBuRiemMuon *st)
{
    if (!st) return;
    free(st->mom);
    memset(st, 0, sizeof(*st));
}

int wubu_riem_newton_schulz(double *G, size_t rows, size_t cols, const WuBuNsCfg *cfg)
{
    if (!G || rows == 0u || cols == 0u || !cfg) return -1;
    if (cfg->steps <= 0) return 0;
    double norm2 = riem_norm2(G, rows * cols);
    if (!isfinite(norm2)) return -1;
    if (norm2 <= 1e-30) return 0;
    double inv_norm = 1.0 / (sqrt(norm2) + (cfg->eps > 0.0 ? cfg->eps : 1e-12));

    const int transposed = (rows > cols);
    const size_t m = transposed ? cols : rows;
    const size_t n = transposed ? rows : cols;
    const size_t mn = m * n;
    const size_t mm = m * m;

    double *buf = (double *)malloc((2u * mn + 3u * mm) * sizeof(double));
    if (!buf) return -2;
    double *X = buf;
    double *Xn = X + mn;
    double *A = Xn + mn;
    double *A2 = A + mm;
    double *B = A2 + mm;

    if (transposed) {
        for (size_t r = 0; r < rows; r++)
            for (size_t k = 0; k < cols; k++)
                X[k * rows + r] = G[r * cols + k] * inv_norm;
    } else {
        for (size_t i = 0; i < rows * cols; i++) X[i] = G[i] * inv_norm;
    }

    for (int it = 0; it < cfg->steps; it++) {
        /* A = X X^T (m x m) */
        for (size_t i = 0; i < m; i++)
            for (size_t j = 0; j < m; j++) {
                double s = 0.0;
                for (size_t k = 0; k < n; k++) s += X[i * n + k] * X[j * n + k];
                A[i * m + j] = s;
            }
        /* A2 = A A */
        for (size_t i = 0; i < m; i++)
            for (size_t j = 0; j < m; j++) {
                double s = 0.0;
                for (size_t k = 0; k < m; k++) s += A[i * m + k] * A[k * m + j];
                A2[i * m + j] = s;
            }
        for (size_t i = 0; i < mm; i++) B[i] = cfg->b * A[i] + cfg->c * A2[i];
        /* Xn = a X + B X */
        for (size_t i = 0; i < m; i++)
            for (size_t j = 0; j < n; j++) {
                double s = 0.0;
                for (size_t k = 0; k < m; k++) s += B[i * m + k] * X[k * n + j];
                Xn[i * n + j] = cfg->a * X[i * n + j] + s;
            }
        double *tmp = X;
        X = Xn;
        Xn = tmp;
    }

    if (transposed) {
        for (size_t r = 0; r < rows; r++)
            for (size_t k = 0; k < cols; k++)
                G[r * cols + k] = X[k * rows + r];
    } else {
        memcpy(G, X, rows * cols * sizeof(double));
    }
    free(buf);
    return 0;
}

double wubu_riem_cautious_mask(double *u, const double *g, size_t n, double max_scale)
{
    if (!u || !g || n == 0u) return 1.0;
    size_t active = 0u;
    for (size_t i = 0; i < n; i++) {
        if (u[i] * g[i] > 0.0) active++;
        else u[i] = 0.0;
    }
    if (active == 0u) return 0.0;
    double scale = (double)n / (double)active;
    if (max_scale > 0.0 && scale > max_scale) scale = max_scale;
    for (size_t i = 0; i < n; i++) u[i] *= scale;
    return (double)active / (double)n;
}

double wubu_riem_spectral_norm(const double *G, size_t rows, size_t cols, int iters)
{
    if (!G || rows == 0u || cols == 0u) return 0.0;
    if (iters <= 0) iters = 1;
    double *u = (double *)malloc(rows * sizeof(double));
    double *v = (double *)malloc(cols * sizeof(double));
    if (!u || !v) {
        free(u);
        free(v);
        return 0.0;
    }
    for (size_t j = 0; j < cols; j++) v[j] = 1.0 / (double)(j + 1u);
    double vn = sqrt(riem_norm2(v, cols));
    if (vn > 0.0) for (size_t j = 0; j < cols; j++) v[j] /= vn;
    double sigma = 0.0;
    for (int it = 0; it < iters; it++) {
        double un = 0.0;
        for (size_t r = 0; r < rows; r++) {
            double acc = 0.0;
            const double *row = G + r * cols;
            for (size_t j = 0; j < cols; j++) acc += row[j] * v[j];
            u[r] = acc;
            un += acc * acc;
        }
        sigma = sqrt(un);
        if (sigma < 1e-15) break;
        for (size_t r = 0; r < rows; r++) u[r] /= sigma;
        double vnorm = 0.0;
        for (size_t j = 0; j < cols; j++) {
            double acc = 0.0;
            for (size_t r = 0; r < rows; r++) acc += G[r * cols + j] * u[r];
            v[j] = acc;
            vnorm += acc * acc;
        }
        vnorm = sqrt(vnorm);
        if (vnorm < 1e-15) break;
        for (size_t j = 0; j < cols; j++) v[j] /= vnorm;
        sigma = vnorm;
    }
    free(u);
    free(v);
    return sigma;
}

int wubu_riem_muon_step(WuBuRiemMuon *st, double c, double *X,
                        const double *euc_grad, double lr)
{
    if (!st || !X || !euc_grad || lr <= 0.0 || !(c > 0.0)) return -1;
    size_t n = st->n;
    double *x_old = (double *)malloc(n * sizeof(double));
    double *g_riem = (double *)malloc(n * sizeof(double));
    double *m_new = (double *)malloc(n * sizeof(double));
    double *work = (double *)malloc(n * sizeof(double));
    double *step = (double *)malloc(n * sizeof(double));
    double *zero = (double *)calloc(n, sizeof(double));
    if (!x_old || !g_riem || !m_new || !work || !step || !zero) {
        free(x_old); free(g_riem); free(m_new);
        free(work); free(step); free(zero);
        return -2;
    }

    memcpy(x_old, X, n * sizeof(double));
    wubu_riem_riemannian_grad(c, x_old, euc_grad, g_riem, n);
    wubu_riem_clip_tangent(c, x_old, g_riem, n, st->max_tangent_norm);

    for (size_t i = 0; i < n; i++) {
        st->mom[i] = st->beta1 * st->mom[i] + (1.0 - st->beta1) * g_riem[i];
    }
    /* Move momentum into T_0 B_c^n (exact parallel transport to origin). */
    wubu_riem_parallel_transport(c, x_old, zero, st->mom, work, n);

    if (wubu_riem_newton_schulz(work, st->rows, st->cols, &st->ns) != 0) {
        free(x_old); free(g_riem); free(m_new);
        free(work); free(step); free(zero);
        return -3;
    }
    double sn = wubu_riem_spectral_norm(work, st->rows, st->cols, 8);
    double scale = lr * st->spectral_scale;
    if (sn > 1e-12) scale /= sn;
    for (size_t i = 0; i < n; i++) work[i] *= -scale;

    /* Push the orthogonalized tangent update back to T_x B_c^n. */
    wubu_riem_parallel_transport(c, zero, x_old, work, step, n);
    wubu_riem_clip_tangent(c, x_old, step, n, st->max_tangent_norm);
    wubu_riem_exp_map(c, x_old, step, X, n);
    wubu_riem_project(c, X, n, st->ball_margin);

    wubu_riem_parallel_transport(c, x_old, X, st->mom, m_new, n);
    memcpy(st->mom, m_new, n * sizeof(double));
    st->t++;

    free(x_old); free(g_riem); free(m_new);
    free(work); free(step); free(zero);
    return 0;
}

/* ======================================================================== */
/* SOAP / Shampoo Kronecker preconditioner (W2500-2611 .. W2500-2615)       */
/* ======================================================================== */

static void riem_mat_mul(const double *A, const double *B, size_t m, size_t k,
                         size_t n, double *C)
{
    for (size_t i = 0; i < m; i++)
        for (size_t j = 0; j < n; j++) {
            double s = 0.0;
            for (size_t p = 0; p < k; p++) s += A[i * k + p] * B[p * n + j];
            C[i * n + j] = s;
        }
}

static void riem_mat_abt(const double *A, const double *B, size_t m, size_t k,
                         size_t n, double *C)
{
    for (size_t i = 0; i < m; i++)
        for (size_t j = 0; j < n; j++) {
            double s = 0.0;
            for (size_t p = 0; p < k; p++) s += A[i * k + p] * B[j * k + p];
            C[i * n + j] = s;
        }
}

static void riem_mat_atb(const double *A, const double *B, size_t m, size_t k,
                         size_t n, double *C)
{
    for (size_t i = 0; i < m; i++)
        for (size_t j = 0; j < n; j++) {
            double s = 0.0;
            for (size_t p = 0; p < k; p++) s += A[p * m + i] * B[p * n + j];
            C[i * n + j] = s;
        }
}

void wubu_riem_soap_cfg_default(WuBuRiemSoapCfg *cfg)
{
    if (!cfg) return;
    cfg->beta1 = 0.9;
    cfg->beta2 = 0.999;
    cfg->eps = 1e-8;
    cfg->factor_decay = 0.95;
    cfg->damping = 1e-2;
    cfg->power = 4.0;
    cfg->lr_scale = 1.0;
    cfg->max_tangent_norm = 1.0;
    cfg->ball_margin = 1e-6;
    cfg->eig_interval = 10;
    cfg->eig_max_sweeps = 12;
}

int wubu_riem_jacobi_eigh(const double *A, double *V, double *w, size_t n, int max_sweeps)
{
    if (!A || !V || !w || n == 0u || max_sweeps <= 0) return -1;
    double *M = (double *)malloc(n * n * sizeof(double));
    if (!M) return -2;
    for (size_t i = 0; i < n; i++)
        for (size_t j = 0; j < n; j++)
            M[i * n + j] = 0.5 * (A[i * n + j] + A[j * n + i]);
    for (size_t i = 0; i < n; i++)
        for (size_t j = 0; j < n; j++)
            V[i * n + j] = (i == j) ? 1.0 : 0.0;

    for (int sweep = 0; sweep < max_sweeps; sweep++) {
        double off = 0.0;
        for (size_t p = 0; p < n; p++)
            for (size_t q = p + 1u; q < n; q++)
                off += M[p * n + q] * M[p * n + q];
        if (off < 1e-28) break;
        for (size_t p = 0; p < n; p++) {
            for (size_t q = p + 1u; q < n; q++) {
                double apq = M[p * n + q];
                if (fabs(apq) < 1e-18) continue;
                double app = M[p * n + p];
                double aqq = M[q * n + q];
                double tau = (aqq - app) / (2.0 * apq);
                double t = (tau >= 0.0 ? 1.0 : -1.0) /
                           (fabs(tau) + sqrt(1.0 + tau * tau));
                double cc = 1.0 / sqrt(1.0 + t * t);
                double ss = t * cc;
                for (size_t k = 0; k < n; k++) {
                    double mkp = M[k * n + p], mkq = M[k * n + q];
                    M[k * n + p] = cc * mkp - ss * mkq;
                    M[k * n + q] = ss * mkp + cc * mkq;
                }
                for (size_t k = 0; k < n; k++) {
                    double mpk = M[p * n + k], mqk = M[q * n + k];
                    M[p * n + k] = cc * mpk - ss * mqk;
                    M[q * n + k] = ss * mpk + cc * mqk;
                }
                for (size_t k = 0; k < n; k++) {
                    double vkp = V[k * n + p], vkq = V[k * n + q];
                    V[k * n + p] = cc * vkp - ss * vkq;
                    V[k * n + q] = ss * vkp + cc * vkq;
                }
            }
        }
    }
    for (size_t i = 0; i < n; i++) w[i] = M[i * n + i];
    free(M);
    return 0;
}

int wubu_riem_soap_init(WuBuRiemSoap *st, const WuBuRiemSoapCfg *cfg,
                        size_t rows, size_t cols)
{
    if (!st || !cfg || rows == 0u || cols == 0u) return -1;
    if (rows > SIZE_MAX / cols) return -1;
    if (!(cfg->beta1 >= 0.0 && cfg->beta1 < 1.0)) return -1;
    if (!(cfg->beta2 >= 0.0 && cfg->beta2 < 1.0)) return -1;
    if (!(cfg->eps > 0.0) || !(cfg->damping > 0.0) || !(cfg->power > 0.0)) return -1;
    memset(st, 0, sizeof(*st));
    st->rows = rows;
    st->cols = cols;
    st->cfg = *cfg;
    size_t n = rows * cols;
    st->L = (double *)calloc(rows * rows, sizeof(double));
    st->R = (double *)calloc(cols * cols, sizeof(double));
    st->QL = (double *)calloc(rows * rows, sizeof(double));
    st->QR = (double *)calloc(cols * cols, sizeof(double));
    st->wL = (double *)calloc(rows, sizeof(double));
    st->wR = (double *)calloc(cols, sizeof(double));
    st->m_rot = (double *)calloc(n, sizeof(double));
    st->v_root = (double *)calloc(n, sizeof(double));
    st->amb = (double *)calloc(n, sizeof(double));
    st->tmp = (double *)calloc(n, sizeof(double));
    if (!st->L || !st->R || !st->QL || !st->QR || !st->wL || !st->wR ||
        !st->m_rot || !st->v_root || !st->amb || !st->tmp) {
        wubu_riem_soap_destroy(st);
        return -2;
    }
    for (size_t i = 0; i < rows; i++) {
        st->L[i * rows + i] = 1.0;
        st->QL[i * rows + i] = 1.0;
        st->wL[i] = 1.0;
    }
    for (size_t i = 0; i < cols; i++) {
        st->R[i * cols + i] = 1.0;
        st->QR[i * cols + i] = 1.0;
        st->wR[i] = 1.0;
    }
    return 0;
}

void wubu_riem_soap_destroy(WuBuRiemSoap *st)
{
    if (!st) return;
    free(st->L); free(st->R);
    free(st->QL); free(st->QR);
    free(st->wL); free(st->wR);
    free(st->m_rot); free(st->v_root);
    free(st->amb); free(st->tmp);
    memset(st, 0, sizeof(*st));
}

static void soap_rotate(const double *QL, const double *QR, size_t rows, size_t cols,
                        const double *in, double *amb, double *out)
{
    riem_mat_atb(QL, in, rows, rows, cols, amb);
    riem_mat_mul(amb, QR, rows, cols, cols, out);
}

static void soap_rotate_back(const double *QL, const double *QR, size_t rows, size_t cols,
                             const double *in, double *amb, double *out)
{
    riem_mat_mul(QL, in, rows, rows, cols, amb);
    riem_mat_abt(amb, QR, rows, cols, cols, out);
}

int wubu_riem_soap_step(WuBuRiemSoap *st, double c, double *X,
                        const double *euc_grad, double lr)
{
    if (!st || !X || !euc_grad || lr <= 0.0 || !(c > 0.0)) return -1;
    size_t rows = st->rows, cols = st->cols, n = rows * cols;
    double *x_old = (double *)malloc(n * sizeof(double));
    double *g_riem = (double *)malloc(n * sizeof(double));
    double *Gr = (double *)malloc(n * sizeof(double));
    double *Y = (double *)malloc(n * sizeof(double));
    double *U = (double *)malloc(n * sizeof(double));
    double *GGt = (double *)malloc(rows * rows * sizeof(double));
    double *GtG = (double *)malloc(cols * cols * sizeof(double));
    if (!x_old || !g_riem || !Gr || !Y || !U || !GGt || !GtG) {
        free(x_old); free(g_riem); free(Gr); free(Y); free(U);
        free(GGt); free(GtG);
        return -2;
    }

    memcpy(x_old, X, n * sizeof(double));
    wubu_riem_riemannian_grad(c, x_old, euc_grad, g_riem, n);
    wubu_riem_clip_tangent(c, x_old, g_riem, n, st->cfg.max_tangent_norm);

    st->t++;
    double fd = st->cfg.factor_decay;
    riem_mat_abt(g_riem, g_riem, rows, cols, rows, GGt);
    riem_mat_atb(g_riem, g_riem, cols, rows, cols, GtG);
    for (size_t i = 0; i < rows * rows; i++)
        st->L[i] = fd * st->L[i] + (1.0 - fd) * GGt[i];
    for (size_t i = 0; i < cols * cols; i++)
        st->R[i] = fd * st->R[i] + (1.0 - fd) * GtG[i];

    int refresh = (!st->eig_ready) ||
                  (st->cfg.eig_interval > 0 &&
                   (st->t % (uint64_t)st->cfg.eig_interval) == 0u);
    if (refresh) {
        double *oldQL = NULL;
        double *oldQR = NULL;
        if (st->eig_ready) {
            oldQL = (double *)malloc(rows * rows * sizeof(double));
            oldQR = (double *)malloc(cols * cols * sizeof(double));
            if (!oldQL || !oldQR) {
                free(oldQL); free(oldQR);
                free(x_old); free(g_riem); free(Gr); free(Y); free(U);
                free(GGt); free(GtG);
                return -2;
            }
            memcpy(oldQL, st->QL, rows * rows * sizeof(double));
            memcpy(oldQR, st->QR, cols * cols * sizeof(double));
        }
        if (wubu_riem_jacobi_eigh(st->L, st->QL, st->wL, rows, st->cfg.eig_max_sweeps) != 0 ||
            wubu_riem_jacobi_eigh(st->R, st->QR, st->wR, cols, st->cfg.eig_max_sweeps) != 0) {
            free(oldQL); free(oldQR);
            free(x_old); free(g_riem); free(Gr); free(Y); free(U);
            free(GGt); free(GtG);
            return -3;
        }
        if (oldQL && oldQR) {
            /* Rebase first moment into the refreshed eigenbasis. */
            soap_rotate_back(oldQL, oldQR, rows, cols, st->m_rot, st->amb, st->tmp);
            soap_rotate(st->QL, st->QR, rows, cols, st->tmp, st->amb, st->m_rot);
            soap_rotate_back(oldQL, oldQR, rows, cols, st->v_root, st->amb, st->tmp);
            soap_rotate(st->QL, st->QR, rows, cols, st->tmp, st->amb, st->v_root);
        }
        free(oldQL);
        free(oldQR);
        st->eig_ready = 1;
    }

    soap_rotate(st->QL, st->QR, rows, cols, g_riem, st->amb, Gr);

    double bc1 = 1.0 - pow(st->cfg.beta1, (double)st->t);
    double bc2 = 1.0 - pow(st->cfg.beta2, (double)st->t);
    if (bc1 < 1e-12) bc1 = 1e-12;
    if (bc2 < 1e-12) bc2 = 1e-12;

    for (size_t i = 0; i < n; i++) {
        double g = Gr[i];
        double old_root = st->v_root[i];
        double sign = (old_root < 0.0) ? -1.0 : 1.0;
        double v = st->cfg.beta2 * old_root * old_root +
                   (1.0 - st->cfg.beta2) * g * g;
        st->m_rot[i] = st->cfg.beta1 * st->m_rot[i] + (1.0 - st->cfg.beta1) * g;
        st->v_root[i] = sign * sqrt(v > 0.0 ? v : 0.0);
        double mhat = st->m_rot[i] / bc1;
        double denom = sqrt(v / bc2) + st->cfg.eps;
        Y[i] = mhat / denom;
    }
    for (size_t r = 0; r < rows; r++) {
        double a = pow(st->wL[r] + st->cfg.damping, -st->cfg.power);
        for (size_t q = 0; q < cols; q++) {
            double b = pow(st->wR[q] + st->cfg.damping, -st->cfg.power);
            Y[r * cols + q] *= a * b;
        }
    }
    soap_rotate_back(st->QL, st->QR, rows, cols, Y, st->amb, U);
    double scale = -lr * st->cfg.lr_scale;
    for (size_t i = 0; i < n; i++) U[i] *= scale;
    wubu_riem_clip_tangent(c, x_old, U, n, st->cfg.max_tangent_norm);

    wubu_riem_exp_map(c, x_old, U, X, n);
    wubu_riem_project(c, X, n, st->cfg.ball_margin);

    /* Parallel transport of the SOAP moments into T_X B_c^n. */
    soap_rotate_back(st->QL, st->QR, rows, cols, st->m_rot, st->amb, st->tmp);
    wubu_riem_parallel_transport(c, x_old, X, st->tmp, Y, n);
    soap_rotate(st->QL, st->QR, rows, cols, Y, st->amb, st->m_rot);

    soap_rotate_back(st->QL, st->QR, rows, cols, st->v_root, st->amb, st->tmp);
    wubu_riem_parallel_transport(c, x_old, X, st->tmp, Y, n);
    soap_rotate(st->QL, st->QR, rows, cols, Y, st->amb, st->v_root);

    free(x_old); free(g_riem); free(Gr); free(Y); free(U);
    free(GGt); free(GtG);
    return 0;
}

int wubu_riem_transport_frame(double c, const double *x_old, const double *x_new,
                              double *frame, size_t n_basis, size_t d)
{
    if (!x_old || !x_new || !frame || n_basis == 0u || d == 0u) return -1;
    double *tmp = (double *)malloc(d * sizeof(double));
    if (!tmp) return -2;
    double lam_new = wubu_riem_conformal(c, x_new, d);
    double target_norm = (lam_new > 1e-12) ? (1.0 / lam_new) : 1.0;
    for (size_t k = 0; k < n_basis; k++) {
        double *row = frame + k * d;
        wubu_riem_parallel_transport(c, x_old, x_new, row, tmp, d);
        memcpy(row, tmp, d * sizeof(double));
        /* Riemannian Gram-Schmidt at x_new. */
        for (size_t j = 0; j < k; j++) {
            const double *prev = frame + j * d;
            double proj = riem_dot(row, prev, d);
            for (size_t i = 0; i < d; i++) row[i] -= proj * prev[i];
        }
        double nrm = sqrt(riem_norm2(row, d));
        if (nrm > 1e-12) {
            double s = target_norm / nrm;
            for (size_t i = 0; i < d; i++) row[i] *= s;
        }
    }
    free(tmp);
    return 0;
}

/* ======================================================================== */
/* Curvature schedule, homeostat and barrier (W2500-2616 .. W2500-2622)     */
/* ======================================================================== */

void wubu_riem_homeostat_init(WuBuCurvHomeostat *h, double target_chi,
                              double kp, double ki, double kd,
                              double c_init, double c_min, double c_max)
{
    if (!h) return;
    memset(h, 0, sizeof(*h));
    h->target_chi = target_chi;
    h->kp = kp;
    h->ki = ki;
    h->kd = kd;
    h->c_min = (c_min > 0.0) ? c_min : 1e-8;
    h->c_max = (c_max > h->c_min) ? c_max : (h->c_min * 1e6);
    h->c = c_init;
    if (h->c < h->c_min) h->c = h->c_min;
    if (h->c > h->c_max) h->c = h->c_max;
}

double wubu_riem_homeostat_step(WuBuCurvHomeostat *h, const double *x, size_t d)
{
    if (!h || !x || d == 0u) return 0.0;
    double chi = sqrt(h->c) * sqrt(riem_norm2(x, d));
    double err = h->target_chi - chi;
    h->err_integral += err;
    if (h->err_integral > 100.0) h->err_integral = 100.0;
    if (h->err_integral < -100.0) h->err_integral = -100.0;
    double deriv = (h->steps == 0u) ? 0.0 : (err - h->err_prev);
    h->err_prev = err;
    double u = h->kp * err + h->ki * h->err_integral + h->kd * deriv;
    double lc = log(h->c) + u;
    double lmin = log(h->c_min);
    double lmax = log(h->c_max);
    if (lc < lmin) lc = lmin;
    if (lc > lmax) lc = lmax;
    h->c = exp(lc);
    h->steps++;
    return h->c;
}

double wubu_riem_boundary_barrier(double c, const double *x, size_t d,
                                  double beta, double softness, double *euc_grad)
{
    if (!x || d == 0u || beta <= 0.0 || c <= 0.0) return 0.0;
    double n2 = riem_norm2(x, d);
    double denom = 1.0 - c * n2;
    if (softness < 1e-15) softness = 1e-15;
    if (denom < softness) denom = softness;
    if (euc_grad) {
        double scale = 2.0 * beta * c / denom;
        for (size_t i = 0; i < d; i++) euc_grad[i] += scale * x[i];
    }
    return -beta * log(denom);
}

double wubu_riem_curvature_anneal(double c_start, double c_end, double progress,
                                  double c_min, double c_max)
{
    double p = progress;
    if (p < 0.0) p = 0.0;
    if (p > 1.0) p = 1.0;
    double w = 0.5 * (1.0 + cos(k_pi * p));
    double c = c_end + (c_start - c_end) * w;
    return wubu_riem_curvature_cap(c, c_min, c_max);
}

double wubu_riem_curvature_floor_ladder(double base, double ratio, uint32_t shell,
                                        double c_min, double c_max)
{
    double r = (ratio > 0.0) ? ratio : 1.0;
    double c = base * pow(r, (double)shell);
    return wubu_riem_curvature_cap(c, c_min, c_max);
}

double wubu_riem_curvature_cap(double c, double c_min, double c_max)
{
    if (c_min > 0.0 && c < c_min) c = c_min;
    if (c_max > c_min && c > c_max) c = c_max;
    return c;
}

double wubu_riem_curvature_from_raw(double raw, double c_min)
{
    double sp;
    if (raw > 40.0) sp = raw;
    else if (raw < -40.0) sp = exp(-40.0);
    else sp = (raw > 0.0) ? (raw + log1p(exp(-raw))) : log1p(exp(raw));
    double c = c_min + sp;
    return (c > c_min) ? c : c_min;
}

double wubu_riem_curvature_grad_raw(double raw)
{
    if (raw >= 0.0) {
        double e = exp(-raw);
        return 1.0 / (1.0 + e);
    }
    double e = exp(raw);
    return e / (1.0 + e);
}

int wubu_riem_curvature_stats(const double *shell_c, size_t n_shells,
                              double rel_tol, double *out_min, double *out_max,
                              double *out_mean, double *out_spread,
                              bool *out_collapsed)
{
    if (!shell_c || n_shells == 0u) return -1;
    double mn = shell_c[0], mx = shell_c[0], sum = 0.0;
    for (size_t i = 0; i < n_shells; i++) {
        if (shell_c[i] < mn) mn = shell_c[i];
        if (shell_c[i] > mx) mx = shell_c[i];
        sum += shell_c[i];
    }
    double mean = sum / (double)n_shells;
    double spread = mx - mn;
    double denom = (fabs(mean) > 1e-15) ? fabs(mean) : 1e-15;
    if (out_min) *out_min = mn;
    if (out_max) *out_max = mx;
    if (out_mean) *out_mean = mean;
    if (out_spread) *out_spread = spread;
    if (out_collapsed) *out_collapsed = (spread <= rel_tol * denom);
    return 0;
}

/* ======================================================================== */
/* K-FAC Fisher scaling (W2500-2623 .. W2500-2625)                          */
/* ======================================================================== */

void wubu_riem_kfac_diag_scale(const double *g, const double *fisher_diag,
                               double *out, size_t n, double damping, double clip)
{
    if (!g || !fisher_diag || !out || n == 0u) return;
    double n2 = 0.0;
    for (size_t i = 0; i < n; i++) {
        double denom = fisher_diag[i] + damping;
        if (denom < 1e-15) denom = 1e-15;
        out[i] = g[i] / denom;
        n2 += out[i] * out[i];
    }
    if (clip > 0.0) {
        double nrm = sqrt(n2);
        if (nrm > clip && nrm > 1e-15) {
            double s = clip / nrm;
            for (size_t i = 0; i < n; i++) out[i] *= s;
        }
    }
}

int wubu_riem_spd_inv_root(const double *A, size_t n, double damping, double power,
                           size_t rank, int max_sweeps, double *out)
{
    if (!A || !out || n == 0u || max_sweeps <= 0) return -1;
    if (!(damping > 0.0) || !(power > 0.0)) return -1;
    if (rank == 0u || rank > n) rank = n;
    double *V = (double *)malloc(n * n * sizeof(double));
    double *w = (double *)malloc(n * sizeof(double));
    if (!V || !w) {
        free(V);
        free(w);
        return -2;
    }
    if (wubu_riem_jacobi_eigh(A, V, w, n, max_sweeps) != 0) {
        free(V);
        free(w);
        return -3;
    }
    for (size_t i = 0; i < n; i++)
        for (size_t j = 0; j < n; j++) {
            double acc = 0.0;
            for (size_t k = 0; k < n; k++) {
                double val;
                if (k < rank) {
                    double wk = w[k];
                    if (wk < 0.0) wk = 0.0;
                    val = pow(wk + damping, -power);
                } else {
                    val = pow(damping, -power);
                }
                acc += V[i * n + k] * val * V[j * n + k];
            }
            out[i * n + j] = acc;
        }
    free(V);
    free(w);
    return 0;
}

int wubu_riem_kfac_factor_apply(const double *A, const double *B,
                                const double *G, double *out,
                                size_t rows, size_t cols,
                                double damping, double power, double clip,
                                int max_sweeps)
{
    if (!A || !B || !G || !out || rows == 0u || cols == 0u) return -1;
    if (!(damping > 0.0) || !(power > 0.0) || max_sweeps <= 0) return -1;
    double *VA = (double *)malloc(rows * rows * sizeof(double));
    double *wA = (double *)malloc(rows * sizeof(double));
    double *VB = (double *)malloc(cols * cols * sizeof(double));
    double *wB = (double *)malloc(cols * sizeof(double));
    double *t1 = (double *)malloc(rows * cols * sizeof(double));
    double *t2 = (double *)malloc(rows * cols * sizeof(double));
    if (!VA || !wA || !VB || !wB || !t1 || !t2) {
        free(VA); free(wA); free(VB); free(wB); free(t1); free(t2);
        return -2;
    }
    if (wubu_riem_jacobi_eigh(A, VA, wA, rows, max_sweeps) != 0 ||
        wubu_riem_jacobi_eigh(B, VB, wB, cols, max_sweeps) != 0) {
        free(VA); free(wA); free(VB); free(wB); free(t1); free(t2);
        return -3;
    }
    /* t1 = VA^T G VB */
    riem_mat_atb(VA, G, rows, rows, cols, t2);
    riem_mat_mul(t2, VB, rows, cols, cols, t1);
    for (size_t i = 0; i < rows; i++) {
        double ai = pow((wA[i] > 0.0 ? wA[i] : 0.0) + damping, -power);
        for (size_t j = 0; j < cols; j++) {
            double bj = pow((wB[j] > 0.0 ? wB[j] : 0.0) + damping, -power);
            t1[i * cols + j] *= ai * bj;
        }
    }
    /* out = VA t1 VB^T */
    riem_mat_mul(VA, t1, rows, rows, cols, t2);
    riem_mat_abt(t2, VB, rows, cols, cols, out);
    if (clip > 0.0) {
        double n2 = riem_norm2(out, rows * cols);
        double nrm = sqrt(n2);
        if (nrm > clip && nrm > 1e-15) {
            double s = clip / nrm;
            for (size_t i = 0; i < rows * cols; i++) out[i] *= s;
        }
    }
    free(VA); free(wA); free(VB); free(wB); free(t1); free(t2);
    return 0;
}

double wubu_riem_trust_clip(double *u, size_t n, double max_norm)
{
    if (!u || n == 0u) return 0.0;
    double nrm = sqrt(riem_norm2(u, n));
    if (max_norm > 0.0 && nrm > max_norm && nrm > 1e-15) {
        double s = max_norm / nrm;
        for (size_t i = 0; i < n; i++) u[i] *= s;
    }
    return nrm;
}

/* ======================================================================== */
/* Gradient-noise-scale controllers (W2500-2626 .. W2500-2628)              */
/* ======================================================================== */

void wubu_riem_noise_init(WuBuGradNoiseState *st, double beta)
{
    if (!st) return;
    memset(st, 0, sizeof(*st));
    st->beta = (beta > 0.0 && beta < 1.0) ? beta : 0.9;
}

double wubu_riem_noise_observe(WuBuGradNoiseState *st, const double *g1,
                               const double *g2, size_t n)
{
    if (!st || !g1 || !g2 || n == 0u) return 0.0;
    double diff2 = 0.0, mean2 = 0.0;
    for (size_t i = 0; i < n; i++) {
        double d = g1[i] - g2[i];
        double m = 0.5 * (g1[i] + g2[i]);
        diff2 += d * d;
        mean2 += m * m;
    }
    double noise = (mean2 > 1e-18) ? (diff2 / (2.0 * mean2)) : 0.0;
    if (!isfinite(noise)) noise = 0.0;
    if (st->steps == 0u) {
        st->ema_noise = noise;
        st->ema_signal = mean2;
    } else {
        st->ema_noise = st->beta * st->ema_noise + (1.0 - st->beta) * noise;
        st->ema_signal = st->beta * st->ema_signal + (1.0 - st->beta) * mean2;
    }
    st->steps++;
    return noise;
}

uint32_t wubu_riem_noise_batch_next(const WuBuGradNoiseState *st, uint32_t cur_batch,
                                    uint32_t min_batch, uint32_t max_batch,
                                    double target_noise)
{
    if (!st || cur_batch == 0u) return cur_batch;
    if (min_batch == 0u) min_batch = 1u;
    if (max_batch < min_batch) max_batch = min_batch;
    uint32_t out = cur_batch;
    if (target_noise > 0.0) {
        if (st->ema_noise > 1.5 * target_noise) {
            if (out >= max_batch / 2u) out = max_batch;
            else out *= 2u;
            if (out > max_batch) out = max_batch;
        } else if (st->ema_noise < 0.5 * target_noise) {
            out = (out / 2u > min_batch) ? (out / 2u) : min_batch;
        }
    }
    if (out < min_batch) out = min_batch;
    if (out > max_batch) out = max_batch;
    return out;
}

double wubu_riem_noise_lr(const WuBuGradNoiseState *st, double base_lr,
                          double noise_ref, double min_ratio, double max_ratio)
{
    if (!st || noise_ref <= 0.0) return base_lr;
    if (min_ratio < 0.0) min_ratio = 0.0;
    if (max_ratio < min_ratio) max_ratio = min_ratio;
    double ratio = noise_ref / (noise_ref + st->ema_noise);
    if (ratio < min_ratio) ratio = min_ratio;
    if (ratio > max_ratio) ratio = max_ratio;
    return base_lr * ratio;
}

/* ======================================================================== */
/* Manifold EMA via Einstein midpoint (W2500-2629 .. W2500-2630)            */
/* ======================================================================== */

int wubu_riem_ema_init(WuBuRiemEma *st, size_t dim, double decay)
{
    if (!st || dim == 0u || !(decay >= 0.0 && decay < 1.0)) return -1;
    memset(st, 0, sizeof(*st));
    st->dim = dim;
    st->decay = decay;
    st->mean = (double *)calloc(dim, sizeof(double));
    if (!st->mean) return -2;
    return 0;
}

void wubu_riem_ema_destroy(WuBuRiemEma *st)
{
    if (!st) return;
    free(st->mean);
    memset(st, 0, sizeof(*st));
}

double wubu_riem_ema_effective_decay(uint64_t step, double decay)
{
    double warm = 1.0 - 1.0 / (double)(step + 1u);
    if (warm < 0.0) warm = 0.0;
    return (decay < warm) ? decay : warm;
}

int wubu_riem_ema_update(WuBuRiemEma *st, double c, const double *x)
{
    if (!st || !st->mean || !x) return -1;
    if (!st->initialized) {
        memcpy(st->mean, x, st->dim * sizeof(double));
        st->initialized = 1;
        st->steps = 1u;
        return 0;
    }
    double eff = wubu_riem_ema_effective_decay(st->steps, st->decay);
    const double *pts[2] = { st->mean, x };
    double wts[2] = { eff, 1.0 - eff };
    double *out = (double *)malloc(st->dim * sizeof(double));
    if (!out) return -2;
    wubu_riem_einstein_midpoint(c, pts, wts, 2u, out, st->dim);
    memcpy(st->mean, out, st->dim * sizeof(double));
    free(out);
    st->steps++;
    return 0;
}

void wubu_riem_ema_apply(const WuBuRiemEma *st, double c, double *x)
{
    (void)c;
    if (!st || !st->mean || !x || !st->initialized) return;
    memcpy(x, st->mean, st->dim * sizeof(double));
}

/* ======================================================================== */
/* Stability, line search, FD and telemetry (W2500-2631 .. W2500-2634)      */
/* ======================================================================== */

void wubu_riem_grad_clip_init(WuBuRiemGradClip *gc, double beta, double ratio,
                              double min_scale)
{
    if (!gc) return;
    memset(gc, 0, sizeof(*gc));
    gc->beta = (beta > 0.0 && beta < 1.0) ? beta : 0.9;
    gc->ratio = (ratio > 0.0) ? ratio : 2.0;
    gc->min_scale = (min_scale > 0.0 && min_scale <= 1.0) ? min_scale : 0.1;
}

double wubu_riem_grad_clip_scale(WuBuRiemGradClip *gc, double tangent_norm)
{
    if (!gc || !(tangent_norm >= 0.0) || !isfinite(tangent_norm)) return 1.0;
    if (gc->steps == 0u) {
        gc->ema = tangent_norm;
        gc->steps = 1u;
        return 1.0;
    }
    double cap = gc->ratio * gc->ema;
    double scale = 1.0;
    double effective = tangent_norm;
    if (cap > 1e-15 && tangent_norm > cap) {
        scale = cap / tangent_norm;
        if (scale < gc->min_scale) scale = gc->min_scale;
        effective = tangent_norm * scale;
    }
    gc->ema = gc->beta * gc->ema + (1.0 - gc->beta) * effective;
    gc->steps++;
    return scale;
}

int wubu_riem_line_search(double c, const double *x, const double *dir, size_t d,
                          double grad_dot_dir, double init_step, double c1,
                          double shrink, int max_iters, WuBuRiemObjectiveFn f,
                          void *ctx, double *out_x, double *out_step, double *out_f)
{
    if (!x || !dir || !f || d == 0u || init_step <= 0.0) return -1;
    if (!(shrink > 0.0 && shrink < 1.0) || max_iters <= 0) return -1;
    if (!(grad_dot_dir < 0.0)) return -2;
    double f0 = f(x, d, ctx);
    if (!isfinite(f0)) return -3;
    double *cand = (double *)malloc(d * sizeof(double));
    if (!cand) return -4;
    double *pt = (double *)malloc(d * sizeof(double));
    if (!pt) {
        free(cand);
        return -4;
    }
    double step = init_step;
    int rc = 1;
    for (int it = 0; it < max_iters; it++) {
        for (size_t i = 0; i < d; i++) cand[i] = step * dir[i];
        wubu_riem_exp_map(c, x, cand, pt, d);
        wubu_riem_project(c, pt, d, 1e-12);
        double fnew = f(pt, d, ctx);
        if (isfinite(fnew) && fnew <= f0 + c1 * step * grad_dot_dir) {
            if (out_x) memcpy(out_x, pt, d * sizeof(double));
            if (out_step) *out_step = step;
            if (out_f) *out_f = fnew;
            rc = 0;
            break;
        }
        step *= shrink;
    }
    free(pt);
    free(cand);
    return rc;
}

double wubu_riem_fd_gradient_check(const double *x, const double *euc_grad,
                                   size_t d, double eps, WuBuRiemObjectiveFn f,
                                   void *ctx)
{
    if (!x || !euc_grad || !f || d == 0u || eps <= 0.0) return NAN;
    double *xp = (double *)malloc(d * sizeof(double));
    if (!xp) return NAN;
    double max_err = 0.0;
    for (size_t i = 0; i < d; i++) {
        memcpy(xp, x, d * sizeof(double));
        xp[i] += eps;
        double fp = f(xp, d, ctx);
        memcpy(xp, x, d * sizeof(double));
        xp[i] -= eps;
        double fm = f(xp, d, ctx);
        if (!isfinite(fp) || !isfinite(fm)) {
            free(xp);
            return NAN;
        }
        double num = (fp - fm) / (2.0 * eps);
        double err = fabs(num - euc_grad[i]);
        if (err > max_err) max_err = err;
    }
    free(xp);
    return max_err;
}

double wubu_riem_fd_directional_check(double c, const double *x, const double *g_riem,
                                      const double *dir, size_t d, double eps,
                                      WuBuRiemObjectiveFn f, void *ctx)
{
    if (!x || !g_riem || !dir || !f || d == 0u || eps <= 0.0) return NAN;
    double *v = (double *)malloc(d * sizeof(double));
    double *xp = (double *)malloc(d * sizeof(double));
    double *xm = (double *)malloc(d * sizeof(double));
    if (!v || !xp || !xm) {
        free(v); free(xp); free(xm);
        return NAN;
    }
    double lam = wubu_riem_conformal(c, x, d);
    double inner = 0.0;
    for (size_t i = 0; i < d; i++) inner += g_riem[i] * dir[i];
    double analytic = lam * lam * inner;
    for (size_t i = 0; i < d; i++) v[i] = eps * dir[i];
    wubu_riem_exp_map(c, x, v, xp, d);
    for (size_t i = 0; i < d; i++) v[i] = -eps * dir[i];
    wubu_riem_exp_map(c, x, v, xm, d);
    wubu_riem_project(c, xp, d, 1e-12);
    wubu_riem_project(c, xm, d, 1e-12);
    double fp = f(xp, d, ctx);
    double fm = f(xm, d, ctx);
    free(v); free(xp); free(xm);
    if (!isfinite(fp) || !isfinite(fm)) return NAN;
    double num = (fp - fm) / (2.0 * eps);
    return fabs(num - analytic);
}

int wubu_riem_telemetry(double c, const double *x, const double *euc_grad,
                        size_t d, WuBuRiemTelemetry *out)
{
    if (!x || !out || d == 0u) return -1;
    double n2 = riem_norm2(x, d);
    double lam = wubu_riem_conformal(c, x, d);
    out->chi = sqrt(c) * sqrt(n2);
    out->conformal = lam;
    out->boundary_slack = 1.0 - c * n2;
    out->tangent_norm = euc_grad ? (sqrt(riem_norm2(euc_grad, d)) / lam) : 0.0;
    return 0;
}
