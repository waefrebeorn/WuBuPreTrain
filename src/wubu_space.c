#include "wubu_space.h"
#ifdef __AVX2__
#include <immintrin.h>
#endif
#include <math.h>
#include <stdlib.h>
#include <string.h>
#if defined(__AVX512F__) || (defined(__AVX2__) && defined(__FMA__))
#include <immintrin.h>
#endif

int wubu_chain_init_golden(WuBuNestingChain *chain, const size_t *dims, size_t num_shells)
{
    if (!chain || !dims || num_shells == 0 || num_shells > WUBU_MAX_SHELLS) return -1;
    chain->num_shells = num_shells;
    for (size_t i = 0; i < num_shells; i++) {
        if (dims[i] == 0) return -1;
        chain->shells[i].dim = dims[i];
        chain->shells[i].c   = wubu_golden_curvature((int)i);
        chain->shells[i].s   = wubu_golden_scale((int)i);
    }
    return 0;
}

double wubu_vec_norm_sq(const double *x, size_t d)
{
    double s = 0.0;
    size_t i = 0;
#if defined(__AVX512F__)
    __m512d acc = _mm512_setzero_pd();
    for (; i + 7u < d; i += 8u) {
        __m512d vx = _mm512_loadu_pd(x + i);
        acc = _mm512_fmadd_pd(vx, vx, acc);
    }
    s = _mm512_reduce_add_pd(acc);
#elif defined(__AVX2__) && defined(__FMA__)
    __m256d acc = _mm256_setzero_pd();
    for (; i + 3u < d; i += 4u) {
        __m256d vx = _mm256_loadu_pd(x + i);
        acc = _mm256_fmadd_pd(vx, vx, acc);
    }
    __m128d lo = _mm256_castpd256_pd128(acc);
    __m128d hi = _mm256_extractf128_pd(acc, 1);
    __m128d s2 = _mm_add_pd(lo, hi);
    s = _mm_cvtsd_f64(_mm_add_sd(s2, _mm_unpackhi_pd(s2, s2)));
#endif
    for (; i < d; i++) s += x[i] * x[i];
    return s;
}

/* ------------------------------------------------------------------------- *
 * Cancellation-free scalar kernels for the hyperbolic elementary functions.
 * All kernels are evaluated in double precision and switch to their exact
 * Taylor series below |u| < 1e-3 so the relative error stays at round-off.
 * ------------------------------------------------------------------------- */

/* tanh(u)/u */
static double hyp_tanh_over_u(double u)
{
    double u2 = u * u;
    if (u2 < 1e-6) return 1.0 - u2 / 3.0 + (2.0 / 15.0) * u2 * u2
                      - (17.0 / 315.0) * u2 * u2 * u2;
    return tanh(u) / u;
}

/* d/du [tanh(u)/u] */
static double hyp_tanh_over_u_deriv(double u)
{
    double u2 = u * u;
    if (u2 < 1e-6) return -2.0 * u / 3.0 + (8.0 / 15.0) * u * u2
                      - (102.0 / 315.0) * u * u2 * u2;
    double th = tanh(u);
    return (u * (1.0 - th * th) - th) / u2;
}

/* atanh(u)/u */
static double hyp_atanh_over_u(double u)
{
    double u2 = u * u;
    if (u2 < 1e-6) return 1.0 + u2 / 3.0 + u2 * u2 / 5.0 + u2 * u2 * u2 / 7.0;
    return atanh(u) / u;
}

/* d/du [atanh(u)/u] */
static double hyp_atanh_over_u_deriv(double u)
{
    double u2 = u * u;
    if (u2 < 1e-6) return (2.0 / 3.0) * u + (4.0 / 5.0) * u * u2
                      + (6.0 / 7.0) * u * u2 * u2;
    double a = atanh(u);
    return (u / (1.0 - u2) - a) / u2;
}

/* acosh(1 + x) with the small-x series: cancellation-free as x -> 0. */
static double hyp_acosh1p(double x)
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

/* Smooth, C1 radial barrier on the Poincare ball.
 *   t = sqrt(c) ||x||, t0 = 1 - eps
 *   t' = t                                        (t <= t0)
 *   t' = t0 + (1 - t0) * (1 - exp(-(t-t0)/(1-t0))) (t >  t0)
 * Returns the radial scale factor g = t'/t and dg/dt in *out_dg. */
static double hyp_barrier_scale(double t, double eps, double *out_dg)
{
    double t0 = 1.0 - eps;
    if (!(t > t0) || t <= 0.0) {
        if (out_dg) *out_dg = 0.0;
        return 1.0;
    }
    double span = 1.0 - t0;
    if (span < 1e-12) span = 1e-12;
    double e = exp(-(t - t0) / span);
    double tp = t0 + span * (1.0 - e);
    if (out_dg) *out_dg = (tp - t * e) / (t * t);
    return tp / t;
}

double wubu_vec_dot(const double *x, const double *y, size_t d)
{
    double s = 0.0;
    size_t i = 0;
#if defined(__AVX512F__)
    __m512d acc = _mm512_setzero_pd();
    for (; i + 7u < d; i += 8u) {
        acc = _mm512_fmadd_pd(_mm512_loadu_pd(x + i), _mm512_loadu_pd(y + i), acc);
    }
    s = _mm512_reduce_add_pd(acc);
#elif defined(__AVX2__) && defined(__FMA__)
    __m256d acc = _mm256_setzero_pd();
    for (; i + 3u < d; i += 4u) {
        acc = _mm256_fmadd_pd(_mm256_loadu_pd(x + i), _mm256_loadu_pd(y + i), acc);
    }
    __m128d lo = _mm256_castpd256_pd128(acc);
    __m128d hi = _mm256_extractf128_pd(acc, 1);
    __m128d s2 = _mm_add_pd(lo, hi);
    s = _mm_cvtsd_f64(_mm_add_sd(s2, _mm_unpackhi_pd(s2, s2)));
#endif
    for (; i < d; i++) s += x[i] * y[i];
    return s;
}

bool wubu_ball_contains(double c, const double *x, size_t d)
{
    return (c * wubu_vec_norm_sq(x, d)) < 1.0;
}

double wubu_conformal_factor(double c, const double *x, size_t d)
{
    double denom = 1.0 - c * wubu_vec_norm_sq(x, d);
    if (denom < 1e-12) denom = 1e-12;
    return 2.0 / denom;
}

void wubu_ball_project(double c, double *x, size_t d, double eps)
{
    if (!x || d == 0u || !(c > 0.0)) return;
    double nsq = wubu_vec_norm_sq(x, d);
    double max_norm = (1.0 - eps) / sqrt(c);
    double max_nsq  = max_norm * max_norm;
    if (nsq > max_nsq && nsq > 0.0) {
        double scale = max_norm / sqrt(nsq);
        for (size_t i = 0; i < d; i++) x[i] *= scale;
    }
}

void wubu_mobius_add(double c, const double *u, const double *v, double *out, size_t d)
{
    double uu = wubu_vec_norm_sq(u, d);
    double vv = wubu_vec_norm_sq(v, d);
    double uv = wubu_vec_dot(u, v, d);

    double A = 1.0 + 2.0 * c * uv + c * vv;
    double B = 1.0 - c * uu;
    double D = 1.0 + 2.0 * c * uv + c * c * uu * vv;
    if (D < 1e-8) D = 1e-8;

    double invD = 1.0 / D;
    double aD = A * invD, bD = B * invD;
    size_t i = 0;
#if defined(__AVX512F__)
    __m512d va = _mm512_set1_pd(aD);
    __m512d vb = _mm512_set1_pd(bD);
    for (; i + 7u < d; i += 8u) {
        __m512d r = _mm512_fmadd_pd(va, _mm512_loadu_pd(u + i), _mm512_mul_pd(vb, _mm512_loadu_pd(v + i)));
        _mm512_storeu_pd(out + i, r);
    }
#elif defined(__AVX2__) && defined(__FMA__)
    __m256d va = _mm256_set1_pd(aD);
    __m256d vb = _mm256_set1_pd(bD);
    for (; i + 3u < d; i += 4u) {
        __m256d r = _mm256_fmadd_pd(va, _mm256_loadu_pd(u + i), _mm256_mul_pd(vb, _mm256_loadu_pd(v + i)));
        _mm256_storeu_pd(out + i, r);
    }
#endif
    for (; i < d; i++) {
        out[i] = aD * u[i] + bD * v[i];
    }
}

/* Fused Mobius addition + ||out||^2 in a single pass (W2500-0018). */
double wubu_mobius_add_norm2(double c, const double *u, const double *v, double *out, size_t d)
{
    double uu = 0.0, vv = 0.0, uv = 0.0;
    for (size_t i = 0; i < d; i++) {
        double ui = u[i], vi = v[i];
        uu += ui * ui;
        vv += vi * vi;
        uv += ui * vi;
    }
    double A = 1.0 + 2.0 * c * uv + c * vv;
    double B = 1.0 - c * uu;
    double D = 1.0 + 2.0 * c * uv + c * c * uu * vv;
    if (D < 1e-8) D = 1e-8;
    double invD = 1.0 / D;
    double norm2 = 0.0;
    for (size_t i = 0; i < d; i++) {
        double oi = (A * u[i] + B * v[i]) * invD;
        out[i] = oi;
        norm2 += oi * oi;
    }
    return norm2;
}

/* Branch-free AVX2 float32 Mobius addition with scalar tail/fallback (W2500-0020). */
void wubu_mobius_add_avx2(float c, const float *u, const float *v, float *out, size_t d)
{
    float uu = 0.0f, vv = 0.0f, uv = 0.0f;
    size_t i = 0u;
#ifdef __AVX2__
    __m256 vuu = _mm256_setzero_ps();
    __m256 vvv = _mm256_setzero_ps();
    __m256 vuv = _mm256_setzero_ps();
    for (; i + 8u <= d; i += 8u) {
        __m256 xu = _mm256_loadu_ps(u + i);
        __m256 xv = _mm256_loadu_ps(v + i);
        vuu = _mm256_fmadd_ps(xu, xu, vuu);
        vvv = _mm256_fmadd_ps(xv, xv, vvv);
        vuv = _mm256_fmadd_ps(xu, xv, vuv);
    }
    float tmp_uu[8], tmp_vv[8], tmp_uv[8];
    _mm256_storeu_ps(tmp_uu, vuu);
    _mm256_storeu_ps(tmp_vv, vvv);
    _mm256_storeu_ps(tmp_uv, vuv);
    for (int k = 0; k < 8; k++) {
        uu += tmp_uu[k];
        vv += tmp_vv[k];
        uv += tmp_uv[k];
    }
#endif
    for (; i < d; i++) {
        float ui = u[i], vi = v[i];
        uu += ui * ui;
        vv += vi * vi;
        uv += ui * vi;
    }

    float A = 1.0f + 2.0f * c * uv + c * vv;
    float B = 1.0f - c * uu;
    float D_raw = 1.0f + 2.0f * c * uv + c * c * uu * vv;
    float D_abs = fabsf(D_raw);
    float D = (D_abs < 1e-12f) ? 1e-12f : D_raw;
    float invD = 1.0f / D;
    float Ainv = A * invD;
    float Binv = B * invD;

    i = 0u;
#ifdef __AVX2__
    __m256 vA = _mm256_set1_ps(Ainv);
    __m256 vB = _mm256_set1_ps(Binv);
    for (; i + 8u <= d; i += 8u) {
        __m256 xu = _mm256_loadu_ps(u + i);
        __m256 xv = _mm256_loadu_ps(v + i);
        __m256 xo = _mm256_fmadd_ps(vA, xu, _mm256_mul_ps(vB, xv));
        _mm256_storeu_ps(out + i, xo);
    }
#endif
    for (; i < d; i++) {
        out[i] = Ainv * u[i] + Binv * v[i];
    }
}

/* Differentiable gyrovector norm clipping sqrt(c)||u|| <= r_max (W2500-0023). */
void wubu_gyro_norm_clip(double c, double r_max, const double *u, double *out, size_t d)
{
    if (r_max <= 0.0 || c <= 0.0) {
        if (out != u) memcpy(out, u, d * sizeof(double));
        return;
    }
    double nsq = wubu_vec_norm_sq(u, d);
    double max_norm = r_max / sqrt(c);
    if (nsq <= max_norm * max_norm || nsq < 1e-24) {
        if (out != u) memcpy(out, u, d * sizeof(double));
        return;
    }
    double scale = max_norm / sqrt(nsq);
    for (size_t i = 0; i < d; i++) out[i] = scale * u[i];
}

void wubu_gyro_norm_clip_bwd(double c, double r_max, const double *u, const double *dy,
                             double *du_out, double *dc_out, size_t d)
{
    if (r_max <= 0.0 || c <= 0.0) {
        memcpy(du_out, dy, d * sizeof(double));
        if (dc_out) *dc_out = 0.0;
        return;
    }
    double nsq = wubu_vec_norm_sq(u, d);
    double max_norm = r_max / sqrt(c);
    if (nsq <= max_norm * max_norm || nsq < 1e-24) {
        memcpy(du_out, dy, d * sizeof(double));
        if (dc_out) *dc_out = 0.0;
        return;
    }
    double n = sqrt(nsq);
    double s = max_norm / n;
    double dot = wubu_vec_dot(dy, u, d);
    double inv_nsq = 1.0 / nsq;
    for (size_t i = 0; i < d; i++) {
        du_out[i] = s * (dy[i] - (dot * inv_nsq) * u[i]);
    }
    if (dc_out) {
        *dc_out = -0.5 * (s / c) * dot;
    }
}

/* Exact closed-form Thomas gyration gyr[u, v]w (orthogonal on R^d for all w):
 *   A = -c^2 <u,w> ||v||^2 + c <v,w> + 2 c^2 <u,v> <v,w>
 *   B = -c^2 <v,w> ||u||^2 - c <u,w>
 *   D = 1 + 2 c <u,v> + c^2 ||u||^2 ||v||^2
 *   gyr[u,v]w = w + 2 * (A * u + B * v) / D
 */
void wubu_thomas_gyration(double c, const double *u, const double *v, const double *w, double *out, size_t d)
{
    double uu = wubu_vec_norm_sq(u, d);
    double vv = wubu_vec_norm_sq(v, d);
    double uv = wubu_vec_dot(u, v, d);
    double uw = wubu_vec_dot(u, w, d);
    double vw = wubu_vec_dot(v, w, d);

    double c2 = c * c;
    double A  = -c2 * uw * vv + c * vw + 2.0 * c2 * uv * vw;
    double B  = -c2 * vw * uu - c * uw;
    double D  = 1.0 + 2.0 * c * uv + c2 * uu * vv;
    if (D < 1e-8) D = 1e-8;
    double invD = 2.0 / D;

    for (size_t i = 0; i < d; i++) {
        out[i] = w[i] + invD * (A * u[i] + B * v[i]);
    }
}

void wubu_exp_map_zero(double c, const double *v, double *out, size_t d)
{
    if (!(c > 0.0)) {
        if (!v || !out) return;
        memcpy(out, v, d * sizeof(double));
        return;
    }
    double sc = sqrt(c);
    double n2 = wubu_vec_norm_sq(v, d);
    double n  = sqrt(n2);
    if (n < 1e-12) {
        memcpy(out, v, d * sizeof(double));
        return;
    }
    double factor;
    factor = hyp_tanh_over_u(sc * n);
    size_t i = 0;
#if defined(__AVX512F__)
    __m512d vf = _mm512_set1_pd(factor);
    for (; i + 7u < d; i += 8u) {
        _mm512_storeu_pd(out + i, _mm512_mul_pd(vf, _mm512_loadu_pd(v + i)));
    }
#elif defined(__AVX2__) && defined(__FMA__)
    __m256d vf = _mm256_set1_pd(factor);
    for (; i + 3u < d; i += 4u) {
        _mm256_storeu_pd(out + i, _mm256_mul_pd(vf, _mm256_loadu_pd(v + i)));
    }
#endif
    for (; i < d; i++) out[i] = factor * v[i];
}

void wubu_log_map_zero(double c, const double *y, double *out, size_t d)
{
    if (!(c > 0.0)) {
        if (!y || !out) return;
        memcpy(out, y, d * sizeof(double));
        return;
    }
    double sc = sqrt(c);
    double n  = sqrt(wubu_vec_norm_sq(y, d));
    if (n < 1e-12) {
        memcpy(out, y, d * sizeof(double));
        return;
    }
    double arg = sc * n;
    if (arg >= 1.0 - 1e-12) arg = 1.0 - 1e-12;
    double factor = hyp_atanh_over_u(arg);
    size_t i = 0;
#if defined(__AVX512F__)
    __m512d vf = _mm512_set1_pd(factor);
    for (; i + 7u < d; i += 8u) {
        _mm512_storeu_pd(out + i, _mm512_mul_pd(vf, _mm512_loadu_pd(y + i)));
    }
#elif defined(__AVX2__) && defined(__FMA__)
    __m256d vf = _mm256_set1_pd(factor);
    for (; i + 3u < d; i += 4u) {
        _mm256_storeu_pd(out + i, _mm256_mul_pd(vf, _mm256_loadu_pd(y + i)));
    }
#endif
    for (; i < d; i++) out[i] = factor * y[i];
}

/* Exact non-origin exp_x^c(v) = x (+)_c ( tanh(sqrt(c) * lambda_x * ||v|| / 2) * v / (sqrt(c) * ||v||) ) */
void wubu_exp_map_x(double c, const double *x, const double *v, double *out, size_t d)
{
    if (!(c > 0.0)) {
        for (size_t i = 0; i < d; i++) out[i] = x[i] + v[i];
        return;
    }
    double sc = sqrt(c);
    double nv = sqrt(wubu_vec_norm_sq(v, d));
    if (nv < 1e-12) {
        memcpy(out, x, d * sizeof(double));
        return;
    }
    double lam_x = wubu_conformal_factor(c, x, d);
    double coeff = 0.5 * lam_x * hyp_tanh_over_u(0.5 * sc * lam_x * nv);
    double stack_tmp[256] = {0};
    double *second = (d <= 256u) ? stack_tmp : (double *)malloc(d * sizeof(double));
    if (!second) return;
    for (size_t i = 0; i < d; i++) second[i] = coeff * v[i];
    wubu_mobius_add(c, x, second, out, d);
    if (second != stack_tmp) free(second);
}

/* Exact non-origin log_x^c(y) = (2 / (sqrt(c) * lambda_x)) * atanh(sqrt(c) * ||u||) * (u / ||u||),
 * where u = (-x) (+)_c y */
void wubu_log_map_x(double c, const double *x, const double *y, double *out, size_t d)
{
    if (!(c > 0.0)) {
        for (size_t i = 0; i < d; i++) out[i] = y[i] - x[i];
        return;
    }
    double stack_nx[256] = {0}, stack_u[256] = {0};
    double *neg_x = (d <= 256u) ? stack_nx : (double *)malloc(d * sizeof(double));
    double *u     = (d <= 256u) ? stack_u  : (double *)malloc(d * sizeof(double));
    if (!neg_x || !u) {
        if (neg_x != stack_nx) free(neg_x);
        if (u != stack_u) free(u);
        return;
    }
    for (size_t i = 0; i < d; i++) neg_x[i] = -x[i];
    wubu_mobius_add(c, neg_x, y, u, d);

    double sc = sqrt(c);
    double nu = sqrt(wubu_vec_norm_sq(u, d));
    double lam_x = wubu_conformal_factor(c, x, d);
    double arg = sc * nu;
    if (arg >= 1.0 - 1e-12) arg = 1.0 - 1e-12;
    double coeff = (2.0 / lam_x) * hyp_atanh_over_u(arg);
    for (size_t i = 0; i < d; i++) out[i] = coeff * u[i];
    if (neg_x != stack_nx) free(neg_x);
    if (u != stack_u) free(u);
}

/* Exact parallel transport P_{x->y}(v) = (lambda_x / lambda_y) * gyr[y, -x] v */
void wubu_parallel_transport(double c, const double *x, const double *y, const double *v, double *out, size_t d)
{
    if (d == 0) return;
    double stack_nx[256];
    double *neg_x = (d <= 256u) ? stack_nx : (double *)malloc(d * sizeof(double));
    if (!neg_x) return;
    for (size_t i = 0; i < d; i++) neg_x[i] = -x[i];

    wubu_thomas_gyration(c, y, neg_x, v, out, d);
    double ratio = wubu_conformal_factor(c, x, d) / wubu_conformal_factor(c, y, d);
    for (size_t i = 0; i < d; i++) out[i] *= ratio;

    if (neg_x != stack_nx) free(neg_x);
}

double wubu_poincare_dist(double c, const double *x, const double *y, size_t d)
{
    double diff_sq = 0.0;
    for (size_t i = 0; i < d; i++) {
        double di = x[i] - y[i];
        diff_sq += di * di;
    }
    if (!(c > 0.0)) return sqrt(diff_sq);
    double xx = wubu_vec_norm_sq(x, d);
    double yy = wubu_vec_norm_sq(y, d);
    double d1 = 1.0 - c * xx;
    double d2 = 1.0 - c * yy;
    if (d1 < 1e-12) d1 = 1e-12;
    if (d2 < 1e-12) d2 = 1e-12;
    double delta = 2.0 * c * diff_sq / (d1 * d2);
    return (1.0 / sqrt(c)) * hyp_acosh1p(delta);
}

/* Exact analytic gradient of wubu_poincare_dist w.r.t. x, y and c.
 * `dL_dd` is the scalar upstream derivative dL/d(distance). */
double wubu_poincare_dist_bwd(double c, const double *x, const double *y,
                              double dL_dd, double *grad_x, double *grad_y,
                              double *dc_out, size_t d)
{
    double xx = wubu_vec_norm_sq(x, d);
    double yy = wubu_vec_norm_sq(y, d);
    double diff_sq = 0.0;
    for (size_t i = 0; i < d; i++) {
        double di = x[i] - y[i];
        diff_sq += di * di;
    }
    if (!(c > 0.0)) {
        double n = sqrt(diff_sq);
        double inv_n = (n > 0.0) ? (1.0 / n) : 0.0;
        for (size_t i = 0; i < d; i++) {
            double g = dL_dd * inv_n * (x[i] - y[i]);
            if (grad_x) grad_x[i] = g;
            if (grad_y) grad_y[i] = -g;
        }
        if (dc_out) *dc_out = 0.0;
        return n;
    }
    double A = 1.0 - c * xx;
    double B = 1.0 - c * yy;
    if (A < 1e-15) A = 1e-15;
    if (B < 1e-15) B = 1e-15;
    double delta = 2.0 * c * diff_sq / (A * B);
    if (delta < 0.0) delta = 0.0;
    double sc = sqrt(c);
    double dist = hyp_acosh1p(delta) / sc;

    double sinh_b = sqrt(delta * (delta + 2.0));
    double inv_denom = (sinh_b > 1e-15) ? (dL_dd / (sc * sinh_b)) : 0.0;
    double cr = 4.0 * c * inv_denom / (A * B);
    double cx = 2.0 * c * delta * inv_denom / A;
    double cy = 2.0 * c * delta * inv_denom / B;
    for (size_t i = 0; i < d; i++) {
        double di = x[i] - y[i];
        if (grad_x) grad_x[i] = cr * di + cx * x[i];
        if (grad_y) grad_y[i] = -cr * di + cy * y[i];
    }
    if (dc_out) {
        double ddelta_dc = delta * (1.0 / c + xx / A + yy / B);
        *dc_out = inv_denom * ddelta_dc - dL_dd * dist / (2.0 * c);
    }
    return dist;
}

/* Exact Einstein midpoint in Klein coordinates mapped back to Poincare ball */
void wubu_einstein_midpoint_poincare(double c,
                                     const double *const *points,
                                     const double *weights,
                                     int num_points,
                                     double *out,
                                     size_t d)
{
    if (!points || num_points <= 0 || !out || d == 0) return;
    double *k_acc = (double *)calloc(d, sizeof(double));
    if (!k_acc) return;
    double denom = 0.0;

    for (int p = 0; p < num_points; p++) {
        const double *x = points[p];
        double xx = wubu_vec_norm_sq(x, d);
        double w  = weights ? weights[p] : 1.0;
        /* Poincare -> Klein: k = 2*x / (1 + c*||x||^2) */
        double pk_scale = 2.0 / (1.0 + c * xx);
        /* Lorentz factor gamma = 1 / sqrt(1 - c*||k||^2) = (1 + c*||x||^2) / (1 - c*||x||^2) */
        double one_minus = 1.0 - c * xx;
        if (one_minus < 1e-12) one_minus = 1e-12;
        double gamma = (1.0 + c * xx) / one_minus;
        double wg = w * gamma;
        denom += wg;
        for (size_t i = 0; i < d; i++) {
            k_acc[i] += wg * (pk_scale * x[i]);
        }
    }

    if (fabs(denom) < 1e-15) denom = 1e-15;
    for (size_t i = 0; i < d; i++) k_acc[i] /= denom;

    /* Klein -> Poincare: x = k / (1 + sqrt(1 - c*||k||^2)) */
    double kk = wubu_vec_norm_sq(k_acc, d);
    double inside = 1.0 - c * kk;
    if (inside < 1e-15) inside = 1e-15;
    double kp_scale = 1.0 / (1.0 + sqrt(inside));
    for (size_t i = 0; i < d; i++) out[i] = kp_scale * k_acc[i];
    wubu_ball_project(c, out, d, WUBU_BALL_EPS);

    free(k_acc);
}

/* Exact Mobius matrix-vector product M (x)_c x */
void wubu_mobius_matvec(double c, const double *M, const double *x, double *out, size_t out_d, size_t in_d)
{
    double stack_z[256];
    double *z = (out_d <= 256u) ? stack_z : (double *)malloc(out_d * sizeof(double));
    if (!z) return;

    for (size_t r = 0; r < out_d; r++) {
        double sum = 0.0;
        const double *row = &M[r * in_d];
        for (size_t j = 0; j < in_d; j++) sum += row[j] * x[j];
        z[r] = sum;
    }

    if (!(c > 0.0)) {
        memcpy(out, z, out_d * sizeof(double));
        if (z != stack_z) free(z);
        return;
    }

    double sc = sqrt(c);
    double nx = sqrt(wubu_vec_norm_sq(x, in_d));
    double nz = sqrt(wubu_vec_norm_sq(z, out_d));

    double ux = sc * nx;
    if (ux >= 1.0 - 1e-12) ux = 1.0 - 1e-12;
    double axu = hyp_atanh_over_u(ux);
    double alpha = sc * nz * axu;
    double f = hyp_tanh_over_u(alpha) * axu;
    for (size_t r = 0; r < out_d; r++) out[r] = f * z[r];

    if (z != stack_z) free(z);
}

void wubu_shell_transition(const WuBuBallShell *from,
                           const WuBuBallShell *to,
                           const double *R_opt,
                           const double *x_in,
                           double *x_out)
{
    double ratio = to->s / from->s; /* sqrt(c_from / c_to) */
    size_t copy_d = (from->dim < to->dim) ? from->dim : to->dim;
    double stack_tmp[256];
    double *scaled = (to->dim <= 256u) ? stack_tmp : (double *)malloc(to->dim * sizeof(double));
    if (!scaled) return;

    for (size_t i = 0; i < copy_d; i++) scaled[i] = ratio * x_in[i];
    for (size_t i = copy_d; i < to->dim; i++) scaled[i] = 0.0;

    if (R_opt) {
        for (size_t r = 0; r < to->dim; r++) {
            double s = 0.0;
            const double *row = &R_opt[r * to->dim];
            for (size_t j = 0; j < to->dim; j++) s += row[j] * scaled[j];
            x_out[r] = s;
        }
    } else {
        memcpy(x_out, scaled, to->dim * sizeof(double));
    }
    if (to->dim < from->dim) {
        wubu_ball_project(to->c, x_out, to->dim, WUBU_BALL_EPS);
    }
    if (scaled != stack_tmp) free(scaled);
}

/* ---------------- Exact Analytical Backward Passes ---------------- */

void wubu_exp_map_zero_bwd(double c, const double *v, const double *dy,
                           double *dv_out, double *dc_out, size_t d)
{
    if (!(c > 0.0)) {
        memcpy(dv_out, dy, d * sizeof(double));
        if (dc_out) *dc_out = 0.0;
        return;
    }
    double sc = sqrt(c);
    double r  = sqrt(wubu_vec_norm_sq(v, d));
    if (r < 1e-8) {
        memcpy(dv_out, dy, d * sizeof(double));
        if (dc_out) *dc_out = 0.0;
        return;
    }
    double u     = sc * r;
    double g     = hyp_tanh_over_u(u);
    double gp    = hyp_tanh_over_u_deriv(u);
    double dot   = wubu_vec_dot(dy, v, d);

    double coef = (gp * sc / r) * dot;
    for (size_t i = 0; i < d; i++) {
        dv_out[i] = g * dy[i] + coef * v[i];
    }
    if (dc_out) *dc_out = gp * (r / (2.0 * sc)) * dot;
}

void wubu_log_map_zero_bwd(double c, const double *y, const double *dv,
                           double *dy_out, double *dc_out, size_t d)
{
    if (!(c > 0.0)) {
        memcpy(dy_out, dv, d * sizeof(double));
        if (dc_out) *dc_out = 0.0;
        return;
    }
    double sc = sqrt(c);
    double r  = sqrt(wubu_vec_norm_sq(y, d));
    if (r < 1e-8) {
        memcpy(dy_out, dv, d * sizeof(double));
        if (dc_out) *dc_out = 0.0;
        return;
    }
    double u = sc * r;
    if (u >= 1.0 - 1e-10) u = 1.0 - 1e-10;
    double h   = hyp_atanh_over_u(u);
    double hp  = hyp_atanh_over_u_deriv(u);
    double dot = wubu_vec_dot(dv, y, d);

    double coef = (hp * sc / r) * dot;
    for (size_t i = 0; i < d; i++) {
        dy_out[i] = h * dv[i] + coef * y[i];
    }
    if (dc_out) *dc_out = hp * (r / (2.0 * sc)) * dot;
}

/* Exact analytical backward for non-origin exp_x^c(v) (W2500-0056). */
void wubu_exp_map_x_bwd(double c, const double *x, const double *v, const double *dy,
                        double *dx_out, double *dv_out, double *dc_out, size_t d)
{
    if (!(c > 0.0)) {
        for (size_t i = 0; i < d; i++) {
            dx_out[i] = dy[i];
            dv_out[i] = dy[i];
        }
        if (dc_out) *dc_out = 0.0;
        return;
    }
    double sc = sqrt(c);
    double nv = sqrt(wubu_vec_norm_sq(v, d));
    if (nv < 1e-12) {
        memcpy(dx_out, dy, d * sizeof(double));
        memcpy(dv_out, dy, d * sizeof(double));
        if (dc_out) *dc_out = 0.0;
        return;
    }
    double xx = wubu_vec_norm_sq(x, d);
    double denom = 1.0 - c * xx;
    if (denom < 1e-12) denom = 1e-12;
    double lam_x = 2.0 / denom;
    double u = 0.5 * sc * lam_x * nv;
    double th = tanh(u);
    double sech2 = 1.0 - th * th;
    double coeff = th / (sc * nv);

    double stack_s[256] = {0}, stack_ds[256] = {0}, stack_dxm[256] = {0};
    double *s   = (d <= 256u) ? stack_s   : (double *)malloc(d * sizeof(double));
    double *ds  = (d <= 256u) ? stack_ds  : (double *)malloc(d * sizeof(double));
    double *dxm = (d <= 256u) ? stack_dxm : (double *)malloc(d * sizeof(double));
    if (!s || !ds || !dxm) {
        if (s != stack_s) free(s);
        if (ds != stack_ds) free(ds);
        if (dxm != stack_dxm) free(dxm);
        return;
    }
    for (size_t i = 0; i < d; i++) s[i] = coeff * v[i];
    double dc_m = 0.0;
    wubu_mobius_add_bwd(c, x, s, dy, dxm, ds, &dc_m, d);

    double d_coeff = wubu_vec_dot(ds, v, d);
    double d_th = d_coeff / (sc * nv);
    double d_u = d_th * sech2;
    double d_lam_x = d_u * (0.5 * sc * nv);
    double d_nv = d_u * (0.5 * sc * lam_x) - d_coeff * coeff / nv;
    double d_sc = d_u * (0.5 * lam_x * nv) - d_coeff * coeff / sc;

    double nv_coef = d_nv / nv;
    double x_coef = d_lam_x * lam_x * lam_x * c;
    for (size_t i = 0; i < d; i++) {
        dv_out[i] = coeff * ds[i] + nv_coef * v[i];
        dx_out[i] = dxm[i] + x_coef * x[i];
    }
    if (dc_out) {
        double dc_lam = d_lam_x * 0.5 * lam_x * lam_x * xx;
        *dc_out = dc_m + d_sc / (2.0 * sc) + dc_lam;
    }
    if (s != stack_s) free(s);
    if (ds != stack_ds) free(ds);
    if (dxm != stack_dxm) free(dxm);
}

void wubu_mobius_add_bwd(double c, const double *u, const double *v, const double *dy,
                         double *du_out, double *dv_out, double *dc_out, size_t d)
{
    double uu = wubu_vec_norm_sq(u, d);
    double vv = wubu_vec_norm_sq(v, d);
    double uv = wubu_vec_dot(u, v, d);

    double A = 1.0 + 2.0 * c * uv + c * vv;
    double B = 1.0 - c * uu;
    double D = 1.0 + 2.0 * c * uv + c * c * uu * vv;
    if (D < 1e-8) D = 1e-8;
    double invD = 1.0 / D;

    double gu = 0.0, gv = 0.0, gy = 0.0;
    for (size_t i = 0; i < d; i++) {
        double gi = dy[i] * invD;
        double yi = (A * u[i] + B * v[i]) * invD;
        gu += gi * u[i];
        gv += gi * v[i];
        gy += gi * yi;
    }

    double dA = gu;
    double dB = gv;
    double dD = -gy;

    double duu = -c * dB + c * c * vv * dD;
    double dvv =  c * dA + c * c * uu * dD;
    double duv = 2.0 * c * dA + 2.0 * c * dD;

    for (size_t i = 0; i < d; i++) {
        double gi = dy[i] * invD;
        du_out[i] = A * gi + 2.0 * duu * u[i] + duv * v[i];
        dv_out[i] = B * gi + 2.0 * dvv * v[i] + duv * u[i];
    }
    if (dc_out) {
        *dc_out = (2.0 * uv + vv) * dA - uu * dB + (2.0 * uv + 2.0 * c * uu * vv) * dD;
    }
}

/* Exact analytic backward of the conformal factor lambda_c(x) = 2/(1 - c||x||^2). */
void wubu_conformal_factor_bwd(double c, const double *x, double dlam,
                               double *dx_out, double *dc_out, size_t d)
{
    double xx = wubu_vec_norm_sq(x, d);
    double denom = 1.0 - c * xx;
    if (denom < 1e-15) denom = 1e-15;
    double lam = 2.0 / denom;
    if (dx_out) {
        double coef = dlam * c * lam * lam;
        for (size_t i = 0; i < d; i++) dx_out[i] = coef * x[i];
    }
    if (dc_out) *dc_out = dlam * 0.5 * lam * lam * xx;
}

/* Exact analytic backward of Thomas gyration gyr[u,v]w (all three vector args + c). */
void wubu_thomas_gyration_bwd(double c, const double *u, const double *v, const double *w,
                              const double *dy, double *du_out, double *dv_out,
                              double *dw_out, double *dc_out, size_t d)
{
    double uu = wubu_vec_norm_sq(u, d);
    double vv = wubu_vec_norm_sq(v, d);
    double uv = wubu_vec_dot(u, v, d);
    double uw = wubu_vec_dot(u, w, d);
    double vw = wubu_vec_dot(v, w, d);
    double c2 = c * c;
    double A = -c2 * uw * vv + c * vw + 2.0 * c2 * uv * vw;
    double B = -c2 * vw * uu - c * uw;
    double D = 1.0 + 2.0 * c * uv + c2 * uu * vv;
    if (D < 1e-12) D = 1e-12;
    double invD = 1.0 / D;

    double dA = 0.0, dB = 0.0, dD = 0.0, dy_dot_q = 0.0;
    for (size_t i = 0; i < d; i++) {
        double qi = A * u[i] + B * v[i];
        double dq = 2.0 * dy[i] * invD;
        dA += dq * u[i];
        dB += dq * v[i];
        dy_dot_q += dy[i] * qi;
    }
    dD = -2.0 * dy_dot_q * invD * invD;

    double d_uw = dA * (-c2 * vv) + dB * (-c);
    double d_vw = dA * (c + 2.0 * c2 * uv) + dB * (-c2 * uu);
    double d_uv = dA * (2.0 * c2 * vw) + dD * (2.0 * c);
    double d_uu = dB * (-c2 * vw) + dD * (c2 * vv);
    double d_vv = dA * (-c2 * uw) + dD * (c2 * uu);

    for (size_t i = 0; i < d; i++) {
        double dq = 2.0 * dy[i] * invD;
        du_out[i] = dq * A + 2.0 * d_uu * u[i] + d_uv * v[i] + d_uw * w[i];
        dv_out[i] = dq * B + 2.0 * d_vv * v[i] + d_uv * u[i] + d_vw * w[i];
        dw_out[i] = dy[i] + d_uw * u[i] + d_vw * v[i];
    }
    if (dc_out) {
        double dA_dc = -2.0 * c * uw * vv + vw + 4.0 * c * uv * vw;
        double dB_dc = -2.0 * c * vw * uu - uw;
        double dD_dc = 2.0 * uv + 2.0 * c * uu * vv;
        *dc_out = dA * dA_dc + dB * dB_dc + dD * dD_dc;
    }
}

/* Exact analytic backward of parallel transport P_{x->y}(v) = (lam_x/lam_y) gyr[y,-x]v. */
void wubu_parallel_transport_bwd(double c, const double *x, const double *y,
                                 const double *v, const double *dy,
                                 double *dx_out, double *dy_out,
                                 double *dv_out, double *dc_out, size_t d)
{
    double stack_nx[256] = {0}, stack_g[256] = {0};
    double *neg_x = (d <= 256u) ? stack_nx : (double *)malloc(d * sizeof(double));
    double *g     = (d <= 256u) ? stack_g  : (double *)malloc(d * sizeof(double));
    if (!neg_x || !g) {
        if (neg_x != stack_nx) free(neg_x);
        if (g != stack_g) free(g);
        return;
    }
    for (size_t i = 0; i < d; i++) neg_x[i] = -x[i];
    wubu_thomas_gyration(c, y, neg_x, v, g, d);
    double lam_x = wubu_conformal_factor(c, x, d);
    double lam_y = wubu_conformal_factor(c, y, d);
    double ratio = lam_x / lam_y;

    double dratio = 0.0;
    for (size_t i = 0; i < d; i++) dratio += dy[i] * g[i];
    double dlam_x = dratio / lam_y;
    double dlam_y = -dratio * lam_x / (lam_y * lam_y);

    double *dg = (double *)calloc(d, sizeof(double));
    if (!dg) { free(neg_x); free(g); return; }
    for (size_t i = 0; i < d; i++) dg[i] = ratio * dy[i];

    double *dneg = (double *)calloc(d, sizeof(double));
    double *dv_g = (double *)calloc(d, sizeof(double));
    if (!dneg || !dv_g) { free(dg); free(dneg); free(dv_g); free(neg_x); free(g); return; }
    double dc_g = 0.0;
    wubu_thomas_gyration_bwd(c, y, neg_x, v, dg, dy_out, dneg, dv_g, &dc_g, d);

    for (size_t i = 0; i < d; i++) {
        dx_out[i] = -dneg[i] + dlam_x * c * lam_x * lam_x * x[i];
        dy_out[i] += dlam_y * c * lam_y * lam_y * y[i];
        dv_out[i] = dv_g[i];
    }
    if (dc_out) {
        *dc_out = dc_g
                + dlam_x * 0.5 * lam_x * lam_x * wubu_vec_norm_sq(x, d)
                + dlam_y * 0.5 * lam_y * lam_y * wubu_vec_norm_sq(y, d);
    }
    free(dg); free(dneg); free(dv_g);
    if (neg_x != stack_nx) free(neg_x);
    if (g != stack_g) free(g);
}

/* Exact analytic backward of log_x^c(y): reverse of the exp_x chain. */
void wubu_log_map_x_bwd(double c, const double *x, const double *y, const double *dv,
                        double *dx_out, double *dy_out, double *dc_out, size_t d)
{
    if (!(c > 0.0)) {
        for (size_t i = 0; i < d; i++) {
            dx_out[i] = -dv[i];
            dy_out[i] = dv[i];
        }
        if (dc_out) *dc_out = 0.0;
        return;
    }
    double stack_nx[256] = {0}, stack_u[256] = {0};
    double *neg_x = (d <= 256u) ? stack_nx : (double *)malloc(d * sizeof(double));
    double *u     = (d <= 256u) ? stack_u  : (double *)malloc(d * sizeof(double));
    if (!neg_x || !u) {
        if (neg_x != stack_nx) free(neg_x);
        if (u != stack_u) free(u);
        return;
    }
    for (size_t i = 0; i < d; i++) neg_x[i] = -x[i];
    wubu_mobius_add(c, neg_x, y, u, d);

    double sc = sqrt(c);
    double nu = sqrt(wubu_vec_norm_sq(u, d));
    double lam_x = wubu_conformal_factor(c, x, d);
    double arg = sc * nu;
    if (arg >= 1.0 - 1e-12) arg = 1.0 - 1e-12;
    double h   = hyp_atanh_over_u(arg);
    double hp  = hyp_atanh_over_u_deriv(arg);
    double k   = (2.0 / lam_x) * h;

    double dot = wubu_vec_dot(dv, u, d);
    double dL_dk = dot;
    double dL_dlam = -dot * k / lam_x;
    double dL_dnu = dL_dk * (2.0 / lam_x) * hp * sc;
    double dL_dsc = dL_dk * (2.0 / lam_x) * hp * nu;

    double nu_coef = (nu > 1e-300) ? (dL_dnu / nu) : 0.0;
    double *du = (double *)calloc(d, sizeof(double));
    if (!du) { if (neg_x != stack_nx) free(neg_x); if (u != stack_u) free(u); return; }
    for (size_t i = 0; i < d; i++) du[i] = k * dv[i] + nu_coef * u[i];

    double *dneg = (double *)calloc(d, sizeof(double));
    if (!dneg) { free(du); if (neg_x != stack_nx) free(neg_x); if (u != stack_u) free(u); return; }
    double dc_mob = 0.0;
    wubu_mobius_add_bwd(c, neg_x, y, du, dneg, dy_out, &dc_mob, d);
    for (size_t i = 0; i < d; i++) dx_out[i] = -dneg[i] + dL_dlam * c * lam_x * lam_x * x[i];
    if (dc_out) {
        *dc_out = dc_mob + dL_dsc / (2.0 * sc)
                + dL_dlam * 0.5 * lam_x * lam_x * wubu_vec_norm_sq(x, d);
    }
    free(du); free(dneg);
    if (neg_x != stack_nx) free(neg_x);
    if (u != stack_u) free(u);
}

/* Smooth C1 radial barrier into the Poincare ball B_c^d and its exact Jacobian. */
void wubu_ball_barrier(double c, double eps, const double *x, double *out, size_t d)
{
    if (!x || !out || d == 0u) return;
    if (!(c > 0.0) || !(eps > 0.0) || !(eps < 1.0)) {
        if (out != x) memcpy(out, x, d * sizeof(double));
        return;
    }
    double t = sqrt(c * wubu_vec_norm_sq(x, d));
    double g = hyp_barrier_scale(t, eps, NULL);
    for (size_t i = 0; i < d; i++) out[i] = g * x[i];
}

void wubu_ball_barrier_bwd(double c, double eps, const double *x, const double *dy,
                           double *dx_out, double *dc_out, size_t d)
{
    if (!x || !dy || !dx_out || d == 0u) return;
    if (!(c > 0.0) || !(eps > 0.0) || !(eps < 1.0)) {
        memcpy(dx_out, dy, d * sizeof(double));
        if (dc_out) *dc_out = 0.0;
        return;
    }
    double nsq = wubu_vec_norm_sq(x, d);
    double t = sqrt(c * nsq);
    double dg = 0.0;
    double g = hyp_barrier_scale(t, eps, &dg);
    double dot = wubu_vec_dot(dy, x, d);
    double coef = (t > 0.0) ? (dg * c / t) * dot : 0.0;
    for (size_t i = 0; i < d; i++) dx_out[i] = g * dy[i] + coef * x[i];
    if (dc_out) {
        double dtdc = (t > 0.0) ? (t / (2.0 * c)) : 0.0;
        *dc_out = dot * dg * dtdc;
    }
}

void wubu_mobius_matvec_bwd(double c, const double *M, const double *x, const double *dy,
                            double *dM_acc, double *dx_out, double *dc_out,
                            size_t out_d, size_t in_d)
{
    double stack_z[256], stack_dz[256];
    double *z  = (out_d <= 256u) ? stack_z  : (double *)malloc(out_d * sizeof(double));
    double *dz = (out_d <= 256u) ? stack_dz : (double *)malloc(out_d * sizeof(double));
    if (!z || !dz) {
        if (z != stack_z) free(z);
        if (dz != stack_dz) free(dz);
        return;
    }

    for (size_t r = 0; r < out_d; r++) {
        double sum = 0.0;
        const double *row = &M[r * in_d];
        for (size_t j = 0; j < in_d; j++) sum += row[j] * x[j];
        z[r] = sum;
    }

    if (!(c > 0.0)) {
        if (dx_out) memset(dx_out, 0, in_d * sizeof(double));
        for (size_t r = 0; r < out_d; r++) {
            for (size_t j = 0; j < in_d; j++) {
                if (dM_acc) dM_acc[r * in_d + j] += dy[r] * x[j];
                if (dx_out) dx_out[j] += M[r * in_d + j] * dy[r];
            }
        }
        if (dc_out) *dc_out = 0.0;
        if (z != stack_z) free(z);
        if (dz != stack_dz) free(dz);
        return;
    }

    double sc = sqrt(c);
    double nx = sqrt(wubu_vec_norm_sq(x, in_d));
    double nz = sqrt(wubu_vec_norm_sq(z, out_d));

    double ux = sc * nx;
    if (ux >= 1.0 - 1e-12) ux = 1.0 - 1e-12;
    double axu  = hyp_atanh_over_u(ux);
    double axu_d = hyp_atanh_over_u_deriv(ux);
    double alpha = sc * nz * axu;
    double f    = hyp_tanh_over_u(alpha) * axu;
    double f_da = hyp_tanh_over_u_deriv(alpha);

    double d_coeff = wubu_vec_dot(dy, z, out_d);
    double d_alpha = d_coeff * axu * f_da;
    double d_ux    = d_coeff * hyp_tanh_over_u(alpha) * axu_d
                   + d_alpha * sc * nz * axu_d;
    double d_nz    = d_alpha * sc * axu;
    double d_sc    = d_alpha * nz * axu + d_ux * nx;
    double d_nx    = d_ux * sc;

    double z_coef = (nz > 1e-300) ? (d_nz / nz) : 0.0;
    for (size_t r = 0; r < out_d; r++) dz[r] = f * dy[r] + z_coef * z[r];

    double x_coef = (nx > 1e-300) ? (d_nx / nx) : 0.0;
    for (size_t j = 0; j < in_d; j++) dx_out[j] = x_coef * x[j];
    for (size_t r = 0; r < out_d; r++) {
        const double *row = &M[r * in_d];
        double dzr = dz[r];
        for (size_t j = 0; j < in_d; j++) {
            if (dM_acc) dM_acc[r * in_d + j] += dzr * x[j];
            dx_out[j] += row[j] * dzr;
        }
    }
    if (dc_out) *dc_out = d_sc / (2.0 * sc);

    if (z != stack_z) free(z);
    if (dz != stack_dz) free(dz);
}

/* ---------------- Learnable SO(d) Cayley Rotation ---------------- */

/* Solve L * X = RHS for d x d matrices using Gaussian elimination with partial pivoting. */
static int solve_linear_system(const double *L_in, const double *RHS_in, double *X_out, size_t d)
{
    double *M = (double *)malloc(d * d * sizeof(double));
    double *B = (double *)malloc(d * d * sizeof(double));
    if (!M || !B) { free(M); free(B); return -1; }
    memcpy(M, L_in, d * d * sizeof(double));
    memcpy(B, RHS_in, d * d * sizeof(double));

    for (size_t k = 0; k < d; k++) {
        size_t piv = k;
        double mx = fabs(M[k * d + k]);
        for (size_t i = k + 1; i < d; i++) {
            double v = fabs(M[i * d + k]);
            if (v > mx) { mx = v; piv = i; }
        }
        if (mx < 1e-14) { free(M); free(B); return -2; }
        if (piv != k) {
            for (size_t j = 0; j < d; j++) {
                double t1 = M[k * d + j]; M[k * d + j] = M[piv * d + j]; M[piv * d + j] = t1;
                double t2 = B[k * d + j]; B[k * d + j] = B[piv * d + j]; B[piv * d + j] = t2;
            }
        }
        double diag = M[k * d + k];
        for (size_t i = k + 1; i < d; i++) {
            double factor = M[i * d + k] / diag;
            if (factor == 0.0) continue;
            for (size_t j = k; j < d; j++) M[i * d + j] -= factor * M[k * d + j];
            for (size_t j = 0; j < d; j++) B[i * d + j] -= factor * B[k * d + j];
        }
    }

    for (size_t ii = d; ii > 0; ii--) {
        size_t i = ii - 1;
        double diag = M[i * d + i];
        for (size_t j = 0; j < d; j++) {
            double s = B[i * d + j];
            for (size_t k = i + 1; k < d; k++) s -= M[i * d + k] * X_out[k * d + j];
            X_out[i * d + j] = s / diag;
        }
    }

    free(M);
    free(B);
    return 0;
}

int wubu_cayley_so_forward(const double *P, double *R, size_t d)
{
    double *IpA = (double *)malloc(d * d * sizeof(double));
    double *ImA = (double *)malloc(d * d * sizeof(double));
    if (!IpA || !ImA) { free(IpA); free(ImA); return -1; }

    for (size_t i = 0; i < d; i++) {
        for (size_t j = 0; j < d; j++) {
            double a = 0.5 * (P[i * d + j] - P[j * d + i]);
            double eye = (i == j) ? 1.0 : 0.0;
            IpA[i * d + j] = eye + a;
            ImA[i * d + j] = eye - a;
        }
    }
    int rc = solve_linear_system(IpA, ImA, R, d);
    free(IpA);
    free(ImA);
    return rc;
}

/* Exact Cayley backward:
 *   A = 0.5*(P - P^T),  (I + A) R = (I - A)
 *   G = -(I + A)^{-T} * dR * (I + R)^T   (note (I + A)^T = I - A since A is skew!)
 *   dP += 0.5 * (G - G^T)
 */
int wubu_cayley_so_backward(const double *P, const double *R, const double *dR, double *dP_acc, size_t d)
{
    if (d == 0) return 0;
    double *ImA = (double *)calloc(d * d, sizeof(double));
    double *RHS = (double *)calloc(d * d, sizeof(double));
    double *G   = (double *)malloc(d * d * sizeof(double));
    if (!ImA || !RHS || !G) { free(ImA); free(RHS); free(G); return -1; }

    for (size_t i = 0; i < d; i++) {
        for (size_t j = 0; j < d; j++) {
            double a = 0.5 * (P[i * d + j] - P[j * d + i]);
            ImA[i * d + j] = ((i == j) ? 1.0 : 0.0) - a; /* (I + A)^T */
        }
    }

    /* RHS = -dR * (I + R)^T */
    for (size_t i = 0; i < d; i++) {
        for (size_t j = 0; j < d; j++) {
            double s = dR[i * d + j]; /* from I^T */
            for (size_t k = 0; k < d; k++) s += dR[i * d + k] * R[j * d + k];
            RHS[i * d + j] = -s;
        }
    }

    int rc = solve_linear_system(ImA, RHS, G, d);
    if (rc == 0) {
        for (size_t i = 0; i < d; i++) {
            for (size_t j = 0; j < d; j++) {
                dP_acc[i * d + j] += 0.5 * (G[i * d + j] - G[j * d + i]);
            }
        }
    }

    free(ImA);
    free(RHS);
    free(G);
    return rc;
}

double wubu_orthogonality_error(const double *R, size_t d)
{
    double err_sq = 0.0;
    for (size_t i = 0; i < d; i++) {
        for (size_t j = 0; j < d; j++) {
            double dot = 0.0;
            for (size_t k = 0; k < d; k++) dot += R[k * d + i] * R[k * d + j];
            double diff = dot - ((i == j) ? 1.0 : 0.0);
            err_sq += diff * diff;
        }
    }
    return sqrt(err_sq);
}

/* ---------------- Learnable Curvature Reparameterization ---------------- */

double wubu_curvature_from_raw(double alpha, double c_min)
{
    /* Switch at +-40 so the softplus approximation is exact to double
     * precision on both branches (this makes the inverse roundtrip exact). */
    double sp = (alpha > 40.0) ? alpha : ((alpha < -40.0) ? exp(alpha) : log1p(exp(alpha)));
    return sp + c_min;
}

double wubu_curvature_d_raw(double alpha)
{
    if (alpha >= 0.0) {
        double ez = exp(-alpha);
        return 1.0 / (1.0 + ez);
    }
    double ez = exp(alpha);
    return ez / (1.0 + ez);
}

double wubu_raw_from_curvature(double c, double c_min)
{
    double y = c - c_min;
    /* Keep the clamp tiny so the inverse of softplus stays recoverable down to
     * the subnormal curvature range (the old 1e-6 floor capped inverse alpha
     * at ~ -13.8 and silently distorted extreme-low-curvature configs). */
    if (!(y > 0.0)) y = 1e-300;
    if (y > 700.0) return y;
    return log(expm1(y));
}

/* ---------------- True Riemannian Adam with Parallel Transport ---------------- */

int wubu_radam_init(WuBuRAdamState *st, size_t dim)
{
    if (!st || dim == 0) return -1;
    memset(st, 0, sizeof(*st));
    st->dim   = dim;
    st->m     = (double *)calloc(dim, sizeof(double));
    if (!st->m) return -2;
    st->v     = 0.0;
    st->beta1 = 0.9;
    st->beta2 = 0.999;
    st->eps   = 1e-8;
    st->t     = 0;
    return 0;
}

void wubu_radam_destroy(WuBuRAdamState *st)
{
    if (!st) return;
    free(st->m);
    memset(st, 0, sizeof(*st));
}

void wubu_radam_step(WuBuRAdamState *st, double c, double *x, const double *euc_grad, double lr)
{
    if (!st || !x || !euc_grad) return;
    size_t d = st->dim;
    double stack_old[256], stack_gr[256], stack_step[256], stack_mt[256];
    double *x_old  = (d <= 256u) ? stack_old  : (double *)malloc(d * sizeof(double));
    double *g_riem = (d <= 256u) ? stack_gr   : (double *)malloc(d * sizeof(double));
    double *step_v = (d <= 256u) ? stack_step : (double *)malloc(d * sizeof(double));
    double *m_new  = (d <= 256u) ? stack_mt   : (double *)malloc(d * sizeof(double));
    if (!x_old || !g_riem || !step_v || !m_new) {
        if (x_old != stack_old) free(x_old);
        if (g_riem != stack_gr) free(g_riem);
        if (step_v != stack_step) free(step_v);
        if (m_new != stack_mt) free(m_new);
        return;
    }

    memcpy(x_old, x, d * sizeof(double));
    double lam = wubu_conformal_factor(c, x_old, d);
    double inv_lam_sq = 1.0 / (lam * lam); /* ((1 - c||x||^2)^2) / 4 */

    /* 1. Convert Euclidean gradient to Riemannian gradient g_R in T_x B_c^d */
    double g_riem_norm_sq = 0.0;
    for (size_t i = 0; i < d; i++) {
        g_riem[i] = inv_lam_sq * euc_grad[i];
        g_riem_norm_sq += g_riem[i] * g_riem[i];
    }
    /* Riemannian squared norm: ||g_R||_x^2 = lambda_x^2 * ||g_R||_E^2 */
    double g_norm_x_sq = (lam * lam) * g_riem_norm_sq;

    st->t++;
    double bc1 = 1.0 - pow(st->beta1, (double)st->t);
    double bc2 = 1.0 - pow(st->beta2, (double)st->t);

    /* 2. Moment updates in T_x B_c^d */
    for (size_t i = 0; i < d; i++) {
        st->m[i] = st->beta1 * st->m[i] + (1.0 - st->beta1) * g_riem[i];
    }
    /* W2500-0563: optional scalar-amortized second moment in the metric */
    double v_target = (st->normalise_v && d > 1u) ? (g_norm_x_sq / (double)d) : g_norm_x_sq;
    st->v = st->beta2 * st->v + (1.0 - st->beta2) * v_target;
    /* W2500-0545: AMSGrad max-of-variance envelope (opt-in for default parity) */
    if (st->v > st->v_max) st->v_max = st->v;
    double v_hat = st->use_amsgrad ? st->v_max : st->v;

    /* W2500-0562: RAdam variance rectification term r_t (opt-in for default parity) */
    double r_t = 1.0;
    if (st->rectify) {
        double rho_inf = 2.0 / (1.0 - st->beta2) - 1.0;
        double rho_t = rho_inf - 2.0 * (double)st->t * pow(st->beta2, (double)st->t) / bc2;
        if (rho_t > 4.0) {
            double num = (rho_t - 4.0) * (rho_t - 2.0) * rho_inf;
            double den = (rho_inf - 4.0) * (rho_inf - 2.0) * rho_t;
            if (den > 0.0 && num > 0.0) r_t = sqrt(num / den);
        }
    }

    double denom = sqrt(v_hat / bc2) + st->eps;
    double step_scale = -lr * r_t / (bc1 * denom);
    for (size_t i = 0; i < d; i++) step_v[i] = step_scale * st->m[i];

    /* 3. Exact non-origin exponential map retraction + strict interior ball projection (W2500-0541) */
    wubu_exp_map_x(c, x_old, step_v, x, d);
    wubu_ball_project(c, x, d, 1e-5);

    /* 4. Parallel transport first moment from T_{x_old} to T_{x_new} */
    wubu_parallel_transport(c, x_old, x, st->m, m_new, d);
    memcpy(st->m, m_new, d * sizeof(double));

    if (x_old != stack_old) free(x_old);
    if (g_riem != stack_gr) free(g_riem);
    if (step_v != stack_step) free(step_v);
    if (m_new != stack_mt) free(m_new);
}

/* ---------------- Wave 4B Hyperbolic & SIMD Primitives ---------------- */

void wubu_mobius_matvec_f32(double c, const float *M, const double *x,
                        size_t rows, size_t cols, double *out)
{
    if (!M || !x || !out || rows == 0u || cols == 0u) return;
    if (c <= 0.0) {
        for (size_t r = 0; r < rows; r++) {
            double s = 0.0;
            const float *mr = M + r * cols;
            for (size_t k = 0; k < cols; k++) s += (double)mr[k] * x[k];
            out[r] = s;
        }
        return;
    }
    double stack_v[128], stack_u[128];
    double *v = (cols <= 128u) ? stack_v : (double *)malloc(cols * sizeof(double));
    double *u = (rows <= 128u) ? stack_u : (double *)malloc(rows * sizeof(double));
    if (!v || !u) {
        if (v != stack_v) free(v);
        if (u != stack_u) free(u);
        return;
    }
    wubu_log_map_zero(c, x, v, cols);
    for (size_t r = 0; r < rows; r++) {
        double s = 0.0;
        const float *mr = M + r * cols;
        for (size_t k = 0; k < cols; k++) s += (double)mr[k] * v[k];
        u[r] = s;
    }
    wubu_exp_map_zero(c, u, out, rows);
    if (v != stack_v) free(v);
    if (u != stack_u) free(u);
}

void wubu_mobius_matvec_f32_bwd(double c, const float *M, const double *x,
                            const double *d_out, size_t rows, size_t cols,
                            double *dM_acc, double *dx_out)
{
    if (!M || !x || !d_out || rows == 0u || cols == 0u) return;
    if (c <= 0.0) {
        if (dx_out) memset(dx_out, 0, cols * sizeof(double));
        for (size_t r = 0; r < rows; r++) {
            const float *mr = M + r * cols;
            double dr = d_out[r];
            for (size_t k = 0; k < cols; k++) {
                if (dM_acc) dM_acc[r * cols + k] += dr * x[k];
                if (dx_out) dx_out[k] += (double)mr[k] * dr;
            }
        }
        return;
    }
    double stack_v[128], stack_u[128], stack_du[128], stack_dv[128];
    double *v  = (cols <= 128u) ? stack_v  : (double *)malloc(cols * sizeof(double));
    double *u  = (rows <= 128u) ? stack_u  : (double *)malloc(rows * sizeof(double));
    double *du = (rows <= 128u) ? stack_du : (double *)malloc(rows * sizeof(double));
    double *dv = (cols <= 128u) ? stack_dv : (double *)malloc(cols * sizeof(double));
    if (!v || !u || !du || !dv) {
        if (v  != stack_v)  free(v);
        if (u  != stack_u)  free(u);
        if (du != stack_du) free(du);
        if (dv != stack_dv) free(dv);
        return;
    }

    const double sc = sqrt(c);
    wubu_log_map_zero(c, x, v, cols);
    for (size_t r = 0; r < rows; r++) {
        double s = 0.0;
        const float *mr = M + r * cols;
        for (size_t k = 0; k < cols; k++) s += (double)mr[k] * v[k];
        u[r] = s;
    }

    /* 1. Exact backward of exp_0^c(u) = (tanh(sc*n)/(sc*n)) * u */
    double u_nsq = wubu_vec_norm_sq(u, rows);
    double u_n   = sqrt(u_nsq);
    if (u_n < 1e-12) {
        memcpy(du, d_out, rows * sizeof(double));
    } else {
        double t     = tanh(sc * u_n);
        double s     = t / (sc * u_n);
        double sech2 = 1.0 - t * t;
        double dot   = wubu_vec_dot(d_out, u, rows);
        double coeff = (sech2 - s) / u_nsq;
        for (size_t r = 0; r < rows; r++) {
            du[r] = s * d_out[r] + coeff * dot * u[r];
        }
    }

    /* 2. Linear backward u = M * v */
    memset(dv, 0, cols * sizeof(double));
    for (size_t r = 0; r < rows; r++) {
        const float *mr = M + r * cols;
        double dr = du[r];
        for (size_t k = 0; k < cols; k++) {
            if (dM_acc) dM_acc[r * cols + k] += dr * v[k];
            dv[k] += (double)mr[k] * dr;
        }
    }

    /* 3. Exact backward of log_0^c(x) = (atanh(sc*r)/(sc*r)) * x */
    if (dx_out) {
        double x_nsq = wubu_vec_norm_sq(x, cols);
        double x_n   = sqrt(x_nsq);
        if (x_n < 1e-12) {
            memcpy(dx_out, dv, cols * sizeof(double));
        } else {
            double arg = sc * x_n;
            if (arg > 1.0 - 1e-7) arg = 1.0 - 1e-7;
            double a     = atanh(arg) / arg;
            double d_inv = 1.0 / (1.0 - arg * arg);
            double dot   = wubu_vec_dot(dv, x, cols);
            double coeff = (d_inv - a) / x_nsq;
            for (size_t k = 0; k < cols; k++) {
                dx_out[k] = a * dv[k] + coeff * dot * x[k];
            }
        }
    }

    if (v  != stack_v)  free(v);
    if (u  != stack_u)  free(u);
    if (du != stack_du) free(du);
    if (dv != stack_dv) free(dv);
}

void wubu_exp_map_zero_f32_simd(float c, const float *v, float *out, size_t d)
{
    if (!v || !out || d == 0u) return;
    if (c <= 0.0f) {
        memcpy(out, v, d * sizeof(float));
        return;
    }
    float nsq = 0.0f;
    size_t i = 0;
#if defined(__AVX512F__)
    __m512 acc = _mm512_setzero_ps();
    for (; i + 15u < d; i += 16u) {
        __m512 vx = _mm512_loadu_ps(v + i);
        acc = _mm512_fmadd_ps(vx, vx, acc);
    }
    nsq += _mm512_reduce_add_ps(acc);
#elif defined(__AVX2__) && defined(__FMA__)
    __m256 acc = _mm256_setzero_ps();
    for (; i + 7u < d; i += 8u) {
        __m256 vx = _mm256_loadu_ps(v + i);
        acc = _mm256_fmadd_ps(vx, vx, acc);
    }
    __m128 lo = _mm256_castps256_ps128(acc);
    __m128 hi = _mm256_extractf128_ps(acc, 1);
    __m128 s4 = _mm_add_ps(lo, hi);
    __m128 s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    __m128 s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
    nsq += _mm_cvtss_f32(s1);
#endif
    for (; i < d; i++) nsq += v[i] * v[i];

    float n = sqrtf(nsq);
    if (n < 1e-7f) {
        memcpy(out, v, d * sizeof(float));
        return;
    }
    float sc = sqrtf(c);
    float arg = sc * n;
    float factor = tanhf(arg) / arg;
    i = 0;
#if defined(__AVX512F__)
    __m512 vf = _mm512_set1_ps(factor);
    for (; i + 15u < d; i += 16u) {
        _mm512_storeu_ps(out + i, _mm512_mul_ps(vf, _mm512_loadu_ps(v + i)));
    }
#elif defined(__AVX2__) && defined(__FMA__)
    __m256 vf = _mm256_set1_ps(factor);
    for (; i + 7u < d; i += 8u) {
        _mm256_storeu_ps(out + i, _mm256_mul_ps(vf, _mm256_loadu_ps(v + i)));
    }
#endif
    for (; i < d; i++) out[i] = factor * v[i];
}

void wubu_log_map_zero_f32_simd(float c, const float *x, float *out, size_t d)
{
    if (!x || !out || d == 0u) return;
    if (c <= 0.0f) {
        memcpy(out, x, d * sizeof(float));
        return;
    }
    float nsq = 0.0f;
    size_t i = 0;
#if defined(__AVX512F__)
    __m512 acc = _mm512_setzero_ps();
    for (; i + 15u < d; i += 16u) {
        __m512 vx = _mm512_loadu_ps(x + i);
        acc = _mm512_fmadd_ps(vx, vx, acc);
    }
    nsq += _mm512_reduce_add_ps(acc);
#elif defined(__AVX2__) && defined(__FMA__)
    __m256 acc = _mm256_setzero_ps();
    for (; i + 7u < d; i += 8u) {
        __m256 vx = _mm256_loadu_ps(x + i);
        acc = _mm256_fmadd_ps(vx, vx, acc);
    }
    __m128 lo = _mm256_castps256_ps128(acc);
    __m128 hi = _mm256_extractf128_ps(acc, 1);
    __m128 s4 = _mm_add_ps(lo, hi);
    __m128 s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    __m128 s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
    nsq += _mm_cvtss_f32(s1);
#endif
    for (; i < d; i++) nsq += x[i] * x[i];

    float n = sqrtf(nsq);
    if (n < 1e-7f) {
        memcpy(out, x, d * sizeof(float));
        return;
    }
    float sc = sqrtf(c);
    float arg = sc * n;
    if (arg > 1.0f - 1e-6f) arg = 1.0f - 1e-6f;
    float factor = atanhf(arg) / arg;
    i = 0;
#if defined(__AVX512F__)
    __m512 vf = _mm512_set1_ps(factor);
    for (; i + 15u < d; i += 16u) {
        _mm512_storeu_ps(out + i, _mm512_mul_ps(vf, _mm512_loadu_ps(x + i)));
    }
#elif defined(__AVX2__) && defined(__FMA__)
    __m256 vf = _mm256_set1_ps(factor);
    for (; i + 7u < d; i += 8u) {
        _mm256_storeu_ps(out + i, _mm256_mul_ps(vf, _mm256_loadu_ps(x + i)));
    }
#endif
    for (; i < d; i++) out[i] = factor * x[i];
}

void wubu_einstein_midpoint_heads(double c, const double *heads, const double *weights,
                                  size_t n_heads, size_t d_head, double *out)
{
    if (!heads || !out || n_heads == 0u || d_head == 0u) return;
    double stack_num[128];
    double *num = (d_head <= 128u) ? stack_num : (double *)calloc(d_head, sizeof(double));
    if (!num) return;
    if (d_head <= 128u) memset(num, 0, d_head * sizeof(double));

    double denom = 0.0;
    for (size_t h = 0; h < n_heads; h++) {
        const double *bh = heads + h * d_head;
        double w = weights ? weights[h] : (1.0 / (double)n_heads);
        double nsq = wubu_vec_norm_sq(bh, d_head);
        double om = 1.0 - c * nsq;
        if (om < 1e-7) om = 1e-7;
        double gamma = (1.0 + c * nsq) / om;
        double coeff = w * (2.0 / om);
        denom += w * gamma;
        for (size_t j = 0; j < d_head; j++) num[j] += coeff * bh[j];
    }
    if (fabs(denom) < 1e-12) denom = 1e-12;
    double inv_den = 1.0 / denom;

    double mk_nsq = 0.0;
    for (size_t j = 0; j < d_head; j++) {
        num[j] *= inv_den;
        mk_nsq += num[j] * num[j];
    }
    double under = 1.0 - c * mk_nsq;
    if (under < 1e-9) under = 1e-9;
    double inv_p = 1.0 / (1.0 + sqrt(under));
    for (size_t j = 0; j < d_head; j++) out[j] = num[j] * inv_p;

    if (num != stack_num) free(num);
}

void wubu_einstein_midpoint_heads_bwd(double c, const double *heads, const double *weights,
                                      const double *d_out, size_t n_heads, size_t d_head,
                                      double *d_heads_out, double *d_weights_out)
{
    if (!heads || !d_out || n_heads == 0u || d_head == 0u) return;
    double stack_num[128], stack_mk[128], stack_dmk[128];
    double *num = (d_head <= 128u) ? stack_num : (double *)calloc(d_head, sizeof(double));
    double *mk  = (d_head <= 128u) ? stack_mk  : (double *)calloc(d_head, sizeof(double));
    double *dmk = (d_head <= 128u) ? stack_dmk : (double *)calloc(d_head, sizeof(double));
    if (!num || !mk || !dmk) {
        if (num != stack_num) free(num);
        if (mk  != stack_mk)  free(mk);
        if (dmk != stack_dmk) free(dmk);
        return;
    }
    if (d_head <= 128u) memset(num, 0, d_head * sizeof(double));

    double denom = 0.0;
    for (size_t h = 0; h < n_heads; h++) {
        const double *bh = heads + h * d_head;
        double w = weights ? weights[h] : (1.0 / (double)n_heads);
        double nsq = wubu_vec_norm_sq(bh, d_head);
        double om = 1.0 - c * nsq;
        if (om < 1e-7) om = 1e-7;
        double gamma = (1.0 + c * nsq) / om;
        double coeff = w * (2.0 / om);
        denom += w * gamma;
        for (size_t j = 0; j < d_head; j++) num[j] += coeff * bh[j];
    }
    if (fabs(denom) < 1e-12) denom = 1e-12;
    double inv_den = 1.0 / denom;

    double mk_nsq = 0.0;
    for (size_t j = 0; j < d_head; j++) {
        mk[j] = num[j] * inv_den;
        mk_nsq += mk[j] * mk[j];
    }
    double under = 1.0 - c * mk_nsq;
    if (under < 1e-9) under = 1e-9;
    double s = sqrt(under);
    double p = 1.0 + s;
    double inv_p = 1.0 / p;
    double dot_do_mk = wubu_vec_dot(d_out, mk, d_head);
    double factor = (c / (p * p * s)) * dot_do_mk;
    for (size_t j = 0; j < d_head; j++) {
        dmk[j] = d_out[j] * inv_p + factor * mk[j];
    }

    /* mk = num / denom => d_num = dmk / denom, d_denom = -<dmk, mk> / denom */
    double d_denom = -wubu_vec_dot(dmk, mk, d_head) * inv_den;
    for (size_t h = 0; h < n_heads; h++) {
        const double *bh = heads + h * d_head;
        double w = weights ? weights[h] : (1.0 / (double)n_heads);
        double nsq = wubu_vec_norm_sq(bh, d_head);
        double om = 1.0 - c * nsq;
        if (om < 1e-7) om = 1e-7;
        double gamma = (1.0 + c * nsq) / om;
        double inv_om = 1.0 / om;
        double inv_om2 = inv_om * inv_om;
        double dot_dnum_b = 0.0;
        for (size_t j = 0; j < d_head; j++) dot_dnum_b += (dmk[j] * inv_den) * bh[j];

        if (d_weights_out) {
            d_weights_out[h] = (2.0 * inv_om) * dot_dnum_b + gamma * d_denom;
        }
        if (d_heads_out) {
            /* d(2*w*b/om)/db_j = 2*w/om * delta_ij + 4*w*c/om^2 * b_i * b_j
             * d(w*gamma)/db_j = w * 4*c / om^2 * b_j */
            double scalar_b = 4.0 * w * c * inv_om2 * (dot_dnum_b + d_denom);
            double *dbh = d_heads_out + h * d_head;
            for (size_t j = 0; j < d_head; j++) {
                dbh[j] = (2.0 * w * inv_om) * (dmk[j] * inv_den) + scalar_b * bh[j];
            }
        }
    }

    if (num != stack_num) free(num);
    if (mk  != stack_mk)  free(mk);
    if (dmk != stack_dmk) free(dmk);
}

void wubu_nesting_init_golden_curvatures(WuBuNestingChain *chain, double c0, double ratio)
{
    if (!chain || chain->num_shells == 0u) return;
    if (c0 <= 0.0) c0 = 0.1;
    if (ratio <= 0.0) ratio = 1.6180339887498948482;
    double cur = c0;
    for (size_t i = 0; i < chain->num_shells; i++) {
        chain->shells[i].c = cur;
        cur *= ratio;
    }
}

void wubu_fast_tanh_f32_simd(const float *in, float *out, size_t n)
{
    if (!in || !out || n == 0u) return;
    size_t i = 0;
#if defined(__AVX512F__)
    const __m512 vlim = _mm512_set1_ps(4.97f);
    const __m512 vnlim = _mm512_set1_ps(-4.97f);
    const __m512 vc0 = _mm512_set1_ps(135135.0f);
    const __m512 vn1 = _mm512_set1_ps(17325.0f);
    const __m512 vn2 = _mm512_set1_ps(378.0f);
    const __m512 vd1 = _mm512_set1_ps(62370.0f);
    const __m512 vd2 = _mm512_set1_ps(3150.0f);
    const __m512 vd3 = _mm512_set1_ps(28.0f);
    for (; i + 15u < n; i += 16u) {
        __m512 x = _mm512_loadu_ps(in + i);
        x = _mm512_min_ps(_mm512_max_ps(x, vnlim), vlim);
        __m512 x2 = _mm512_mul_ps(x, x);
        __m512 num = _mm512_fmadd_ps(x2, _mm512_fmadd_ps(x2, _mm512_add_ps(vn2, x2), vn1), vc0);
        num = _mm512_mul_ps(x, num);
        __m512 den = _mm512_fmadd_ps(x2, _mm512_fmadd_ps(x2, _mm512_fmadd_ps(x2, vd3, vd2), vd1), vc0);
        _mm512_storeu_ps(out + i, _mm512_div_ps(num, den));
    }
#elif defined(__AVX2__) && defined(__FMA__)
    const __m256 vlim = _mm256_set1_ps(4.97f);
    const __m256 vnlim = _mm256_set1_ps(-4.97f);
    const __m256 vc0 = _mm256_set1_ps(135135.0f);
    const __m256 vn1 = _mm256_set1_ps(17325.0f);
    const __m256 vn2 = _mm256_set1_ps(378.0f);
    const __m256 vd1 = _mm256_set1_ps(62370.0f);
    const __m256 vd2 = _mm256_set1_ps(3150.0f);
    const __m256 vd3 = _mm256_set1_ps(28.0f);
    for (; i + 7u < n; i += 8u) {
        __m256 x = _mm256_loadu_ps(in + i);
        x = _mm256_min_ps(_mm256_max_ps(x, vnlim), vlim);
        __m256 x2 = _mm256_mul_ps(x, x);
        __m256 num = _mm256_fmadd_ps(x2, _mm256_fmadd_ps(x2, _mm256_add_ps(vn2, x2), vn1), vc0);
        num = _mm256_mul_ps(x, num);
        __m256 den = _mm256_fmadd_ps(x2, _mm256_fmadd_ps(x2, _mm256_fmadd_ps(x2, vd3, vd2), vd1), vc0);
        _mm256_storeu_ps(out + i, _mm256_div_ps(num, den));
    }
#endif
    for (; i < n; i++) {
        float x = in[i];
        if (x > 4.97f) x = 4.97f;
        else if (x < -4.97f) x = -4.97f;
        float x2 = x * x;
        float num = x * (135135.0f + x2 * (17325.0f + x2 * (378.0f + x2)));
        float den = 135135.0f + x2 * (62370.0f + x2 * (3150.0f + x2 * 28.0f));
        out[i] = num / den;
    }
}

/* ---------------- Plato's Key Level-2 Adapter ---------------- */

static int space_pack_fn(void *ctx, const void *outer_in, void *inner_buf, size_t inner_cap)
{
    WuBuSpaceCtx *sctx = (WuBuSpaceCtx *)ctx;
    if (!sctx || sctx->chain.num_shells == 0) return -1;
    size_t d0 = sctx->chain.shells[0].dim;
    size_t d_last = sctx->chain.shells[sctx->chain.num_shells - 1].dim;
    size_t max_d = (d0 > d_last) ? d0 : d_last;
    if (inner_cap < max_d * sizeof(double)) return -2;
    wubu_exp_map_zero(sctx->chain.shells[0].c, (const double *)outer_in, (double *)inner_buf, d0);
    return 0;
}

static int space_step_fn(void *ctx, void *inner_buf)
{
    WuBuSpaceCtx *sctx = (WuBuSpaceCtx *)ctx;
    double tmp[256];
    double *cur = (double *)inner_buf;
    for (size_t i = 0; i + 1 < sctx->chain.num_shells; i++) {
        const WuBuBallShell *a = &sctx->chain.shells[i];
        const WuBuBallShell *b = &sctx->chain.shells[i + 1];
        if (b->dim > 256) return -3;
        wubu_shell_transition(a, b, NULL, cur, tmp);
        memcpy(cur, tmp, b->dim * sizeof(double));
    }
    return 0;
}

static int space_unpack_fn(void *ctx, const void *inner_buf, void *outer_out)
{
    WuBuSpaceCtx *sctx = (WuBuSpaceCtx *)ctx;
    const WuBuBallShell *last = &sctx->chain.shells[sctx->chain.num_shells - 1];
    wubu_log_map_zero(last->c, (const double *)inner_buf, (double *)outer_out, last->dim);
    return 0;
}

WuBuNestLevel wubu_space_nest_level(WuBuSpaceCtx *ctx)
{
    size_t d0 = (ctx && ctx->chain.num_shells > 0) ? ctx->chain.shells[0].dim : 4;
    size_t dl = (ctx && ctx->chain.num_shells > 0) ? ctx->chain.shells[ctx->chain.num_shells - 1].dim : 4;
    size_t max_d = (d0 > dl) ? d0 : dl;
    WuBuNestLevel lvl;
    memset(&lvl, 0, sizeof(lvl));
    lvl.name   = "WuBuSpace (Exact WuBuMath Poincare Geometry + SO(d) + RAdam)";
    lvl.scale  = WUBU_SCALE_MANIFOLD;
    lvl.inv    = wubu_invariant_make(2, max_d * sizeof(double), max_d * sizeof(double), d0, dl);
    lvl.ctx    = ctx;
    lvl.pack   = space_pack_fn;
    lvl.step   = space_step_fn;
    lvl.unpack = space_unpack_fn;
    return lvl;
}

/* ============================================================================
 * Wave 5B: Hyperbolic Architecture Primitives (W2500-0002, 0003, 0013, 0016, 0019)
 * ========================================================================== */

/* W2500-0013: Underflow/overflow-safe softplus for curvature reparameterization */
double wubu_safe_softplus(double x)
{
    if (x > 40.0) return x;
    if (x < -40.0) return exp(-40.0);
    return (x > 0.0) ? (x + log1p(exp(-x))) : log1p(exp(x));
}

/* W2500-0002: Cosine-annealed curvature from log-space alpha */
double wubu_curvature_cosine_anneal(double alpha_init, double alpha_target,
                                    double progress, double c_min)
{
    double p = (progress < 0.0) ? 0.0 : (progress > 1.0 ? 1.0 : progress);
    double w = 0.5 * (1.0 + cos(3.14159265358979323846 * p));
    double alpha = alpha_target + (alpha_init - alpha_target) * w;
    double floor_c = (c_min > 1e-8) ? c_min : 1e-8;
    return floor_c + wubu_safe_softplus(alpha);
}

/* W2500-0003: Per-shell curvature floor ladder via c_min_ratio */
double wubu_curvature_floor_shell(double c_min_base, double c_min_ratio, uint32_t layer_idx)
{
    double base  = (c_min_base > 1e-8) ? c_min_base : 1e-8;
    double ratio = (c_min_ratio > 0.0) ? c_min_ratio : 1.0;
    return base * pow(ratio, (double)layer_idx);
}

/* W2500-0016: Curvature floor scaled by d_model */
double wubu_curvature_floor_dmodel(double c_min_base, uint32_t d_model, uint32_t ref_d)
{
    double base = (c_min_base > 1e-8) ? c_min_base : 1e-8;
    double rd   = (ref_d > 0u) ? (double)ref_d : 64.0;
    double dm   = (d_model > 0u) ? (double)d_model : rd;
    return base * sqrt(rd / dm);
}

/* W2500-0019: Float32 Mobius addition with float64 accumulator & interior guard */
void wubu_mobius_add_f32_dacc(double c, const float *x, const float *y,
                              float *out, size_t d)
{
    if (!x || !y || !out || d == 0u) return;
    double c_eff = (c > 1e-12) ? c : 0.0;
    double x2 = 0.0, y2 = 0.0, xy = 0.0;
    for (size_t i = 0; i < d; i++) {
        double xi = (double)x[i];
        double yi = (double)y[i];
        x2 += xi * xi;
        y2 += yi * yi;
        xy += xi * yi;
    }
    double num_x = 1.0 + 2.0 * c_eff * xy + c_eff * y2;
    double num_y = 1.0 - c_eff * x2;
    double denom = 1.0 + 2.0 * c_eff * xy + c_eff * c_eff * x2 * y2;
    if (denom < 1e-12) denom = 1e-12;
    double inv_d = 1.0 / denom;
    double sq_out = 0.0;
    for (size_t i = 0; i < d; i++) {
        double v = (num_x * (double)x[i] + num_y * (double)y[i]) * inv_d;
        out[i] = (float)v;
        sq_out += v * v;
    }
    if (c_eff > 0.0) {
        double bn2 = c_eff * sq_out;
        if (bn2 > 0.999) {
            double sc = sqrt(0.999 / bn2);
            for (size_t i = 0; i < d; i++) out[i] = (float)((double)out[i] * sc);
        }
    }
}

/* ============================================================================
 * Wave 6B hyperbolic geometry & Riemannian optimizer primitives
 * ========================================================================== */

/* W2500-0006: log-interpolated curvature between adjacent nesting shells */
double wubu_chain_curvature_interp(const WuBuNestingChain *chain, double t)
{
    if (!chain || chain->num_shells == 0u) return 0.0;
    if (chain->num_shells == 1u) return chain->shells[0].c;
    if (t <= 0.0) return chain->shells[0].c;
    if (t >= (double)(chain->num_shells - 1u)) return chain->shells[chain->num_shells - 1u].c;
    size_t i = (size_t)floor(t);
    if (i >= chain->num_shells - 1u) i = chain->num_shells - 2u;
    double f = t - (double)i;
    double c0 = chain->shells[i].c;
    double c1 = chain->shells[i + 1u].c;
    if (c0 <= 0.0 || c1 <= 0.0) return c0 + f * (c1 - c0);
    return exp(log(c0) + f * (log(c1) - log(c0)));
}

/* W2500-0022: exact Möbius gyrovector scalar multiplication  alpha ⊗_c u */
void wubu_mobius_scale(double c, const double *u, double alpha, double *out, size_t d)
{
    if (!u || !out || d == 0u) return;
    double n = sqrt(wubu_vec_norm_sq(u, d));
    if (n < 1e-15) {
        memcpy(out, u, d * sizeof(double));
        return;
    }
    if (!(c > 0.0)) {
        for (size_t i = 0; i < d; i++) out[i] = alpha * u[i];
        return;
    }
    double sc = sqrt(c);
    if (sc < 1e-12) {
        for (size_t i = 0; i < d; i++) out[i] = alpha * u[i];
        return;
    }
    double arg = sc * n;
    if (arg >= 1.0 - 1e-15) arg = 1.0 - 1e-15;
    double n_out = tanh(alpha * atanh(arg)) / sc;
    double factor = n_out / n;
    for (size_t i = 0; i < d; i++) out[i] = factor * u[i];
}

/* W2500-0029: gyroline geodesic interpolation between a and b at parameter t */
void wubu_gyroline(double c, const double *a, const double *b, double t, double *out, size_t d)
{
    if (!a || !b || !out || d == 0u) return;
    double stack_nx[256], stack_d[256], stack_s[256];
    double *neg_a = (d <= 256u) ? stack_nx : (double *)malloc(d * sizeof(double));
    double *diff  = (d <= 256u) ? stack_d  : (double *)malloc(d * sizeof(double));
    double *scaled = (d <= 256u) ? stack_s : (double *)malloc(d * sizeof(double));
    if (!neg_a || !diff || !scaled) {
        if (neg_a != stack_nx) free(neg_a);
        if (diff != stack_d) free(diff);
        if (scaled != stack_s) free(scaled);
        return;
    }
    for (size_t i = 0; i < d; i++) neg_a[i] = -a[i];
    wubu_mobius_add(c, neg_a, b, diff, d);
    wubu_mobius_scale(c, diff, t, scaled, d);
    wubu_mobius_add(c, a, scaled, out, d);
    if (neg_a != stack_nx) free(neg_a);
    if (diff != stack_d) free(diff);
    if (scaled != stack_s) free(scaled);
}

/* W2500-0036: gyrobeam path integration across n nested shell points */
void wubu_gyrobeam(double c, const double *const *points, size_t n, double *out, size_t d)
{
    if (!points || !out || d == 0u) return;
    memset(out, 0, d * sizeof(double));
    double *tmp = (double *)malloc(d * sizeof(double));
    if (!tmp) return;
    for (size_t k = 0; k < n; k++) {
        if (!points[k]) continue;
        wubu_mobius_add(c, out, points[k], tmp, d);
        memcpy(out, tmp, d * sizeof(double));
    }
    free(tmp);
}

/* W2500-0033: AVX2 gyrovector contraction kernel returning ||u||^2 and u·v */
void wubu_gyro_contract_avx2(const float *u, const float *v, size_t d,
                             float *out_un2, float *out_dot)
{
    double un2 = 0.0, dot = 0.0;
    if (!u || !v) {
        if (out_un2) *out_un2 = 0.0f;
        if (out_dot) *out_dot = 0.0f;
        return;
    }
    size_t i = 0u;
#if defined(__AVX2__) && defined(__FMA__)
    __m256 acc_u = _mm256_setzero_ps();
    __m256 acc_d = _mm256_setzero_ps();
    for (; i + 8u <= d; i += 8u) {
        __m256 xu = _mm256_loadu_ps(u + i);
        __m256 xv = _mm256_loadu_ps(v + i);
        acc_u = _mm256_fmadd_ps(xu, xu, acc_u);
        acc_d = _mm256_fmadd_ps(xu, xv, acc_d);
    }
    float tu[8], td[8];
    _mm256_storeu_ps(tu, acc_u);
    _mm256_storeu_ps(td, acc_d);
    for (int k = 0; k < 8; k++) { un2 += (double)tu[k]; dot += (double)td[k]; }
#endif
    for (; i < d; i++) {
        double ui = (double)u[i], vi = (double)v[i];
        un2 += ui * ui;
        dot += ui * vi;
    }
    if (out_un2) *out_un2 = (float)un2;
    if (out_dot) *out_dot = (float)dot;
}

/* W2500-0067: bounded origin exponential map strictly inside the ball */
void wubu_exp_map_zero_bounded(double c, const double *v, double *out, size_t d)
{
    if (!v || !out || d == 0u) return;
    if (!(c > 0.0)) {
        memcpy(out, v, d * sizeof(double));
        return;
    }
    double sc = sqrt(c);
    double n = sqrt(wubu_vec_norm_sq(v, d));
    if (sc < 1e-12) {
        memcpy(out, v, d * sizeof(double));
        return;
    }
    if (n < 1e-15) {
        memset(out, 0, d * sizeof(double));
        return;
    }
    double r_max = (1.0 - 1e-6) / sc;
    double r = tanh(sc * n) / sc;
    if (r > r_max) r = r_max;
    double factor = r / n;
    for (size_t i = 0; i < d; i++) out[i] = factor * v[i];
}

/* W2500-0044: fused exp_0^c + scalar Möbius step used by the DH recurrence */
void wubu_mobius_step(double c, const double *p, const double *u, double r,
                      double tangent_beta, double *out, size_t d)
{
    if (!p || !u || !out || d == 0u) return;
    double stack_q[256], stack_ps[256];
    double *q  = (d <= 256u) ? stack_q  : (double *)malloc(d * sizeof(double));
    double *ps = (d <= 256u) ? stack_ps : (double *)malloc(d * sizeof(double));
    if (!q || !ps) {
        if (q != stack_q) free(q);
        if (ps != stack_ps) free(ps);
        return;
    }
    for (size_t i = 0; i < d; i++) q[i] = tangent_beta * u[i];
    wubu_exp_map_zero(c, q, ps, d);        /* reuse: exp_0^c(tangent_beta * u) */
    if (r != 1.0) {
        double *rq = (double *)malloc(d * sizeof(double));
        if (rq && fabs(r - 1.0) > 0.0) {
            wubu_mobius_scale(c, p, r, rq, d);
            wubu_mobius_add(c, rq, ps, out, d);
            free(rq);
        } else {
            memcpy(out, ps, d * sizeof(double));
            free(rq);
        }
    } else {
        wubu_mobius_add(c, p, ps, out, d);
    }
    if (q != stack_q) free(q);
    if (ps != stack_ps) free(ps);
}

/* W2500-0547: explicit boundary-repulsion term added to the Euclidean gradient */
void wubu_boundary_repulsion(double c, const double *x, size_t d, double beta, double *euc_grad)
{
    if (!x || !euc_grad || d == 0u) return;
    double n2 = wubu_vec_norm_sq(x, d);
    double denom = 1.0 - c * n2;
    if (denom < 1e-12) denom = 1e-12;
    double scale = beta / denom;
    for (size_t i = 0; i < d; i++) euc_grad[i] += scale * x[i];
}

/* W2500-0548: Riemannian weight decay toward the origin via exp_0(log_0(x)) */
void wubu_riemannian_weight_decay(double c, double lr, double wd, double *x, size_t d)
{
    if (!x || d == 0u) return;
    double keep = 1.0 - lr * wd;
    if (keep < 0.0) keep = 0.0;
    double *v = (double *)malloc(d * sizeof(double));
    if (!v) return;
    wubu_log_map_zero(c, x, v, d);
    for (size_t i = 0; i < d; i++) v[i] *= keep;
    wubu_exp_map_zero(c, v, x, d);
    free(v);
}

/* W2500-0550: curvature-aware Riemannian gradient norm ||g_R||_x = ||g||_E / lambda(x) */
double wubu_riemannian_grad_norm(double c, const double *x, const double *g, size_t d)
{
    if (!x || !g || d == 0u) return 0.0;
    double lam = wubu_conformal_factor(c, x, d);
    double n = sqrt(wubu_vec_norm_sq(g, d));
    return (lam > 1e-12) ? (n / lam) : n;
}

/* W2500-0551: curvature floor schedule starting at 2*c_min and decaying by 40% of steps */
double wubu_curvature_floor_schedule(double c_min_base, double step, double total_steps)
{
    if (total_steps <= 0.0 || step <= 0.0) return 2.0 * c_min_base;
    double warm = 0.4 * total_steps;
    if (warm <= 0.0) return c_min_base;
    double t = step / warm;
    if (t >= 1.0) return c_min_base;
    return c_min_base * (1.0 + 0.5 * (1.0 + cos(3.14159265358979323846 * t)));
}

/* W2500-0552: curvature upper clamp c <= c_max_base * ratio^layer */
double wubu_curvature_upper_clamp(double c, double c_max_base, double ratio, uint32_t layer)
{
    double c_max = c_max_base * pow(ratio, (double)layer);
    if (c_max < c_max_base) c_max = c_max_base;
    return (c > c_max) ? c_max : c;
}

/* Cyclic Jacobi symmetric eigensolver core (W2500-0581).
 * Converges on a relative off-diagonal criterion instead of an absolute 1e-14
 * floor so tiny eigenvalues (ill-conditioned SPD matrices) are resolved too. */
static int jacobi_eigh_sym_sweeps(const double *A, double *V, double *w,
                                  size_t d, int max_sweeps)
{
    if (!A || !V || !w || d == 0u) return -1;
    if (max_sweeps <= 0) max_sweeps = 32;
    double *M = (double *)malloc(d * d * sizeof(double));
    if (!M) return -2;
    memcpy(M, A, d * d * sizeof(double));
    for (size_t i = 0; i < d; i++)
        for (size_t j = 0; j < d; j++) V[i * d + j] = (i == j) ? 1.0 : 0.0;

    double scale = 0.0;
    for (size_t i = 0; i < d; i++) {
        double rs = 0.0;
        for (size_t j = 0; j < d; j++) rs += fabs(M[i * d + j]);
        if (rs > scale) scale = rs;
    }
    double tol = (scale > 0.0 && isfinite(scale)) ? 1e-30 * scale * scale : 0.0;

    for (int sweep = 0; sweep < max_sweeps; sweep++) {
        double off = 0.0;
        for (size_t p = 0; p < d; p++) {
            for (size_t q = p + 1u; q < d; q++) {
                double apq = M[p * d + q];
                off += apq * apq;
                if (apq == 0.0) continue;
                double app = M[p * d + p];
                double aqq = M[q * d + q];
                double tau = (aqq - app) / (2.0 * apq);
                double t = (tau >= 0.0 ? 1.0 : -1.0) / (fabs(tau) + sqrt(1.0 + tau * tau));
                double c = 1.0 / sqrt(1.0 + t * t);
                double s = t * c;
                for (size_t k = 0; k < d; k++) {
                    double mkp = M[k * d + p], mkq = M[k * d + q];
                    M[k * d + p] = c * mkp - s * mkq;
                    M[k * d + q] = s * mkp + c * mkq;
                }
                for (size_t k = 0; k < d; k++) {
                    double mpk = M[p * d + k], mqk = M[q * d + k];
                    M[p * d + k] = c * mpk - s * mqk;
                    M[q * d + k] = s * mpk + c * mqk;
                }
                for (size_t k = 0; k < d; k++) {
                    double vkp = V[k * d + p], vkq = V[k * d + q];
                    V[k * d + p] = c * vkp - s * vkq;
                    V[k * d + q] = s * vkp + c * vkq;
                }
            }
        }
        if (off <= tol) break;
    }
    for (size_t i = 0; i < d; i++) w[i] = M[i * d + i];
    free(M);
    return 0;
}

/* W2500-0578: symmetric positive-definite inverse square root.
 * Computed from the exact Jacobi eigendecomposition A = V diag(w) V^T as
 * A^{-1/2} = V diag(1/sqrt(w)) V^T.  The previous scaled Newton-Schulz
 * iteration Y <- 0.5 Y (3I - A Y^2) is unstable for ill-conditioned SPD
 * matrices in double precision: round-off in the small-eigenvalue components
 * grows by sqrt(lambda_max/lambda_min) per step, driving Y to overflow/NaN
 * for condition numbers >= 1e4.  `iters` bounds the Jacobi sweeps (<= 0 uses
 * the default).  Returns -3 when A is not positive definite. */
int wubu_matrix_inv_sqrt_sym(const double *A, double *out, size_t d, int iters)
{
    if (!A || !out || d == 0u) return -1;
    double *V = (double *)malloc(d * d * sizeof(double));
    double *w = (double *)malloc(d * sizeof(double));
    if (!V || !w) { free(V); free(w); return -2; }

    int rc = jacobi_eigh_sym_sweeps(A, V, w, d, iters > 0 ? iters : 32);
    if (rc != 0) { free(V); free(w); return rc; }
    for (size_t i = 0; i < d; i++) {
        if (!(w[i] > 0.0) || !isfinite(w[i])) { free(V); free(w); return -3; }
        w[i] = 1.0 / sqrt(w[i]);
    }
    for (size_t i = 0; i < d; i++) {
        for (size_t j = 0; j < d; j++) {
            double s = 0.0;
            for (size_t k = 0; k < d; k++) s += V[i * d + k] * w[k] * V[j * d + k];
            out[i * d + j] = s;
        }
    }
    free(V); free(w);
    return 0;
}

/* W2500-0581: cyclic Jacobi symmetric eigensolver for SOAP eigenbases */
int wubu_jacobi_eigh_sym(const double *A, double *V, double *w, size_t d)
{
    return jacobi_eigh_sym_sweeps(A, V, w, d, 32);
}
