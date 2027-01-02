#include "wubu_space.h"
#include "wubu_tiling.h"
#ifdef __AVX2__
#include <immintrin.h>
#endif
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <stdint.h>
#include <limits.h>
#include <float.h>
#include <time.h>
#if defined(__AVX512F__) || (defined(__AVX2__) && defined(__FMA__))
#include <immintrin.h>
#endif

static void wubu_space_maybe_run_self_test(void);
static void wubu_space_telemetry_add(unsigned long long *slot, unsigned long long delta);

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

/* Layer-to-layer curvature transport between Poincare balls B_{c_from} and
 * B_{c_to}.  The Poincare ball of curvature c is isometric to the unit ball
 * through u = sqrt(c) x, so the isometric change of curvature is
 *   y = sqrt(c_from / c_to) * x.
 * The implementation follows the requested geodesic decomposition:
 *   1. v = log_{c_from}^0(x)                     (tangent at source origin)
 *   2. v <- sqrt(c_from / c_to) * v              (exact curvature tangent rescale)
 *   3. u = P^{c_to}_{0->0}(v) = v                (parallel transport at origin)
 *   4. y = exp_{c_to}^0(u)                       (retract into target ball)
 * and clamps the target ball radius with c_to * ||y||^2 <= max_bn2
 * (max_bn2 <= 0 uses the documented default 1 - 1e-6).  Points outside the
 * source ball are compacted toward the source boundary before the log map so
 * the map always stays inside the manifold (the backward differentiates this
 * compaction).  */
static double wubu_transport_guard_limit(double max_bn2)
{
    return (max_bn2 > 0.0) ? max_bn2 : (1.0 - 1e-6);
}

int wubu_curvature_transport_fwd(double c_from, double c_to,
                                 const double *x, double *out,
                                 double max_bn2, size_t d)
{
    if (d == 0u) return 0;
    if (!x || !out) return -1;
    if (c_from > 0.0 && c_to > 0.0 &&
        fabs(c_from - c_to) <= 1e-6 * fmax(c_from, c_to)) {
        memcpy(out, x, d * sizeof(double));
        return 0;
    }
    if (!(c_from > 0.0) || !(c_to > 0.0)) {
        memcpy(out, x, d * sizeof(double));
        return 0;
    }
    double stack_v[256];
    double stack_xin[256];
    double *v = (d <= 256u) ? stack_v : (double *)malloc(d * sizeof(double));
    double *xin = (d <= 256u) ? stack_xin : (double *)malloc(d * sizeof(double));
    if (!v || !xin) {
        if (v != stack_v) free(v);
        if (xin != stack_xin) free(xin);
        return -2;
    }

    const double guard_lim = wubu_transport_guard_limit(max_bn2);
    const double xin_lim = (guard_lim < 1.0 - 1e-9) ? guard_lim : (1.0 - 1e-9);
    double xn2 = wubu_vec_norm_sq(x, d);
    double s_in = 1.0;
    if (c_from * xn2 > xin_lim) {
        s_in = sqrt(xin_lim / (c_from * xn2));
        for (size_t i = 0u; i < d; i++) xin[i] = s_in * x[i];
    } else {
        memcpy(xin, x, d * sizeof(double));
    }

    wubu_log_map_zero(c_from, xin, v, d);
    double scale = sqrt(c_from / c_to);
    for (size_t i = 0u; i < d; i++) v[i] *= scale;
    /* Parallel transport P^{c_to}_{0->0} is the identity at the origin. */
    wubu_exp_map_zero(c_to, v, out, d);
    if (v != stack_v) free(v);
    if (xin != stack_xin) free(xin);

    {
        double bn2 = c_to * wubu_vec_norm_sq(out, d);
        if (!isfinite(bn2)) return -3;
        if (bn2 > guard_lim) {
            double s = sqrt(guard_lim / bn2);
            for (size_t i = 0u; i < d; i++) out[i] *= s;
        }
    }
    return 0;
}

/* Exact analytical backward for wubu_curvature_transport_fwd.
 * dc_from and dc_to are accumulators (the caller adds to them); either may be
 * NULL.  The radial norm guard is differentiated exactly when it is active. */
int wubu_curvature_transport_bwd(double c_from, double c_to,
                                 const double *x, const double *dy,
                                 double *dx, double *dc_from, double *dc_to,
                                 double max_bn2, size_t d)
{
    if (d == 0u) return 0;
    if (!x || !dy || !dx) return -1;
    if (!(c_from > 0.0) || !(c_to > 0.0)) {
        memcpy(dx, dy, d * sizeof(double));
        return 0;
    }
    double stack_v[256], stack_w[256], stack_y[256], stack_dym[256];
    double stack_xin[256], stack_dxc[256];
    double *v  = (d <= 256u) ? stack_v  : (double *)malloc(d * sizeof(double));
    double *w  = (d <= 256u) ? stack_w  : (double *)malloc(d * sizeof(double));
    double *y  = (d <= 256u) ? stack_y  : (double *)malloc(d * sizeof(double));
    double *dym = (d <= 256u) ? stack_dym : (double *)malloc(d * sizeof(double));
    double *xin = (d <= 256u) ? stack_xin : (double *)malloc(d * sizeof(double));
    double *dxc = (d <= 256u) ? stack_dxc : (double *)malloc(d * sizeof(double));
    if (!v || !w || !y || !dym || !xin || !dxc) {
        if (v != stack_v) free(v);
        if (w != stack_w) free(w);
        if (y != stack_y) free(y);
        if (dym != stack_dym) free(dym);
        if (xin != stack_xin) free(xin);
        if (dxc != stack_dxc) free(dxc);
        return -2;
    }

    const double guard_lim = wubu_transport_guard_limit(max_bn2);
    const double xin_lim = (guard_lim < 1.0 - 1e-9) ? guard_lim : (1.0 - 1e-9);
    double xn2 = wubu_vec_norm_sq(x, d);
    double s_in = 1.0;
    if (c_from * xn2 > xin_lim) {
        s_in = sqrt(xin_lim / (c_from * xn2));
        for (size_t i = 0u; i < d; i++) xin[i] = s_in * x[i];
    } else {
        memcpy(xin, x, d * sizeof(double));
    }

    wubu_log_map_zero(c_from, xin, v, d);
    const double k = sqrt(c_from / c_to);
    for (size_t i = 0u; i < d; i++) w[i] = k * v[i];
    wubu_exp_map_zero(c_to, w, y, d);

    /* Differentiate the radial norm guard if it bound the output. */
    double bn2 = c_to * wubu_vec_norm_sq(y, d);
    if (bn2 > guard_lim) {
        double yn = sqrt(wubu_vec_norm_sq(y, d));
        double s  = (yn > 0.0) ? sqrt(guard_lim / bn2) : 0.0;
        double yhat_dot_dy = 0.0;
        for (size_t i = 0u; i < d; i++)
            yhat_dot_dy += dy[i] * (y[i] / (yn > 0.0 ? yn : 1.0));
        for (size_t i = 0u; i < d; i++)
            dym[i] = s * (dy[i] - yhat_dot_dy * (y[i] / (yn > 0.0 ? yn : 1.0)));
        /* The guarded point is y = sqrt(guard_lim / c_to) * y_raw / ||y_raw||,
         * which still depends on c_to through the clamped radius. */
        if (dc_to) *dc_to += -(yhat_dot_dy * sqrt(guard_lim / c_to)) / (2.0 * c_to);
    } else {
        memcpy(dym, dy, d * sizeof(double));
    }

    double dw_stack[256];
    double *dw = (d <= 256u) ? dw_stack : (double *)malloc(d * sizeof(double));
    if (!dw) {
        if (v != stack_v) free(v);
        if (w != stack_w) free(w);
        if (y != stack_y) free(y);
        if (dym != stack_dym) free(dym);
        if (xin != stack_xin) free(xin);
        if (dxc != stack_dxc) free(dxc);
        return -2;
    }
    double dc_exp = 0.0;
    wubu_exp_map_zero_bwd(c_to, w, dym, dw, &dc_exp, d);
    if (dc_to) *dc_to += dc_exp;

    /* Backward through w = k v with k = sqrt(c_from / c_to). */
    double dk = 0.0;
    for (size_t i = 0u; i < d; i++) {
        dk += dw[i] * v[i];
        dw[i] *= k; /* now dw holds dv */
    }
    if (dc_from) *dc_from += dk * k / (2.0 * c_from);
    if (dc_to)   *dc_to   += -dk * k / (2.0 * c_to);

    double dc_log = 0.0;
    wubu_log_map_zero_bwd(c_from, xin, dw, dxc, &dc_log, d);
    if (dc_from) *dc_from += dc_log;

    /* Backward through the source-ball compaction xin = s_in * x. */
    if (s_in == 1.0) {
        memcpy(dx, dxc, d * sizeof(double));
    } else {
        double dot_x = 0.0;
        for (size_t i = 0u; i < d; i++) dot_x += dxc[i] * x[i];
        if (dc_from) *dc_from += -(s_in / (2.0 * c_from)) * dot_x;
        for (size_t i = 0u; i < d; i++)
            dx[i] = s_in * (dxc[i] - (dot_x / xn2) * x[i]);
    }

    if (dw != dw_stack) free(dw);
    if (v != stack_v) free(v);
    if (w != stack_w) free(w);
    if (y != stack_y) free(y);
    if (dym != stack_dym) free(dym);
    if (xin != stack_xin) free(xin);
    if (dxc != stack_dxc) free(dxc);
    return 0;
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

/* ---- Hyperbolic InfoNCE (SupCon) over a Poincare-ball sequence ---- *
 * Anchor i is paired with positive i+1 (same document); every other
 * same-document point is a negative.  Temperature-scaled geodesic logits
 *     logit_ij = -d_c(b_i, b_j) / tau
 * give  L_i = -log softmax_j(logit_ij)[pos(i)]  and  the exact backward
 * through wubu_poincare_dist_bwd.  `doc_id` is an optional per-point
 * document id (NULL => one document). */
static int wubu_ball_infonce_same_doc(const uint32_t *doc_id, size_t i, size_t j)
{
    return (!doc_id || doc_id[i] == doc_id[j]);
}

size_t wubu_ball_infonce_anchor_doc_ids(const uint8_t *doc_reset_mask, size_t T,
                                        uint32_t stride, uint32_t *doc_id,
                                        size_t K)
{
    if (stride == 0u || T == 0u) return 0u;
    uint32_t doc_cur = 0u;
    size_t scanned = 0u;
    size_t k = 0u;
    for (size_t pos = 0u; pos + (size_t)stride < T && k < K; pos += (size_t)stride) {
        while (scanned <= pos && scanned < T) {
            if (doc_reset_mask && doc_reset_mask[scanned]) doc_cur++;
            scanned++;
        }
        if (doc_id) doc_id[k] = doc_cur;
        k++;
    }
    return k;
}

double wubu_ball_infonce_loss_grad(double c, const double *ball, size_t n,
                                   uint32_t dim, const uint32_t *doc_id,
                                   double tau, double *grad_out)
{
    if (!ball || n < 2u || dim == 0u || !(tau > 0.0) || !isfinite(tau)) return -1.0;
    if (!(c > 0.0)) return -1.0;
    double *dist_row = (double *)malloc(n * sizeof(double));
    double *prob_row = (double *)malloc(n * sizeof(double));
    double *gx = (double *)malloc(dim * sizeof(double));
    double *gy = (double *)malloc(dim * sizeof(double));
    if (!dist_row || !prob_row || !gx || !gy) {
        free(dist_row); free(prob_row); free(gx); free(gy);
        return -1.0;
    }
    size_t n_valid = 0u;
    for (size_t i = 0; i + 1u < n; i++)
        if (wubu_ball_infonce_same_doc(doc_id, i, i + 1u)) n_valid++;
    if (n_valid == 0u) {
        free(dist_row); free(prob_row); free(gx); free(gy);
        return -1.0;
    }
    double inv_n = 1.0 / (double)n_valid;
    double total = 0.0;
    for (size_t i = 0; i + 1u < n; i++) {
        if (!wubu_ball_infonce_same_doc(doc_id, i, i + 1u)) continue;
        const double *bi = ball + i * (size_t)dim;
        double mx = -1e300;
        for (size_t j = 0; j < n; j++) {
            dist_row[j] = (j == i) ? 0.0
                         : wubu_poincare_dist(c, bi, ball + j * (size_t)dim, dim);
            double logit = -dist_row[j] / tau;
            dist_row[j] = logit;
            if (j != i && logit > mx) mx = logit;
        }
        double zsum = 0.0;
        for (size_t j = 0; j < n; j++) {
            if (j == i || !wubu_ball_infonce_same_doc(doc_id, i, j)) { prob_row[j] = 0.0; continue; }
            double p = exp(dist_row[j] - mx);
            prob_row[j] = p;
            zsum += p;
        }
        if (!(zsum > 0.0) || !isfinite(zsum)) continue;
        double ppos = prob_row[i + 1u] / zsum;
        if (ppos < 1e-30) ppos = 1e-30;
        total -= log(ppos);
        if (grad_out) {
            for (size_t j = 0; j < n; j++) {
                if (j == i || !wubu_ball_infonce_same_doc(doc_id, i, j)) continue;
                double pj = prob_row[j] / zsum;
                double coef = -((pj - ((j == i + 1u) ? 1.0 : 0.0)) * inv_n / tau);
                if (coef == 0.0) continue;
                wubu_poincare_dist_bwd(c, bi, ball + j * (size_t)dim, coef, gx, gy, NULL, dim);
                double *gi = grad_out + i * (size_t)dim;
                double *gj = grad_out + j * (size_t)dim;
                for (uint32_t k = 0; k < dim; k++) {
                    gi[k] += gx[k];
                    gj[k] += gy[k];
                }
            }
        }
    }
    free(dist_row); free(prob_row); free(gx); free(gy);
    return total * inv_n;
}

double wubu_ball_infonce_recall_at1(double c, const double *ball, size_t n,
                                    uint32_t dim, const uint32_t *doc_id)
{
    if (!ball || n < 2u || dim == 0u) return 0.0;
    size_t n_valid = 0u, n_hit = 0u;
    for (size_t i = 0; i + 1u < n; i++) {
        if (!wubu_ball_infonce_same_doc(doc_id, i, i + 1u)) continue;
        n_valid++;
        const double *bi = ball + i * (size_t)dim;
        size_t best = i;
        double best_d = 1e300;
        for (size_t j = 0; j < n; j++) {
            if (j == i || !wubu_ball_infonce_same_doc(doc_id, i, j)) continue;
            double dj = wubu_poincare_dist(c, bi, ball + j * (size_t)dim, dim);
            if (dj < best_d) { best_d = dj; best = j; }
        }
        if (best == i + 1u) n_hit++;
    }
    return (n_valid > 0u) ? ((double)n_hit / (double)n_valid) : 0.0;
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

/* ------------------------------------------------------------------------- *
 * Learnable curvature reparameterization + RAdam checkpointing (GAP-0171..80)
 *
 * Every tolerance/threshold used by the audited path lives in WuBuSpaceConfig.
 * Inputs are sanitized (NaN/Inf clamped, c_min floored, alpha bounded) so the
 * forward map, its exact inverse, and its derivative never emit NaN/Inf.
 * ------------------------------------------------------------------------- */

typedef struct {
    double alpha_min;          /* lowest raw alpha (log-space curvature)    */
    double alpha_max;          /* highest raw alpha                         */
    double c_min_floor;        /* floor for the curvature baseline c_min    */
    double c_max;              /* capacity ceiling for c_min/curvature      */
    double c_floor;            /* minimum returned curvature (> 0)          */
    double asym;               /* softplus asymptotic switch                */
    double inv_asym;           /* inverse asymptotic switch                 */
    double eps_floor;          /* denominator / epsilon floor               */
    double norm_clamp;         /* max c*||x||^2 after projection (< 1)      */
    double roundtrip_tol;      /* self-test roundtrip tolerance             */
    double radam_beta1;
    double radam_beta2;
    double radam_eps;
    size_t radam_max_dim;      /* capacity limit for optimizer state        */
    int    radam_normalise_v;
    int    radam_use_amsgrad;
    int    radam_rectify;
    size_t simd_min_batch;     /* minimum length for SIMD dispatch          */
} WuBuSpaceConfig;

typedef struct {
    unsigned long long calls_curvature;
    unsigned long long calls_inverse;
    unsigned long long calls_radam_init;
    unsigned long long calls_radam_step;
    unsigned long long errors;
    unsigned long long nonfinite_sanitized;
    unsigned long long checkpoint_saves;
    unsigned long long checkpoint_loads;
    unsigned long long crc_rejects;
    unsigned long long roundtrip_checks;
    unsigned long long roundtrip_failures;
    double             max_roundtrip_err;
    double             elapsed_ns;
} WuBuSpaceTelemetry;

static WuBuSpaceTelemetry g_wubu_space_tele;
static uint64_t g_wubu_space_tele_max_err_bits;
static uint64_t g_wubu_space_tele_elapsed_ns;
static size_t g_wubu_space_selftest_failures;

static WuBuSpaceConfig g_wubu_space_cfg = {
    -60.0, 60.0, 0.0, 1.0e6, 1.0e-30, 36.0, 700.0, 1.0e-12, 0.999,
    1.0e-12, 0.9, 0.999, 1.0e-8, (size_t)1u << 24, 0, 0, 0, 64u
};

static void wubu_space_telemetry_add(unsigned long long *slot,
                                     unsigned long long delta)
{
    (void)__atomic_fetch_add(slot, delta, __ATOMIC_RELAXED);
}

static void wubu_space_telemetry_max_err(double err)
{
    uint64_t old_bits = __atomic_load_n(&g_wubu_space_tele_max_err_bits,
                                        __ATOMIC_RELAXED);
    uint64_t new_bits;
    for (;;) {
        double old_val;
        memcpy(&old_val, &old_bits, sizeof(old_val));
        if (!(err > old_val)) return;
        memcpy(&new_bits, &err, sizeof(new_bits));
        if (__atomic_compare_exchange_n(&g_wubu_space_tele_max_err_bits,
                                        &old_bits, new_bits, 0,
                                        __ATOMIC_RELAXED, __ATOMIC_RELAXED))
            return;
    }
}

static double wubu_space_now_ns(void)
{
#if defined(CLOCK_MONOTONIC)
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) == 0)
        return (double)ts.tv_sec * 1.0e9 + (double)ts.tv_nsec;
#endif
    return 0.0;
}

const WuBuSpaceConfig *wubu_space_config_get(void)
{
    return &g_wubu_space_cfg;
}

WuBuSpaceConfig wubu_space_config_default(void)
{
    WuBuSpaceConfig c = {
        -60.0, 60.0, 0.0, 1.0e6, 1.0e-30, 36.0, 700.0, 1.0e-12, 0.999,
        1.0e-12, 0.9, 0.999, 1.0e-8, (size_t)1u << 24, 0, 0, 0, 64u
    };
    return c;
}

int wubu_space_config_validate(const WuBuSpaceConfig *cfg)
{
    if (!cfg) return -1;
    if (!isfinite(cfg->alpha_min) || !isfinite(cfg->alpha_max) ||
        !(cfg->alpha_min < cfg->alpha_max)) return -1;
    if (!isfinite(cfg->c_min_floor) || cfg->c_min_floor < 0.0) return -1;
    if (!isfinite(cfg->c_max) || !(cfg->c_max > cfg->c_min_floor)) return -1;
    if (!isfinite(cfg->c_floor) || !(cfg->c_floor > 0.0)) return -1;
    if (!isfinite(cfg->asym) || !(cfg->asym > 0.0)) return -1;
    if (!isfinite(cfg->inv_asym) || !(cfg->inv_asym > cfg->asym)) return -1;
    if (!isfinite(cfg->eps_floor) || !(cfg->eps_floor > 0.0)) return -1;
    if (!isfinite(cfg->norm_clamp) || !(cfg->norm_clamp > 0.0) ||
        !(cfg->norm_clamp < 1.0)) return -1;
    if (!isfinite(cfg->roundtrip_tol) || !(cfg->roundtrip_tol > 0.0)) return -1;
    if (!isfinite(cfg->radam_beta1) || !(cfg->radam_beta1 > 0.0) ||
        !(cfg->radam_beta1 < 1.0)) return -1;
    if (!isfinite(cfg->radam_beta2) || !(cfg->radam_beta2 > 0.0) ||
        !(cfg->radam_beta2 < 1.0)) return -1;
    if (!isfinite(cfg->radam_eps) || !(cfg->radam_eps > 0.0)) return -1;
    if (cfg->radam_max_dim == 0u) return -1;
    if (cfg->radam_normalise_v < 0 || cfg->radam_normalise_v > 1) return -1;
    if (cfg->radam_use_amsgrad < 0 || cfg->radam_use_amsgrad > 1) return -1;
    if (cfg->radam_rectify < 0 || cfg->radam_rectify > 1) return -1;
    if (cfg->simd_min_batch == 0u) return -1;
    return 0;
}

int wubu_space_config_set(const WuBuSpaceConfig *cfg)
{
    if (wubu_space_config_validate(cfg) != 0) return -1;
    g_wubu_space_cfg = *cfg;
    return 0;
}

/* CLI overrides: --curvature-alpha-min, --curvature-alpha-max,
 * --curvature-cmin-floor, --curvature-cmax, --curvature-norm-clamp,
 * --curvature-roundtrip-tol, --radam-beta1, --radam-beta2, --radam-eps,
 * --radam-max-dim. */
int wubu_space_config_parse_cli(WuBuSpaceConfig *cfg, int argc, char **argv,
                                int *consumed)
{
    if (!cfg || argc <= 0 || !argv) return -1;
    int n = 0;
    for (int i = 0; i < argc; i++) {
        const char *arg = argv[i];
        if (!arg) continue;
        const char *val = NULL;
        if (strncmp(arg, "--curvature-", 12) == 0 ||
            strncmp(arg, "--radam-", 8) == 0) {
            const char *eq = strchr(arg, '=');
            if (eq) val = eq + 1;
            else if (i + 1 < argc) val = argv[++i];
            else return -2;
        } else {
            continue;
        }
        double *dp = NULL;
        size_t *sp = NULL;
        char *end = NULL;
        if (strncmp(arg, "--curvature-alpha-min", 21) == 0) dp = &cfg->alpha_min;
        else if (strncmp(arg, "--curvature-alpha-max", 21) == 0) dp = &cfg->alpha_max;
        else if (strncmp(arg, "--curvature-cmin-floor", 22) == 0) dp = &cfg->c_min_floor;
        else if (strncmp(arg, "--curvature-cmax", 16) == 0) dp = &cfg->c_max;
        else if (strncmp(arg, "--curvature-norm-clamp", 22) == 0) dp = &cfg->norm_clamp;
        else if (strncmp(arg, "--curvature-roundtrip-tol", 25) == 0) dp = &cfg->roundtrip_tol;
        else if (strncmp(arg, "--radam-beta1", 13) == 0) dp = &cfg->radam_beta1;
        else if (strncmp(arg, "--radam-beta2", 13) == 0) dp = &cfg->radam_beta2;
        else if (strncmp(arg, "--radam-eps", 11) == 0) dp = &cfg->radam_eps;
        else if (strncmp(arg, "--radam-max-dim", 15) == 0) sp = &cfg->radam_max_dim;
        else return -3;
        if (dp) {
            double v = strtod(val, &end);
            if (!end || *end != '\0' || !isfinite(v)) return -4;
            *dp = v;
        } else {
            unsigned long long v = strtoull(val, &end, 10);
            if (!end || *end != '\0' || v == 0ULL) return -4;
            *sp = (size_t)v;
        }
        n++;
    }
    if (wubu_space_config_validate(cfg) != 0) return -5;
    if (consumed) *consumed = n;
    return 0;
}

void wubu_space_telemetry_snapshot(WuBuSpaceTelemetry *out)
{
    if (!out) return;
    memset(out, 0, sizeof(*out));
    out->calls_curvature = __atomic_load_n(&g_wubu_space_tele.calls_curvature, __ATOMIC_RELAXED);
    out->calls_inverse = __atomic_load_n(&g_wubu_space_tele.calls_inverse, __ATOMIC_RELAXED);
    out->calls_radam_init = __atomic_load_n(&g_wubu_space_tele.calls_radam_init, __ATOMIC_RELAXED);
    out->calls_radam_step = __atomic_load_n(&g_wubu_space_tele.calls_radam_step, __ATOMIC_RELAXED);
    out->errors = __atomic_load_n(&g_wubu_space_tele.errors, __ATOMIC_RELAXED);
    out->nonfinite_sanitized = __atomic_load_n(&g_wubu_space_tele.nonfinite_sanitized, __ATOMIC_RELAXED);
    out->checkpoint_saves = __atomic_load_n(&g_wubu_space_tele.checkpoint_saves, __ATOMIC_RELAXED);
    out->checkpoint_loads = __atomic_load_n(&g_wubu_space_tele.checkpoint_loads, __ATOMIC_RELAXED);
    out->crc_rejects = __atomic_load_n(&g_wubu_space_tele.crc_rejects, __ATOMIC_RELAXED);
    out->roundtrip_checks = __atomic_load_n(&g_wubu_space_tele.roundtrip_checks, __ATOMIC_RELAXED);
    out->roundtrip_failures = __atomic_load_n(&g_wubu_space_tele.roundtrip_failures, __ATOMIC_RELAXED);
    uint64_t bits = __atomic_load_n(&g_wubu_space_tele_max_err_bits, __ATOMIC_RELAXED);
    memcpy(&out->max_roundtrip_err, &bits, sizeof(out->max_roundtrip_err));
    out->elapsed_ns = (double)__atomic_load_n(&g_wubu_space_tele_elapsed_ns, __ATOMIC_RELAXED);
}

void wubu_space_telemetry_reset(void)
{
    memset(&g_wubu_space_tele, 0, sizeof(g_wubu_space_tele));
    __atomic_store_n(&g_wubu_space_tele_max_err_bits, 0ULL, __ATOMIC_RELAXED);
    __atomic_store_n(&g_wubu_space_tele_elapsed_ns, 0ULL, __ATOMIC_RELAXED);
}

int wubu_space_telemetry_jsonl(char *buf, size_t cap)
{
    if (!buf || cap == 0u) return -1;
    WuBuSpaceTelemetry t;
    wubu_space_telemetry_snapshot(&t);
    int n = snprintf(buf, cap,
        "{\"event\":\"wubu_space_curvature\",\"calls\":%llu,"
        "\"inverse_calls\":%llu,\"radam_init_calls\":%llu,"
        "\"radam_step_calls\":%llu,\"errors\":%llu,"
        "\"nonfinite_sanitized\":%llu,\"checkpoint_saves\":%llu,"
        "\"checkpoint_loads\":%llu,\"crc_rejects\":%llu,"
        "\"roundtrip_checks\":%llu,\"roundtrip_failures\":%llu,"
        "\"max_roundtrip_err\":%.17g,\"elapsed_ns\":%.17g}\n",
        t.calls_curvature, t.calls_inverse, t.calls_radam_init,
        t.calls_radam_step, t.errors, t.nonfinite_sanitized,
        t.checkpoint_saves, t.checkpoint_loads, t.crc_rejects,
        t.roundtrip_checks, t.roundtrip_failures, t.max_roundtrip_err,
        t.elapsed_ns);
    if (n < 0 || (size_t)n >= cap) return -2;
    return n;
}

static double wubu_curv_clamp_alpha(double alpha, const WuBuSpaceConfig *cfg,
                                    int *sanitized)
{
    if (isnan(alpha)) {
        if (sanitized) *sanitized = 1;
        return 0.0;
    }
    if (alpha < cfg->alpha_min) {
        if (sanitized) *sanitized = 1;
        return cfg->alpha_min;
    }
    if (alpha > cfg->alpha_max) {
        if (sanitized) *sanitized = 1;
        return cfg->alpha_max;
    }
    return alpha;
}

static double wubu_curv_sanitize_cmin(double c_min, const WuBuSpaceConfig *cfg,
                                      int *sanitized)
{
    if (isnan(c_min) || c_min < cfg->c_min_floor) {
        if (sanitized) *sanitized = 1;
        return cfg->c_min_floor;
    }
    if (c_min > cfg->c_max) {
        if (sanitized) *sanitized = 1;
        return cfg->c_max;
    }
    return c_min;
}

static double wubu_softplus_unit(double alpha, const WuBuSpaceConfig *cfg)
{
    if (isnan(alpha)) return 0.0;
    if (alpha < cfg->alpha_min) alpha = cfg->alpha_min;
    if (alpha > cfg->alpha_max) alpha = cfg->alpha_max;
    if (alpha > cfg->asym) return alpha;
    double sp;
    if (alpha < -cfg->asym) {
        sp = exp(alpha);
    } else if (alpha >= 0.0) {
        sp = alpha + log1p(exp(-alpha));
    } else {
        sp = log1p(exp(alpha));
    }
    if (!isfinite(sp) || sp < cfg->c_floor) sp = cfg->c_floor;
    return sp;
}

static double wubu_softplus_inverse_unit(double y, const WuBuSpaceConfig *cfg)
{
    if (isnan(y) || !(y > 0.0)) return cfg->alpha_min;
    double r;
    if (y > cfg->inv_asym) r = y - exp(-y);
    else r = log(expm1(y));
    if (!isfinite(r)) return cfg->alpha_min;
    if (r < cfg->alpha_min) r = cfg->alpha_min;
    if (r > cfg->alpha_max) r = cfg->alpha_max;
    return r;
}

double wubu_curvature_from_raw(double alpha, double c_min)
{
    const WuBuSpaceConfig *cfg = wubu_space_config_get();
    int sanitized = 0;
    double a = wubu_curv_clamp_alpha(alpha, cfg, &sanitized);
    double cm = wubu_curv_sanitize_cmin(c_min, cfg, &sanitized);
    double c = wubu_softplus_unit(a, cfg) + cm;
    if (!isfinite(c) || c < cfg->c_floor) {
        c = (cm > cfg->c_floor) ? cm : cfg->c_floor;
        sanitized = 1;
    }
    wubu_space_telemetry_add(&g_wubu_space_tele.calls_curvature, 1u);
    if (sanitized) wubu_space_telemetry_add(&g_wubu_space_tele.nonfinite_sanitized, 1u);
    return c;
}

double wubu_curvature_d_raw(double alpha)
{
    const WuBuSpaceConfig *cfg = wubu_space_config_get();
    if (isnan(alpha)) return 0.0;
    if (alpha <= cfg->alpha_min) return 0.0;
    if (alpha >= cfg->alpha_max) return 1.0;
    double s;
    if (alpha >= 0.0) {
        double ez = exp(-alpha);
        s = 1.0 / (1.0 + ez);
    } else {
        double ez = exp(alpha);
        s = ez / (1.0 + ez);
    }
    if (!isfinite(s)) s = (alpha > 0.0) ? 1.0 : 0.0;
    if (s < 0.0) s = 0.0;
    if (s > 1.0) s = 1.0;
    return s;
}

double wubu_raw_from_curvature(double c, double c_min)
{
    const WuBuSpaceConfig *cfg = wubu_space_config_get();
    int sanitized = 0;
    double cm = wubu_curv_sanitize_cmin(c_min, cfg, &sanitized);
    double cc = c;
    if (isnan(cc)) {
        sanitized = 1;
        cc = cm + cfg->c_floor;
    } else if (cc < cm + cfg->c_floor) {
        if (cc < 0.0) sanitized = 1;
        cc = cm + cfg->c_floor;
    }
    double y = cc - cm;
    if (!isfinite(y)) {
        sanitized = 1;
        y = cfg->alpha_max;
    }
    double alpha = wubu_softplus_inverse_unit(y, cfg);
    if (!isfinite(alpha)) {
        sanitized = 1;
        alpha = cfg->alpha_min;
    }
    wubu_space_telemetry_add(&g_wubu_space_tele.calls_inverse, 1u);
    if (sanitized) wubu_space_telemetry_add(&g_wubu_space_tele.nonfinite_sanitized, 1u);
    return alpha;
}

/* ------------------------------------------------------------------------- *
 * Runtime ISA-dispatched batch curvature kernels (AVX-512F / AVX2+FMA) with
 * a scalar oracle.  Operands are packed into a 64-byte-aligned tile before
 * each kernel pass; callers may supply bounded scratch to avoid per-call
 * allocation.
 * ------------------------------------------------------------------------- */

#define WUBU_CURV_TILE 256u

size_t wubu_curvature_batch_scratch_bytes(size_t n)
{
    (void)n;
    return 2u * (size_t)WUBU_CURV_TILE * sizeof(double);
}

static void wubu_curv_fwd_scalar_range(const double *alpha, double c_min,
                                       double *out, size_t n)
{
    const WuBuSpaceConfig *cfg = wubu_space_config_get();
    double cm = wubu_curv_sanitize_cmin(c_min, cfg, NULL);
    for (size_t i = 0; i < n; i++) {
        int s = 0;
        double a = wubu_curv_clamp_alpha(alpha[i], cfg, &s);
        double c = wubu_softplus_unit(a, cfg) + cm;
        if (!isfinite(c) || c < cfg->c_floor) c = cm + cfg->c_floor;
        out[i] = c;
    }
}

static void wubu_curv_inv_scalar_range(const double *c, double c_min,
                                       double *out, size_t n)
{
    const WuBuSpaceConfig *cfg = wubu_space_config_get();
    double cm = wubu_curv_sanitize_cmin(c_min, cfg, NULL);
    for (size_t i = 0; i < n; i++) {
        double cc = c[i];
        if (isnan(cc)) cc = cm + cfg->c_floor;
        double y = cc - cm;
        if (!isfinite(y) || !(y > 0.0)) {
            out[i] = cfg->alpha_min;
            continue;
        }
        out[i] = wubu_softplus_inverse_unit(y, cfg);
    }
}

#if defined(__x86_64__) && defined(__GNUC__)
#define WUBU_SPACE_TARGET_AVX2   __attribute__((target("avx2,fma")))
#define WUBU_SPACE_TARGET_AVX512 __attribute__((target("avx512f")))
#define WUBU_SPACE_SIMD_X86 1
typedef double wubu_v4d __attribute__((vector_size(32)));
typedef long long wubu_v4i __attribute__((vector_size(32)));
typedef unsigned long long wubu_v4u __attribute__((vector_size(32)));
typedef double wubu_v8d __attribute__((vector_size(64)));
typedef long long wubu_v8i __attribute__((vector_size(64)));
typedef unsigned long long wubu_v8u __attribute__((vector_size(64)));

#define WUBU_DEFINE_VMATH(S, VT, UT, IT, ATTR)                                     \
static ATTR VT wubu_vblend_##S(IT mask, VT a, VT b)                                \
{                                                                                  \
    UT m, au, bu, ru;                                                              \
    memcpy(&m, &mask, sizeof(m));                                                  \
    memcpy(&au, &a, sizeof(au));                                                   \
    memcpy(&bu, &b, sizeof(bu));                                                   \
    ru = (au & m) | (bu & ~m);                                                     \
    VT r;                                                                          \
    memcpy(&r, &ru, sizeof(r));                                                    \
    return r;                                                                      \
}                                                                                  \
static ATTR VT wubu_vlog_##S(VT x)                                                 \
{                                                                                  \
    UT bits;                                                                       \
    memcpy(&bits, &x, sizeof(bits));                                               \
    IT e = (IT)((bits >> 52) - 1023ULL);                                           \
    UT mant = (bits & 0x000FFFFFFFFFFFFFULL) | 0x3FF0000000000000ULL;              \
    VT m;                                                                          \
    memcpy(&m, &mant, sizeof(m));                                                  \
    IT hi = (IT)(m > 1.4142135623730951);                                          \
    m = wubu_vblend_##S(hi, m * 0.5, m);                                           \
    e = e - hi;                                                                    \
    VT u = (m - 1.0) / (m + 1.0);                                                  \
    VT u2 = u * u;                                                                 \
    VT p = u2 * 0.0 + 1.0 / 15.0;                                                  \
    p = p * u2 + 1.0 / 13.0;                                                       \
    p = p * u2 + 1.0 / 11.0;                                                       \
    p = p * u2 + 1.0 / 9.0;                                                        \
    p = p * u2 + 1.0 / 7.0;                                                        \
    p = p * u2 + 1.0 / 5.0;                                                        \
    p = p * u2 + 1.0 / 3.0;                                                        \
    p = p * u2 + 1.0;                                                              \
    VT logm = 2.0 * u * p;                                                         \
    VT ef = __builtin_convertvector(e, VT);                                        \
    return ef * 0.693147180369123816490 +                                            \
           ef * 1.90821492927058770002e-10 + logm;                                 \
}                                                                                  \
static ATTR VT wubu_vexp_##S(VT x)                                                 \
{                                                                                  \
    VT kd = x * 1.4426950408889634 + 6755399441055744.0 - 6755399441055744.0;      \
    IT k = __builtin_convertvector(kd, IT);                                        \
    VT r = x - kd * 0.693147180369123816490 -                                      \
           kd * 1.90821492927058770002e-10;                                        \
    VT p = r * 0.0 + 1.0 / 6227020800.0;                                           \
    p = p * r + 1.0 / 479001600.0;                                                 \
    p = p * r + 1.0 / 39916800.0;                                                  \
    p = p * r + 1.0 / 3628800.0;                                                   \
    p = p * r + 1.0 / 362880.0;                                                    \
    p = p * r + 1.0 / 40320.0;                                                     \
    p = p * r + 1.0 / 5040.0;                                                      \
    p = p * r + 1.0 / 720.0;                                                       \
    p = p * r + 1.0 / 120.0;                                                       \
    p = p * r + 1.0 / 24.0;                                                        \
    p = p * r + 1.0 / 6.0;                                                         \
    p = p * r + 0.5;                                                               \
    p = p * r + 1.0;                                                               \
    p = p * r + 1.0;                                                               \
    UT sb = ((UT)(k + 1023)) << 52;                                                \
    VT sc;                                                                         \
    memcpy(&sc, &sb, sizeof(sc));                                                  \
    return p * sc;                                                                 \
}                                                                                  \
static ATTR VT wubu_vlog1p_##S(VT x)                                               \
{                                                                                  \
    IT small = (IT)(x < 1.0e-4);                                                   \
    VT series = x * (1.0 - x * (0.5 - x * (1.0 / 3.0 - x * 0.25)));                \
    VT big = wubu_vlog_##S(1.0 + x);                                               \
    return wubu_vblend_##S(small, series, big);                                    \
}                                                                                  \
static ATTR VT wubu_vexpm1_##S(VT y)                                               \
{                                                                                  \
    IT small = (IT)(y < 0.5);                                                      \
    VT series = y * (1.0 + y * (0.5 + y * (1.0 / 6.0 +                           \
        y * (1.0 / 24.0 + y * (1.0 / 120.0 + y * (1.0 / 720.0 +                   \
        y * (1.0 / 5040.0 + y * (1.0 / 40320.0 + y * (1.0 / 362880.0 +            \
        y * (1.0 / 3628800.0 + y * (1.0 / 39916800.0 + y * (1.0 / 479001600.0 +   \
        y * (1.0 / 6227020800.0)))))))))))));                                     \
    VT big = wubu_vexp_##S(y) - 1.0;                                               \
    return wubu_vblend_##S(small, series, big);                                    \
}                                                                                  \
static ATTR void wubu_curv_fwd_kernel_##S(const double *alpha, double c_min,       \
                                          double *out, size_t n)                   \
{                                                                                  \
    const WuBuSpaceConfig *cfg = wubu_space_config_get();                          \
    double lo = cfg->alpha_min, hi = cfg->alpha_max;                               \
    size_t i = 0;                                                                  \
    for (; i + (size_t)(sizeof(VT) / sizeof(double)) <= n;                         \
         i += (size_t)(sizeof(VT) / sizeof(double))) {                             \
        VT a;                                                                      \
        memcpy(&a, alpha + i, sizeof(a));                                          \
        VT z = a * 0.0;                                                            \
        a = wubu_vblend_##S((IT)(a != a), z, a);                                   \
        a = wubu_vblend_##S((IT)(a < lo), z + lo, a);                              \
        a = wubu_vblend_##S((IT)(a > hi), z + hi, a);                              \
        VT epos = wubu_vexp_##S(a);                                                \
        VT eneg = wubu_vexp_##S(a * -1.0);                                         \
        VT sp_pos = a + wubu_vlog1p_##S(eneg);                                     \
        VT sp_neg = wubu_vlog1p_##S(epos);                                         \
        VT sp = wubu_vblend_##S((IT)(a >= 0.0), sp_pos, sp_neg);                   \
        sp = wubu_vblend_##S((IT)(sp < cfg->c_floor), z + cfg->c_floor, sp);       \
        sp = sp + c_min;                                                           \
        memcpy(out + i, &sp, sizeof(sp));                                          \
    }                                                                              \
    if (i < n) wubu_curv_fwd_scalar_range(alpha + i, c_min, out + i, n - i);       \
}                                                                                  \
static ATTR void wubu_curv_inv_kernel_##S(const double *c, double c_min,           \
                                          double *out, size_t n)                   \
{                                                                                  \
    const WuBuSpaceConfig *cfg = wubu_space_config_get();                          \
    double lo = cfg->alpha_min, hi = cfg->alpha_max;                               \
    double ymin = wubu_softplus_unit(lo, cfg);                                     \
    double ymax = wubu_softplus_unit(hi, cfg);                                     \
    size_t i = 0;                                                                  \
    for (; i + (size_t)(sizeof(VT) / sizeof(double)) <= n;                         \
         i += (size_t)(sizeof(VT) / sizeof(double))) {                             \
        VT cv;                                                                     \
        memcpy(&cv, c + i, sizeof(cv));                                            \
        VT y = cv - c_min;                                                         \
        VT z = y * 0.0;                                                            \
        y = wubu_vblend_##S((IT)(y != y), z + ymin, y);                            \
        y = wubu_vblend_##S((IT)(y < ymin), z + ymin, y);                          \
        y = wubu_vblend_##S((IT)(y > ymax), z + ymax, y);                          \
        VT em1 = wubu_vexpm1_##S(y);                                               \
        VT lg = wubu_vlog_##S(em1);                                                \
        lg = wubu_vblend_##S((IT)(lg < lo), z + lo, lg);                           \
        lg = wubu_vblend_##S((IT)(lg > hi), z + hi, lg);                           \
        memcpy(out + i, &lg, sizeof(lg));                                          \
    }                                                                              \
    if (i < n) wubu_curv_inv_scalar_range(c + i, c_min, out + i, n - i);           \
}

WUBU_DEFINE_VMATH(v4, wubu_v4d, wubu_v4u, wubu_v4i, WUBU_SPACE_TARGET_AVX2)
WUBU_DEFINE_VMATH(v8, wubu_v8d, wubu_v8u, wubu_v8i, WUBU_SPACE_TARGET_AVX512)

static int wubu_space_isa_cached(void)
{
    static int isa = -1;
    int cur = __atomic_load_n(&isa, __ATOMIC_ACQUIRE);
    if (cur >= 0) return cur;
    int det = 0;
    WuBuSimdCaps caps = wubu_simd_detect();
    if (caps.has_avx512f && caps.xcr0_avx512) det = 2;
    else if (caps.has_avx2 && caps.has_fma && caps.xcr0_avx) det = 1;
    __atomic_store_n(&isa, det, __ATOMIC_RELEASE);
    return det;
}
#endif

static void wubu_curv_fwd_tile_dispatch(const double *alpha, double c_min,
                                        double *out, size_t n)
{
#if defined(WUBU_SPACE_SIMD_X86)
    switch (wubu_space_isa_cached()) {
    case 2:
        wubu_curv_fwd_kernel_v8(alpha, c_min, out, n);
        return;
    case 1:
        wubu_curv_fwd_kernel_v4(alpha, c_min, out, n);
        return;
    default:
        break;
    }
#endif
    wubu_curv_fwd_scalar_range(alpha, c_min, out, n);
}

static void wubu_curv_inv_tile_dispatch(const double *c, double c_min,
                                        double *out, size_t n)
{
#if defined(WUBU_SPACE_SIMD_X86)
    switch (wubu_space_isa_cached()) {
    case 2:
        wubu_curv_inv_kernel_v8(c, c_min, out, n);
        return;
    case 1:
        wubu_curv_inv_kernel_v4(c, c_min, out, n);
        return;
    default:
        break;
    }
#endif
    wubu_curv_inv_scalar_range(c, c_min, out, n);
}

static void wubu_curv_forward_tiled(const double *alpha, double c_min,
                                    double *out, size_t n, void *scratch,
                                    size_t scratch_bytes)
{
    const WuBuSpaceConfig *cfg = wubu_space_config_get();
    c_min = wubu_curv_sanitize_cmin(c_min, cfg, NULL);
    size_t need = wubu_curvature_batch_scratch_bytes(n);
    double *tile = NULL;
    int owned = 0;
    if (scratch && scratch_bytes >= need) {
        tile = (double *)scratch;
    } else {
        tile = (double *)wubu_aligned_alloc(64u, need);
        if (!tile) {
            wubu_curv_fwd_scalar_range(alpha, c_min, out, n);
            return;
        }
        owned = 1;
    }
    double *tile_in = tile;
    double *tile_out = tile + WUBU_CURV_TILE;
    size_t off = 0;
    while (off < n) {
        size_t len = n - off;
        if (len > WUBU_CURV_TILE) len = WUBU_CURV_TILE;
        memcpy(tile_in, alpha + off, len * sizeof(double));
        wubu_curv_fwd_tile_dispatch(tile_in, c_min, tile_out, len);
        memcpy(out + off, tile_out, len * sizeof(double));
        off += len;
    }
    if (owned) wubu_aligned_free(tile);
}

static void wubu_curv_inverse_tiled(const double *c, double c_min,
                                    double *out, size_t n, void *scratch,
                                    size_t scratch_bytes)
{
    const WuBuSpaceConfig *cfg = wubu_space_config_get();
    c_min = wubu_curv_sanitize_cmin(c_min, cfg, NULL);
    size_t need = wubu_curvature_batch_scratch_bytes(n);
    double *tile = NULL;
    int owned = 0;
    if (scratch && scratch_bytes >= need) {
        tile = (double *)scratch;
    } else {
        tile = (double *)wubu_aligned_alloc(64u, need);
        if (!tile) {
            wubu_curv_inv_scalar_range(c, c_min, out, n);
            return;
        }
        owned = 1;
    }
    double *tile_in = tile;
    double *tile_out = tile + WUBU_CURV_TILE;
    size_t off = 0;
    while (off < n) {
        size_t len = n - off;
        if (len > WUBU_CURV_TILE) len = WUBU_CURV_TILE;
        memcpy(tile_in, c + off, len * sizeof(double));
        wubu_curv_inv_tile_dispatch(tile_in, c_min, tile_out, len);
        memcpy(out + off, tile_out, len * sizeof(double));
        off += len;
    }
    if (owned) wubu_aligned_free(tile);
}

void wubu_curvature_from_raw_batch(const double *alpha, double c_min,
                                   double *out, size_t n)
{
    if (!out) return;
    wubu_space_telemetry_add(&g_wubu_space_tele.calls_curvature, (unsigned long long)n);
    if (!alpha || n == 0u) return;
    double t0 = wubu_space_now_ns();
    wubu_curv_forward_tiled(alpha, c_min, out, n, NULL, 0u);
    double dt = wubu_space_now_ns() - t0;
    if (dt > 0.0)
        (void)__atomic_fetch_add(&g_wubu_space_tele_elapsed_ns,
                                 (uint64_t)dt, __ATOMIC_RELAXED);
}

void wubu_raw_from_curvature_batch(const double *c, double c_min,
                                   double *out, size_t n)
{
    if (!out) return;
    wubu_space_telemetry_add(&g_wubu_space_tele.calls_inverse, (unsigned long long)n);
    if (!c || n == 0u) return;
    double t0 = wubu_space_now_ns();
    wubu_curv_inverse_tiled(c, c_min, out, n, NULL, 0u);
    double dt = wubu_space_now_ns() - t0;
    if (dt > 0.0)
        (void)__atomic_fetch_add(&g_wubu_space_tele_elapsed_ns,
                                 (uint64_t)dt, __ATOMIC_RELAXED);
}

int wubu_curvature_from_raw_batch_scratch(const double *alpha, double c_min,
                                          double *out, size_t n,
                                          void *scratch, size_t scratch_bytes)
{
    if (!out) return -1;
    if (!alpha || n == 0u) return 0;
    if (!scratch || scratch_bytes < wubu_curvature_batch_scratch_bytes(n)) return -1;
    wubu_space_telemetry_add(&g_wubu_space_tele.calls_curvature, (unsigned long long)n);
    wubu_curv_forward_tiled(alpha, c_min, out, n, scratch, scratch_bytes);
    return 0;
}

int wubu_raw_from_curvature_batch_scratch(const double *c, double c_min,
                                          double *out, size_t n,
                                          void *scratch, size_t scratch_bytes)
{
    if (!out) return -1;
    if (!c || n == 0u) return 0;
    if (!scratch || scratch_bytes < wubu_curvature_batch_scratch_bytes(n)) return -1;
    wubu_space_telemetry_add(&g_wubu_space_tele.calls_inverse, (unsigned long long)n);
    wubu_curv_inverse_tiled(c, c_min, out, n, scratch, scratch_bytes);
    return 0;
}

/* ------------------------------------------------------------------------- *
 * Quantized / compact curvature encodings (q8 with per-row scale + IEEE fp16)
 * ------------------------------------------------------------------------- */

int wubu_curvature_encode_q8(const double *c, size_t n, int8_t *q,
                             double *scale_out)
{
    if (!c || !q || !scale_out || n == 0u) return -1;
    double max_abs = 0.0;
    for (size_t i = 0; i < n; i++) {
        if (!isfinite(c[i])) return -2;
        double a = fabs(c[i]);
        if (a > max_abs) max_abs = a;
    }
    if (!(max_abs > 0.0)) max_abs = 1.0;
    double scale = max_abs / 127.0;
    if (!isfinite(scale) || !(scale > 0.0)) return -2;
    for (size_t i = 0; i < n; i++) {
        double v = c[i] / scale;
        long r = lrint(v);
        if (r > 127L) r = 127L;
        if (r < -127L) r = -127L;
        q[i] = (int8_t)r;
    }
    *scale_out = scale;
    return 0;
}

int wubu_curvature_decode_q8(const int8_t *q, size_t n, double scale,
                             double *out)
{
    if (!q || !out || n == 0u) return -1;
    if (!isfinite(scale) || !(scale > 0.0)) return -2;
    for (size_t i = 0; i < n; i++) out[i] = (double)q[i] * scale;
    return 0;
}

static uint16_t wubu_float_to_half(float f)
{
    uint32_t bits;
    memcpy(&bits, &f, sizeof(bits));
    uint32_t sign = (bits >> 16) & 0x8000u;
    int32_t exp = (int32_t)((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = bits & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x800000u;
        uint32_t shift = (uint32_t)(14 - exp);
        uint32_t half_mant = mant >> shift;
        uint32_t rem = mant & ((1u << shift) - 1u);
        if (rem > (1u << (shift - 1u)) ||
            (rem == (1u << (shift - 1u)) && (half_mant & 1u)))
            half_mant++;
        return (uint16_t)(sign | half_mant);
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    uint32_t half_mant = mant >> 13;
    uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (half_mant & 1u))) {
        half_mant++;
        if (half_mant == 0x400u) {
            half_mant = 0u;
            exp++;
            if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
        }
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | half_mant);
}

static double wubu_half_to_double(uint16_t h)
{
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t bits;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            int e = -14;
            while ((mant & 0x400u) == 0u) {
                mant <<= 1;
                e--;
            }
            mant &= 0x3FFu;
            bits = sign | ((uint32_t)(e + 127) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp - 15u + 127u) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &bits, sizeof(f));
    return (double)f;
}

int wubu_curvature_fp16_encode(const double *in, size_t n, uint16_t *out)
{
    if (!in || !out || n == 0u) return -1;
    for (size_t i = 0; i < n; i++) {
        if (!isfinite(in[i])) return -2;
        out[i] = wubu_float_to_half((float)in[i]);
    }
    return 0;
}

int wubu_curvature_fp16_decode(const uint16_t *in, size_t n, double *out)
{
    if (!in || !out || n == 0u) return -1;
    for (size_t i = 0; i < n; i++) out[i] = wubu_half_to_double(in[i]);
    return 0;
}

/* ---------------- True Riemannian Adam with Parallel Transport ---------------- */

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint64_t dim;
    uint32_t t;
    uint32_t flags;
    uint64_t payload_bytes;
    double   v;
    double   v_max;
    double   beta1;
    double   beta2;
    double   eps;
    double   reserved0;
    uint64_t reserved1;
    uint32_t crc32c;
    uint32_t reserved2;
} WuBuRAdamCheckpointHeader;

#define WUBU_RADAM_CKPT_MAGIC   0x57425A52u
#define WUBU_RADAM_CKPT_VERSION 1u

static uint32_t wubu_space_crc32c_parts(const void *a, size_t na,
                                        const void *b, size_t nb)
{
    uint32_t crc = 0xFFFFFFFFu;
    const uint8_t *pa = (const uint8_t *)a;
    const uint8_t *pb = (const uint8_t *)b;
    for (size_t i = 0; i < na; i++) {
        crc ^= pa[i];
        for (int k = 0; k < 8; k++)
            crc = (crc >> 1) ^ (0x82F63B78u & (uint32_t)(-(int32_t)(crc & 1u)));
    }
    for (size_t i = 0; i < nb; i++) {
        crc ^= pb[i];
        for (int k = 0; k < 8; k++)
            crc = (crc >> 1) ^ (0x82F63B78u & (uint32_t)(-(int32_t)(crc & 1u)));
    }
    return ~crc;
}

size_t wubu_radam_serialized_size(const WuBuRAdamState *st)
{
    if (!st || !st->m || st->dim == 0u) return 0u;
    const WuBuSpaceConfig *cfg = wubu_space_config_get();
    if (st->dim > cfg->radam_max_dim) return 0u;
    if (st->dim > (SIZE_MAX - sizeof(WuBuRAdamCheckpointHeader)) / sizeof(double))
        return 0u;
    return sizeof(WuBuRAdamCheckpointHeader) + st->dim * sizeof(double);
}

int wubu_radam_serialize(const WuBuRAdamState *st, void *buf, size_t cap,
                         size_t *out_len)
{
    if (!st || !st->m || !buf || st->dim == 0u) return -1;
    size_t total = wubu_radam_serialized_size(st);
    if (total == 0u) return -3;
    if (cap < total) return -2;
    WuBuRAdamCheckpointHeader hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic = WUBU_RADAM_CKPT_MAGIC;
    hdr.version = WUBU_RADAM_CKPT_VERSION;
    hdr.dim = (uint64_t)st->dim;
    hdr.t = (uint32_t)((st->t < 0) ? 0 : st->t);
    hdr.flags = (uint32_t)((st->normalise_v ? 1u : 0u) |
                           (st->use_amsgrad ? 2u : 0u) |
                           (st->rectify ? 4u : 0u));
    hdr.payload_bytes = (uint64_t)st->dim * (uint64_t)sizeof(double);
    if (!isfinite(st->v) || !isfinite(st->v_max) || !isfinite(st->beta1) ||
        !isfinite(st->beta2) || !isfinite(st->eps) ||
        !(st->beta1 > 0.0) || !(st->beta1 < 1.0) ||
        !(st->beta2 > 0.0) || !(st->beta2 < 1.0) || !(st->eps > 0.0))
        return -4;
    hdr.v = st->v;
    hdr.v_max = st->v_max;
    hdr.beta1 = st->beta1;
    hdr.beta2 = st->beta2;
    hdr.eps = st->eps;
    unsigned char *dst = (unsigned char *)buf;
    memcpy(dst, &hdr, sizeof(hdr));
    memcpy(dst + sizeof(hdr), st->m, (size_t)hdr.payload_bytes);
    hdr.crc32c = wubu_space_crc32c_parts(&hdr, sizeof(hdr),
                                         dst + sizeof(hdr),
                                         (size_t)hdr.payload_bytes);
    memcpy(dst, &hdr, sizeof(hdr));
    if (out_len) *out_len = total;
    wubu_space_telemetry_add(&g_wubu_space_tele.checkpoint_saves, 1u);
    return 0;
}

int wubu_radam_deserialize(WuBuRAdamState *st, const void *buf, size_t len)
{
    if (!st || !buf) return -1;
    if (len < sizeof(WuBuRAdamCheckpointHeader)) return -2;
    WuBuRAdamCheckpointHeader hdr;
    memcpy(&hdr, buf, sizeof(hdr));
    if (hdr.magic != WUBU_RADAM_CKPT_MAGIC ||
        hdr.version != WUBU_RADAM_CKPT_VERSION) return -3;
    const WuBuSpaceConfig *cfg = wubu_space_config_get();
    if (hdr.dim == 0u || hdr.dim > (uint64_t)cfg->radam_max_dim) return -3;
    if (hdr.dim > (uint64_t)((SIZE_MAX - sizeof(hdr)) / sizeof(double))) return -3;
    size_t payload = (size_t)hdr.dim * sizeof(double);
    if (hdr.payload_bytes != (uint64_t)payload) return -3;
    if (len != sizeof(hdr) + payload) return -3;
    uint32_t stored = hdr.crc32c;
    hdr.crc32c = 0u;
    uint32_t actual = wubu_space_crc32c_parts(&hdr, sizeof(hdr),
                                              (const unsigned char *)buf + sizeof(hdr),
                                              payload);
    if (actual != stored) {
        wubu_space_telemetry_add(&g_wubu_space_tele.crc_rejects, 1u);
        return -4;
    }
    if (!isfinite(hdr.v) || !isfinite(hdr.v_max) || !isfinite(hdr.beta1) ||
        !isfinite(hdr.beta2) || !isfinite(hdr.eps) ||
        !(hdr.beta1 > 0.0) || !(hdr.beta1 < 1.0) ||
        !(hdr.beta2 > 0.0) || !(hdr.beta2 < 1.0) || !(hdr.eps > 0.0) ||
        hdr.v < 0.0 || hdr.v_max < 0.0) return -5;
    double *m = (double *)calloc((size_t)hdr.dim, sizeof(double));
    if (!m) return -2;
    memcpy(m, (const unsigned char *)buf + sizeof(hdr), payload);
    for (size_t i = 0; i < (size_t)hdr.dim; i++) {
        if (!isfinite(m[i])) {
            free(m);
            return -5;
        }
    }
    wubu_radam_destroy(st);
    memset(st, 0, sizeof(*st));
    st->dim = (size_t)hdr.dim;
    st->m = m;
    st->v = hdr.v;
    st->v_max = hdr.v_max;
    st->beta1 = hdr.beta1;
    st->beta2 = hdr.beta2;
    st->eps = hdr.eps;
    st->t = (int)hdr.t;
    st->normalise_v = (hdr.flags & 1u) ? 1 : 0;
    st->use_amsgrad = (hdr.flags & 2u) ? 1 : 0;
    st->rectify = (hdr.flags & 4u) ? 1 : 0;
    wubu_space_telemetry_add(&g_wubu_space_tele.checkpoint_loads, 1u);
    return 0;
}

int wubu_radam_checkpoint_save(const char *path, const WuBuRAdamState *st)
{
    if (!path || !st) return -1;
    size_t total = wubu_radam_serialized_size(st);
    if (total == 0u) return -1;
    unsigned char *buf = (unsigned char *)malloc(total);
    if (!buf) return -2;
    size_t wrote = 0u;
    int rc = wubu_radam_serialize(st, buf, total, &wrote);
    if (rc != 0) {
        free(buf);
        return rc;
    }
    FILE *f = fopen(path, "wb");
    if (!f) {
        free(buf);
        return -3;
    }
    size_t nw = fwrite(buf, 1, wrote, f);
    int close_rc = fclose(f);
    free(buf);
    return (nw == wrote && close_rc == 0) ? 0 : -4;
}

int wubu_radam_checkpoint_load(const char *path, WuBuRAdamState *st)
{
    if (!path || !st) return -1;
    FILE *f = fopen(path, "rb");
    if (!f) return -2;
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        return -3;
    }
    long sz = ftell(f);
    if (sz <= 0) {
        fclose(f);
        return -3;
    }
    if (fseek(f, 0, SEEK_SET) != 0) {
        fclose(f);
        return -3;
    }
    unsigned char *buf = (unsigned char *)malloc((size_t)sz);
    if (!buf) {
        fclose(f);
        return -2;
    }
    size_t nr = fread(buf, 1, (size_t)sz, f);
    fclose(f);
    if (nr != (size_t)sz) {
        free(buf);
        return -3;
    }
    int rc = wubu_radam_deserialize(st, buf, (size_t)sz);
    free(buf);
    return rc;
}

int wubu_radam_init(WuBuRAdamState *st, size_t dim)
{
    if (!st) return -1;
    if (dim == 0u) return -1;
    const WuBuSpaceConfig *cfg = wubu_space_config_get();
    if (dim > cfg->radam_max_dim) {
        wubu_space_telemetry_add(&g_wubu_space_tele.errors, 1u);
        return -3;
    }
    memset(st, 0, sizeof(*st));
    st->dim   = dim;
    st->m     = (double *)calloc(dim, sizeof(double));
    if (!st->m) {
        memset(st, 0, sizeof(*st));
        wubu_space_telemetry_add(&g_wubu_space_tele.errors, 1u);
        return -2;
    }
    st->v     = 0.0;
    st->v_max = 0.0;
    st->beta1 = cfg->radam_beta1;
    st->beta2 = cfg->radam_beta2;
    st->eps   = cfg->radam_eps;
    st->t     = 0;
    st->normalise_v  = cfg->radam_normalise_v;
    st->use_amsgrad  = cfg->radam_use_amsgrad;
    st->rectify      = cfg->radam_rectify;
    wubu_space_telemetry_add(&g_wubu_space_tele.calls_radam_init, 1u);
    wubu_space_maybe_run_self_test();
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
    const WuBuSpaceConfig *cfg = wubu_space_config_get();
    if (!isfinite(c) || !(c > 0.0) || !isfinite(lr) || lr == 0.0 ||
        st->dim == 0u || !st->m) {
        wubu_space_telemetry_add(&g_wubu_space_tele.errors, 1u);
        return;
    }
    size_t d = st->dim;
    wubu_space_telemetry_add(&g_wubu_space_tele.calls_radam_step, 1u);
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
    for (size_t i = 0; i < d; i++) {
        if (!isfinite(x_old[i])) x_old[i] = 0.0;
    }
    double lam = wubu_conformal_factor(c, x_old, d);
    double inv_lam_sq = 1.0 / (lam * lam); /* ((1 - c||x||^2)^2) / 4 */

    /* 1. Convert Euclidean gradient to Riemannian gradient g_R in T_x B_c^d */
    double g_riem_norm_sq = 0.0;
    for (size_t i = 0; i < d; i++) {
        double gi = isfinite(euc_grad[i]) ? euc_grad[i] : 0.0;
        g_riem[i] = inv_lam_sq * gi;
        g_riem_norm_sq += g_riem[i] * g_riem[i];
    }
    /* Riemannian squared norm: ||g_R||_x^2 = lambda_x^2 * ||g_R||_E^2 */
    double g_norm_x_sq = (lam * lam) * g_riem_norm_sq;

    if (st->t < INT_MAX) st->t++;
    double beta1 = (isfinite(st->beta1) && st->beta1 > 0.0 && st->beta1 < 1.0)
                   ? st->beta1 : cfg->radam_beta1;
    double beta2 = (isfinite(st->beta2) && st->beta2 > 0.0 && st->beta2 < 1.0)
                   ? st->beta2 : cfg->radam_beta2;
    double eps = (isfinite(st->eps) && st->eps > 0.0) ? st->eps : cfg->radam_eps;
    double bc1 = 1.0 - pow(beta1, (double)st->t);
    double bc2 = 1.0 - pow(beta2, (double)st->t);

    /* 2. Moment updates in T_x B_c^d */
    for (size_t i = 0; i < d; i++) {
        st->m[i] = beta1 * st->m[i] + (1.0 - beta1) * g_riem[i];
    }
    /* W2500-0563: optional scalar-amortized second moment in the metric */
    double v_target = (st->normalise_v && d > 1u) ? (g_norm_x_sq / (double)d) : g_norm_x_sq;
    st->v = beta2 * st->v + (1.0 - beta2) * v_target;
    if (!isfinite(st->v) || st->v < 0.0) st->v = 0.0;
    /* W2500-0545: AMSGrad max-of-variance envelope (opt-in for default parity) */
    if (st->v > st->v_max) st->v_max = st->v;
    if (!isfinite(st->v_max)) st->v_max = st->v;
    double v_hat = st->use_amsgrad ? st->v_max : st->v;

    /* W2500-0562: RAdam variance rectification term r_t (opt-in for default parity) */
    double r_t = 1.0;
    if (st->rectify) {
        double rho_inf = 2.0 / (1.0 - beta2) - 1.0;
        double rho_t = rho_inf - 2.0 * (double)st->t * pow(beta2, (double)st->t) / bc2;
        if (rho_t > 4.0) {
            double num = (rho_t - 4.0) * (rho_t - 2.0) * rho_inf;
            double den = (rho_inf - 4.0) * (rho_inf - 2.0) * rho_t;
            if (den > 0.0 && num > 0.0) r_t = sqrt(num / den);
        }
    }

    double denom = sqrt(v_hat / bc2) + eps;
    if (!isfinite(denom) || !(denom > cfg->eps_floor)) denom = cfg->eps_floor;
    double step_scale = -lr * r_t / (bc1 * denom);
    if (!isfinite(step_scale)) step_scale = 0.0;
    for (size_t i = 0; i < d; i++) step_v[i] = step_scale * st->m[i];

    /* 3. Exact non-origin exponential map retraction + strict interior ball projection (W2500-0541) */
    wubu_exp_map_x(c, x_old, step_v, x, d);
    double proj_eps = 1.0 - sqrt(cfg->norm_clamp);
    if (!isfinite(proj_eps) || !(proj_eps > cfg->eps_floor)) proj_eps = cfg->eps_floor;
    wubu_ball_project(c, x, d, proj_eps);

    /* 4. Parallel transport first moment from T_{x_old} to T_{x_new} */
    wubu_parallel_transport(c, x_old, x, st->m, m_new, d);
    memcpy(st->m, m_new, d * sizeof(double));

    for (size_t i = 0; i < d; i++) {
        if (!isfinite(x[i])) x[i] = 0.0;
        if (!isfinite(st->m[i])) st->m[i] = 0.0;
    }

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
                                      double *d_heads_out, double *d_weights_out,
                                      double *d_c_out)
{
    if (d_c_out) *d_c_out = 0.0;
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
    bool under_clamped = false;
    if (under < 1e-9) { under = 1e-9; under_clamped = true; }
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
    double dc_total = under_clamped ? 0.0
                                    : dot_do_mk * mk_nsq / (2.0 * p * p * s);
    for (size_t h = 0; h < n_heads; h++) {
        const double *bh = heads + h * d_head;
        double w = weights ? weights[h] : (1.0 / (double)n_heads);
        double nsq = wubu_vec_norm_sq(bh, d_head);
        double om = 1.0 - c * nsq;
        bool om_clamped = false;
        if (om < 1e-7) { om = 1e-7; om_clamped = true; }
        double gamma = (1.0 + c * nsq) / om;
        double inv_om = 1.0 / om;
        double inv_om2 = inv_om * inv_om;
        double dot_dnum_b = 0.0;
        for (size_t j = 0; j < d_head; j++) dot_dnum_b += (dmk[j] * inv_den) * bh[j];
        /* num_j = sum_h 2*w*b_hj/om_h, denom = sum_h w*(1+c*nsq_h)/om_h.
         * d/∂c(1/om) = nsq/om^2 and ∂gamma/∂c = 2*nsq/om^2. */
        if (!om_clamped) dc_total += (2.0 * w * nsq * inv_om2) * (dot_dnum_b + d_denom);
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
    if (d_c_out) *d_c_out = dc_total;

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

/* ============================================================================
 * Built-in self-test for curvature reparameterization + RAdam checkpointing.
 * Deterministic and allocation-bounded; executed once per process from
 * wubu_radam_init so every test/sanitizer gate exercises these paths.
 * ========================================================================== */

static uint64_t wubu_space_st_next(uint64_t *s)
{
    uint64_t x = *s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *s = x;
    return x;
}

static double wubu_space_st_rel(double got, double want)
{
    double denom = fabs(want);
    if (denom < 1.0) denom = 1.0;
    return fabs(got - want) / denom;
}

static size_t wubu_space_selftest_roundtrip(void)
{
    const WuBuSpaceConfig *cfg = wubu_space_config_get();
    size_t fails = 0;
    const size_t n = 1000u;
    double max_rel = 0.0;
    for (size_t i = 0; i < n; i++) {
        double t = (double)i / (double)(n - 1u);
        double alpha = cfg->alpha_min + (cfg->alpha_max - cfg->alpha_min) * t;
        double c = wubu_curvature_from_raw(alpha, 0.0);
        double back = wubu_raw_from_curvature(c, 0.0);
        double rel = wubu_space_st_rel(back, alpha);
        if (rel > max_rel) max_rel = rel;
        if (!isfinite(c) || !isfinite(back) || rel > cfg->roundtrip_tol) fails++;
    }
    for (int i = 0; i < 128; i++) {
        double alpha = cfg->alpha_min +
                       (cfg->alpha_max - cfg->alpha_min) * ((double)i / 127.0);
        double got = wubu_curvature_from_raw(alpha, 0.0);
        long double ref = log1pl(expl((long double)alpha));
        if (!isfinite(got) || wubu_space_st_rel(got, (double)ref) > 1e-12) fails++;
    }
    for (int i = 1; i < 63; i++) {
        double alpha = cfg->alpha_min +
                       (cfg->alpha_max - cfg->alpha_min) * ((double)i / 64.0);
        double h = 1e-5;
        double num = (wubu_curvature_from_raw(alpha + h, 0.0) -
                      wubu_curvature_from_raw(alpha - h, 0.0)) / (2.0 * h);
        double got = wubu_curvature_d_raw(alpha);
        if (!isfinite(got) || fabs(got - num) > 1e-7) fails++;
    }
    for (int seed = 0; seed < 4; seed++) {
        uint64_t rng = 0x9E3779B97F4A7C15ULL * (uint64_t)(seed + 1);
        for (int i = 0; i < 256; i++) {
            double u = (double)(wubu_space_st_next(&rng) >> 11) *
                       (1.0 / 9007199254740992.0);
            double alpha = cfg->alpha_min + (cfg->alpha_max - cfg->alpha_min) * u;
            double c = wubu_curvature_from_raw(alpha, 1e-6);
            double back = wubu_raw_from_curvature(c, 1e-6);
            if (c - 1e-6 > 1e-3 && wubu_space_st_rel(back, alpha) > 1e-12) fails++;
        }
    }
    wubu_space_telemetry_add(&g_wubu_space_tele.roundtrip_checks, (unsigned long long)n);
    wubu_space_telemetry_max_err(max_rel);
    if (fails) wubu_space_telemetry_add(&g_wubu_space_tele.roundtrip_failures,
                                        (unsigned long long)fails);
    return fails;
}

static size_t wubu_space_selftest_boundaries(void)
{
    const WuBuSpaceConfig *cfg = wubu_space_config_get();
    static const size_t lens[] = {
        0u, 1u, 2u, 3u, 4u, 7u, 8u, 9u, 15u, 16u, 17u, 31u, 32u, 33u,
        63u, 64u, 65u, 127u, 128u, 129u, 255u, 256u, 257u, 1023u, 1024u
    };
    double abuf[1100], obuf[1100], rbuf[1100];
    size_t fails = 0;
    for (size_t li = 0; li < sizeof(lens) / sizeof(lens[0]); li++) {
        size_t n = lens[li];
        double *ain = abuf + 1;
        double *out = obuf + 1;
        double *rout = rbuf + 1;
        for (size_t i = 0; i < n; i++) {
            double t = (n > 1u) ? (double)i / (double)(n - 1u) : 0.5;
            ain[i] = cfg->alpha_min + (cfg->alpha_max - cfg->alpha_min) * t;
        }
        wubu_curvature_from_raw_batch(ain, 0.0, out, n);
        wubu_raw_from_curvature_batch(out, 0.0, rout, n);
        for (size_t i = 0; i < n; i++) {
            if (!isfinite(out[i]) || !isfinite(rout[i])) fails++;
            double direct = wubu_curvature_from_raw(ain[i], 0.0);
            if (wubu_space_st_rel(out[i], direct) > 1e-12) fails++;
            if (wubu_space_st_rel(rout[i], ain[i]) > 1e-12) fails++;
        }
        if (n > 0u) {
            size_t need = wubu_curvature_batch_scratch_bytes(n);
            void *scr = wubu_aligned_alloc(64u, need);
            if (!scr) {
                fails++;
            } else {
                if (wubu_curvature_from_raw_batch_scratch(ain, 0.0, out, n,
                                                          scr, need) != 0) fails++;
                if (wubu_raw_from_curvature_batch_scratch(out, 0.0, rout, n,
                                                          scr, need) != 0) fails++;
                if (wubu_curvature_from_raw_batch_scratch(ain, 0.0, out, n,
                                                          scr, need - 1u) != -1) fails++;
                wubu_aligned_free(scr);
            }
        }
    }
    wubu_curvature_from_raw_batch(NULL, 0.0, NULL, 0u);
    wubu_raw_from_curvature_batch(NULL, 0.0, NULL, 0u);
    if (wubu_curvature_from_raw_batch_scratch(NULL, 0.0, obuf, 0u, NULL, 0u) != 0) fails++;
    return fails;
}

static size_t wubu_space_selftest_radam_init(void)
{
    const WuBuSpaceConfig *cfg = wubu_space_config_get();
    static const size_t dims[] = {
        1u, 2u, 3u, 4u, 5u, 7u, 8u, 15u, 16u, 17u, 31u, 32u, 33u,
        63u, 64u, 65u, 255u, 256u, 257u
    };
    size_t fails = 0;
    WuBuRAdamState st;
    memset(&st, 0, sizeof(st));
    if (wubu_radam_init(NULL, 4u) != -1) fails++;
    if (wubu_radam_init(&st, 0u) != -1) fails++;
    if (wubu_radam_init(&st, cfg->radam_max_dim + 1u) != -3) fails++;
    for (size_t i = 0; i < sizeof(dims) / sizeof(dims[0]); i++) {
        memset(&st, 0, sizeof(st));
        if (wubu_radam_init(&st, dims[i]) != 0) {
            fails++;
            continue;
        }
        if (st.dim != dims[i] || st.t != 0 || !st.m) fails++;
        wubu_radam_destroy(&st);
    }
    return fails;
}

static size_t wubu_space_selftest_fuzz(void)
{
    const WuBuSpaceConfig *cfg = wubu_space_config_get();
    const double specials[] = {
        0.0, -0.0, NAN, INFINITY, -INFINITY, DBL_MAX, -DBL_MAX,
        DBL_MIN, -DBL_MIN, 4.9406564584124654e-324, -4.9406564584124654e-324,
        cfg->alpha_min, cfg->alpha_max, cfg->alpha_min - 1.0, cfg->alpha_max + 1.0,
        1.0, -1.0, 1e300, -1e300, 1e-300, -1e-300
    };
    size_t fails = 0;
    size_t ns = sizeof(specials) / sizeof(specials[0]);
    for (size_t i = 0; i < ns; i++) {
        for (size_t j = 0; j < ns; j++) {
            double c = wubu_curvature_from_raw(specials[i], specials[j]);
            double a = wubu_raw_from_curvature(specials[i], specials[j]);
            if (!isfinite(c) || !(c > 0.0)) fails++;
            if (!isfinite(a)) fails++;
        }
        double d = wubu_curvature_d_raw(specials[i]);
        if (!isfinite(d) || d < 0.0 || d > 1.0) fails++;
    }
    uint64_t rng = 0xD1B54A32D192ED03ULL;
    for (int i = 0; i < 10000; i++) {
        uint64_t r = wubu_space_st_next(&rng);
        double sign = (r & 1u) ? -1.0 : 1.0;
        int e = (int)((r >> 1) % 601u) - 300;
        double frac = (double)((r >> 11) & 0xFFFFFFu) / 16777216.0;
        double val = sign * (1.0 + frac) * pow(10.0, (double)e);
        double c = wubu_curvature_from_raw(val, val * 0.5);
        double a = wubu_raw_from_curvature(val, val * 0.5);
        if (!isfinite(c) || !(c > 0.0) || !isfinite(a)) fails++;
    }
    return fails;
}

static size_t wubu_space_selftest_quant(void)
{
    double vals[256], deq[256], hd[256];
    int8_t q[256];
    uint16_t h[256], h2[256];
    size_t fails = 0;
    for (int i = 0; i < 256; i++) vals[i] = 1.0 + (double)i / 255.0;
    double scale = 0.0;
    if (wubu_curvature_encode_q8(vals, 256u, q, &scale) != 0) fails++;
    if (wubu_curvature_decode_q8(q, 256u, scale, deq) != 0) fails++;
    for (int i = 0; i < 256; i++) {
        double rel = fabs(deq[i] - vals[i]) / vals[i];
        if (rel > 0.02) fails++;
    }
    for (int i = 0; i < 256; i++) vals[i] = 0.1 + (double)i * (10.0 / 255.0);
    if (wubu_curvature_fp16_encode(vals, 256u, h) != 0) fails++;
    if (wubu_curvature_fp16_decode(h, 256u, hd) != 0) fails++;
    if (wubu_curvature_fp16_encode(hd, 256u, h2) != 0) fails++;
    for (int i = 0; i < 256; i++) {
        if (h2[i] != h[i]) fails++;
        double rel = fabs(hd[i] - vals[i]) / vals[i];
        if (rel > 0.02) fails++;
    }
    return fails;
}

static size_t wubu_space_selftest_checkpoint(void)
{
    const size_t dim = 33u;
    WuBuRAdamState a, b;
    memset(&a, 0, sizeof(a));
    memset(&b, 0, sizeof(b));
    size_t fails = 0;
    if (wubu_radam_init(&a, dim) != 0) return 1u;
    a.normalise_v = 1;
    a.use_amsgrad = 1;
    a.rectify = 1;
    double xa[33], xb[33], g[33];
    for (size_t i = 0; i < dim; i++) {
        xa[i] = 0.01 * sin((double)i * 0.37);
        g[i] = 0.05 * cos((double)i * 0.21);
    }
    for (int step = 0; step < 4; step++) wubu_radam_step(&a, 0.5, xa, g, 0.03);
    size_t need = wubu_radam_serialized_size(&a);
    if (need == 0u) fails++;
    unsigned char *buf = (unsigned char *)malloc(need ? need : 1u);
    if (!buf) {
        wubu_radam_destroy(&a);
        return fails + 1u;
    }
    size_t wrote = 0;
    if (wubu_radam_serialize(&a, buf, need, &wrote) != 0 || wrote != need) fails++;
    if (wubu_radam_serialize(&a, buf, need - 1u, &wrote) != -2) fails++;
    if (wubu_radam_deserialize(&b, buf, need) != 0) fails++;
    if (b.dim != a.dim || b.t != a.t || b.v != a.v || b.v_max != a.v_max ||
        b.beta1 != a.beta1 || b.beta2 != a.beta2 || b.eps != a.eps ||
        b.normalise_v != a.normalise_v || b.use_amsgrad != a.use_amsgrad ||
        b.rectify != a.rectify) fails++;
    if (memcmp(a.m, b.m, dim * sizeof(double)) != 0) fails++;
    memcpy(xb, xa, sizeof(xa));
    for (int step = 0; step < 6; step++) {
        wubu_radam_step(&a, 0.5, xa, g, 0.03);
        wubu_radam_step(&b, 0.5, xb, g, 0.03);
    }
    if (memcmp(xa, xb, sizeof(xa)) != 0) fails++;
    if (memcmp(a.m, b.m, dim * sizeof(double)) != 0) fails++;
    if (a.t != b.t || a.v != b.v || a.v_max != b.v_max) fails++;
    unsigned char *bad = (unsigned char *)malloc(need);
    if (bad) {
        memcpy(bad, buf, need);
        bad[need - 1u] ^= 0x5Au;
        if (wubu_radam_deserialize(&b, bad, need) != -4) fails++;
        free(bad);
    }
    if (wubu_radam_deserialize(&b, buf, need - 1u) != -3) fails++;
    free(buf);
    wubu_radam_destroy(&a);
    wubu_radam_destroy(&b);
    return fails;
}

static size_t wubu_space_selftest_radam_steps(void)
{
    const WuBuSpaceConfig *cfg = wubu_space_config_get();
    static const size_t dims[] = {
        1u, 2u, 3u, 4u, 7u, 15u, 16u, 17u, 31u, 33u, 64u, 257u
    };
    size_t fails = 0;
    for (size_t di = 0; di < sizeof(dims) / sizeof(dims[0]); di++) {
        size_t d = dims[di];
        WuBuRAdamState st;
        memset(&st, 0, sizeof(st));
        if (wubu_radam_init(&st, d) != 0) {
            fails++;
            continue;
        }
        double *x = (double *)calloc(d + 1u, sizeof(double));
        double *g = (double *)calloc(d + 1u, sizeof(double));
        if (!x || !g) {
            free(x);
            free(g);
            wubu_radam_destroy(&st);
            fails++;
            continue;
        }
        double *xp = x + 1;
        double *gp = g + 1;
        for (size_t i = 0; i < d; i++) {
            xp[i] = 0.01 * sin((double)(i + 1u));
            gp[i] = 0.03 * cos((double)(i + 1u));
        }
        int bad = 0;
        for (int step = 0; step < 8; step++) {
            wubu_radam_step(&st, 0.5, xp, gp, 0.05);
            for (size_t i = 0; i < d; i++) {
                if (!isfinite(xp[i]) || !isfinite(st.m[i])) bad = 1;
            }
            double n2 = wubu_vec_norm_sq(xp, d);
            if (0.5 * n2 > cfg->norm_clamp + 1e-12) bad = 1;
        }
        if (bad) fails++;
        free(x);
        free(g);
        wubu_radam_destroy(&st);
    }
    return fails;
}

static size_t wubu_space_selftest_config(void)
{
    size_t fails = 0;
    WuBuSpaceConfig cfg = wubu_space_config_default();
    char *argv[] = {
        (char *)"--curvature-alpha-min", (char *)"-20",
        (char *)"--curvature-alpha-max=20",
        (char *)"--radam-beta1", (char *)"0.85",
        (char *)"--radam-beta2", (char *)"0.995",
        (char *)"--radam-max-dim", (char *)"4096"
    };
    int consumed = 0;
    if (wubu_space_config_parse_cli(&cfg, 9, argv, &consumed) != 0) fails++;
    if (consumed != 5) fails++;
    if (cfg.alpha_min != -20.0 || cfg.alpha_max != 20.0 ||
        cfg.radam_beta1 != 0.85 || cfg.radam_beta2 != 0.995 ||
        cfg.radam_max_dim != 4096u) fails++;
    if (wubu_space_config_validate(&g_wubu_space_cfg) != 0) fails++;
    WuBuSpaceConfig bad = cfg;
    bad.alpha_min = bad.alpha_max;
    if (wubu_space_config_validate(&bad) == 0) fails++;
    return fails;
}

static size_t wubu_space_selftest_telemetry(void)
{
    size_t fails = 0;
    char buf[512];
    int n = wubu_space_telemetry_jsonl(buf, sizeof(buf));
    if (n <= 0) fails++;
    if (!strstr(buf, "\"calls\"")) fails++;
    if (!strstr(buf, "\"max_roundtrip_err\"")) fails++;
    if (!strstr(buf, "\"elapsed_ns\"")) fails++;
    if (wubu_space_telemetry_jsonl(NULL, 0u) != -1) fails++;
    return fails;
}

int wubu_space_self_test(uint64_t seed, size_t *out_failures)
{
    (void)seed;
    size_t fails = 0;
    fails += wubu_space_selftest_roundtrip();
    fails += wubu_space_selftest_boundaries();
    fails += wubu_space_selftest_radam_init();
    fails += wubu_space_selftest_fuzz();
    fails += wubu_space_selftest_quant();
    fails += wubu_space_selftest_checkpoint();
    fails += wubu_space_selftest_radam_steps();
    fails += wubu_space_selftest_config();
    fails += wubu_space_selftest_telemetry();
    if (out_failures) *out_failures = fails;
    return (fails == 0u) ? 0 : 1;
}

size_t wubu_space_self_test_failures(void)
{
    return __atomic_load_n(&g_wubu_space_selftest_failures, __ATOMIC_ACQUIRE);
}

static void wubu_space_maybe_run_self_test(void)
{
    static int state = 0;
    int expected = 0;
    if (!__atomic_compare_exchange_n(&state, &expected, 1, 0,
                                     __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE))
        return;
    size_t fails = 0;
    (void)wubu_space_self_test(0x9E3779B97F4A7C15ULL, &fails);
    __atomic_store_n(&g_wubu_space_selftest_failures, fails, __ATOMIC_RELEASE);
    __atomic_store_n(&state, 2, __ATOMIC_RELEASE);
    if (fails != 0u)
        fprintf(stderr, "[wubu-space] built-in self-check reported %zu failure(s)\n", fails);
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

/* ---------------------------------------------------------------------------
 * Lorentz hyperboloid model (sectional curvature -c).
 *
 * Poincare ball point u (c ||u||^2 < 1) lifts to the upper sheet of the
 * hyperboloid {x : -x_t^2 + ||x_s||^2 = -1} via
 *     x_t = (1 + c||u||^2) / (1 - c||u||^2)
 *     x_s = 2 sqrt(c) u / (1 - c||u||^2)
 * and the inverse map is
 *     u   = x_s / (sqrt(c) (1 + x_t)).
 * Both directions clamp the ball norm / time coordinate at the boundary so the
 * inverse cannot divide by zero.  The Minkowski inner product is
 *     <x, y>_L = -x_t y_t + x_s . y_s
 * and the readout score uses -<h(u), h(p)>_L.
 * ------------------------------------------------------------------------- */

static double lorentz_safe_curv(double c)
{
    return (c > 0.0 && isfinite(c)) ? c : 1.0;
}

double wubu_lorentz_ball_limit(double c)
{
    c = lorentz_safe_curv(c);
    double r2 = (1.0 - WUBU_BALL_EPS) / c;
    return (r2 > 0.0) ? sqrt(r2) : 0.0;
}

static double lorentz_time_limit(double c)
{
    (void)c;
    double cmax = 1.0 - WUBU_BALL_EPS;
    if (cmax <= 0.0) return 1.0;
    /* (1 + c r^2)/(1 - c r^2) evaluated at c r^2 = 1 - eps */
    return (1.0 + cmax) / (1.0 - cmax);
}

void wubu_lorentz_poincare_to_hyperboloid(double c, const double *u, size_t d,
                                          double *x_s, double *x_t)
{
    c = lorentz_safe_curv(c);
    double r2 = wubu_vec_norm_sq(u, d);
    double cmax = 1.0 - WUBU_BALL_EPS;
    double scale = 1.0;
    if (c * r2 > cmax && r2 > 0.0) scale = sqrt(cmax / (c * r2));
    double r2c = r2 * scale * scale;
    double a = 1.0 - c * r2c;
    if (a < WUBU_BALL_EPS) a = WUBU_BALL_EPS;
    double sc = sqrt(c);
    if (x_s) {
        for (size_t i = 0; i < d; i++) x_s[i] = (2.0 * sc * scale * u[i]) / a;
    }
    double t = (1.0 + c * r2c) / a;
    double tmax = lorentz_time_limit(c);
    if (!isfinite(t) || t > tmax) t = tmax;
    if (t < 1.0) t = 1.0;
    if (x_t) *x_t = t;
}

int wubu_lorentz_hyperboloid_to_poincare(double c, double x_t, const double *x_s,
                                         size_t d, double *out)
{
    if (!out || !x_s || d == 0u) return -1;
    c = lorentz_safe_curv(c);
    double tmax = lorentz_time_limit(c);
    if (!isfinite(x_t)) return -2;
    if (x_t < 1.0) x_t = 1.0;
    if (x_t > tmax) x_t = tmax;
    double denom = sqrt(c) * (1.0 + x_t);
    if (!(denom > 0.0)) return -3;
    for (size_t i = 0; i < d; i++) out[i] = x_s[i] / denom;
    return 0;
}

double wubu_lorentz_minkowski_dot(double x_t, const double *x_s,
                                  double y_t, const double *y_s, size_t d)
{
    double dot = 0.0;
    for (size_t i = 0; i < d; i++) dot += x_s[i] * y_s[i];
    return dot - x_t * y_t;
}

/* Smooth radial map into the ball: u = x * (L tanh(||x||/s) / ||x||), with
 * L = sqrt((1 - eps)/c) the ball radius and s = sqrt(d) the natural ambient
 * RMS-norm scale.  Typical hidden states map near L*tanh(1) ~ 0.76 L, well
 * away from the boundary clamp, while preserving direction. */
static void lorentz_proj_radial(double c, double r, double s, double *h, double *hp)
{
    double L = wubu_lorentz_ball_limit(c);
    if (!(r > 1e-12) || !(L > 0.0) || !(s > 0.0)) {
        *h = (L > 0.0) ? 1.0 : 0.0;
        *hp = 0.0;
        return;
    }
    double th = tanh(r / s);
    double phi = L * th;
    *h = phi / r;
    double dphi = (L / s) * (1.0 - th * th);
    *hp = (dphi * r - phi) / (r * r);
}

void wubu_lorentz_project_to_ball(double c, const double *x, double *u, size_t d)
{
    c = lorentz_safe_curv(c);
    double r = sqrt(wubu_vec_norm_sq(x, d));
    double h = 1.0, hp = 0.0;
    lorentz_proj_radial(c, r, sqrt((double)d), &h, &hp);
    (void)hp;
    for (size_t i = 0; i < d; i++) u[i] = x[i] * h;
}

void wubu_lorentz_project_to_ball_bwd(double c, const double *x, const double *du,
                                      double *dx_acc, size_t d)
{
    c = lorentz_safe_curv(c);
    double r = sqrt(wubu_vec_norm_sq(x, d));
    double h = 1.0, hp = 0.0;
    lorentz_proj_radial(c, r, sqrt((double)d), &h, &hp);
    double dot = 0.0;
    for (size_t i = 0; i < d; i++) dot += x[i] * du[i];
    double coef = (r > 1e-12) ? (hp * dot / r) : 0.0;
    for (size_t i = 0; i < d; i++) dx_acc[i] += h * du[i] + coef * x[i];
}

double wubu_lorentz_score(double c, const double *u, const double *p, size_t d)
{
    c = lorentz_safe_curv(c);
    double ru = wubu_vec_norm_sq(u, d);
    double rp = wubu_vec_norm_sq(p, d);
    double cmax = 1.0 - WUBU_BALL_EPS;
    double su = 1.0, sp = 1.0;
    if (c * ru > cmax && ru > 0.0) su = sqrt(cmax / (c * ru));
    if (c * rp > cmax && rp > 0.0) sp = sqrt(cmax / (c * rp));
    double ur2 = ru * su * su;
    double pr2 = rp * sp * sp;
    double au = 1.0 - c * ur2;
    double ap = 1.0 - c * pr2;
    if (au < WUBU_BALL_EPS) au = WUBU_BALL_EPS;
    if (ap < WUBU_BALL_EPS) ap = WUBU_BALL_EPS;
    double cross = 0.0;
    for (size_t i = 0; i < d; i++) cross += u[i] * p[i];
    cross *= su * sp;
    double ht_u = (1.0 + c * ur2) / au;
    double ht_p = (1.0 + c * pr2) / ap;
    double ht_max = lorentz_time_limit(c);
    if (ht_u > ht_max) ht_u = ht_max;
    if (ht_p > ht_max) ht_p = ht_max;
    double hs_dot = 4.0 * c * cross / (au * ap);
    return ht_u * ht_p - hs_dot;
}

double wubu_lorentz_score_bwd(double c, const double *u, const double *p,
                              double dscore, double *du_acc, double *dp_acc, size_t d)
{
    c = lorentz_safe_curv(c);
    double ru = wubu_vec_norm_sq(u, d);
    double rp = wubu_vec_norm_sq(p, d);
    double cmax = 1.0 - WUBU_BALL_EPS;
    double su = 1.0, sp = 1.0;
    if (c * ru > cmax && ru > 0.0) su = sqrt(cmax / (c * ru));
    if (c * rp > cmax && rp > 0.0) sp = sqrt(cmax / (c * rp));
    double ur2 = ru * su * su;
    double pr2 = rp * sp * sp;
    double au = 1.0 - c * ur2;
    double ap = 1.0 - c * pr2;
    if (au < WUBU_BALL_EPS) au = WUBU_BALL_EPS;
    if (ap < WUBU_BALL_EPS) ap = WUBU_BALL_EPS;
    double cross = 0.0;
    for (size_t i = 0; i < d; i++) cross += su * u[i] * sp * p[i];
    double ht_u = (1.0 + c * ur2) / au;
    double ht_p = (1.0 + c * pr2) / ap;
    double ht_max = lorentz_time_limit(c);
    if (ht_u > ht_max) ht_u = ht_max;
    if (ht_p > ht_max) ht_p = ht_max;
    double score = ht_u * ht_p - 4.0 * c * cross / (au * ap);
    if (dscore == 0.0) return score;
    if (du_acc) {
        double coef = 4.0 * c * dscore / (au * au * ap);
        for (size_t i = 0; i < d; i++) {
            double ui = su * u[i], pi = sp * p[i];
            double g = coef * ((1.0 + c * pr2) * ui - au * pi - 2.0 * c * cross * ui);
            du_acc[i] += g * su;
        }
    }
    if (dp_acc) {
        double coef = 4.0 * c * dscore / (ap * ap * au);
        for (size_t i = 0; i < d; i++) {
            double ui = su * u[i], pi = sp * p[i];
            double g = coef * ((1.0 + c * ur2) * pi - ap * ui - 2.0 * c * cross * pi);
            dp_acc[i] += g * sp;
        }
    }
    return score;
}

/* ---------------------------------------------------------------------------
 * On-manifold Poincare ball flow matching.
 *
 * Geodesic path: mu_t = exp_{x0}(t * log_{x0}(x1)).
 * Constant-speed target velocity: v_t = log_{mu_t}(x1) / (1 - t), which is a
 * tangent vector at mu_t (parallel transport of the shooting vector).
 * Heun integration is predictor-corrector on the ball: predict with exp_x,
 * evaluate the field at the prediction, parallel transport the second tangent
 * back to x, average and re-project with exp_x, then clamp inside the ball.
 * Tangent noise samples Gaussian tangent vectors at x and maps them through
 * the exponential map, so noised points never leave the ball.
 * ------------------------------------------------------------------------- */

static uint64_t ball_flow_mix64(uint64_t z)
{
    z += 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static double ball_flow_uniform(uint64_t seed, uint64_t idx)
{
    uint64_t h = ball_flow_mix64(seed ^ (idx * 0xD1B54A32D192ED03ULL));
    return (double)(h >> 11) * (1.0 / 9007199254740992.0);
}

static double ball_flow_normal(uint64_t seed, uint64_t idx)
{
    uint64_t s = seed ^ (idx * 0x9E3779B97F4A7C15ULL);
    uint64_t a = ball_flow_mix64(s);
    uint64_t b = ball_flow_mix64(s ^ 0xA5A5A5A5A5A5A5A5ULL);
    double u1 = ((double)(a >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    double u2 = (double)(b >> 11) * (1.0 / 9007199254740992.0);
    double r = sqrt(-2.0 * log(u1));
    return r * cos(6.28318530717958647692 * u2);
}

void wubu_ball_flow_geodesic(double c, const double *x0, const double *x1,
                             double t, double *out, size_t d)
{
    if (!x0 || !x1 || !out || d == 0u) return;
    if (t <= 0.0) { memcpy(out, x0, d * sizeof(double)); return; }
    if (t >= 1.0) { memcpy(out, x1, d * sizeof(double)); return; }
    double stack_v[256];
    double *v = (d <= 256u) ? stack_v : (double *)malloc(d * sizeof(double));
    if (!v) { memcpy(out, x0, d * sizeof(double)); return; }
    wubu_log_map_x(c, x0, x1, v, d);
    for (size_t j = 0; j < d; j++) v[j] *= t;
    wubu_exp_map_x(c, x0, v, out, d);
    wubu_ball_barrier(c, WUBU_BALL_EPS, out, out, d);
    if (v != stack_v) free(v);
}

void wubu_ball_flow_target_velocity(double c, const double *x0, const double *x1,
                                    double t, double *v_out, size_t d)
{
    if (!x0 || !x1 || !v_out || d == 0u) return;
    double tt = t;
    if (tt < 0.0) tt = 0.0;
    if (tt > 0.999999) tt = 0.999999;
    double stack_mu[256];
    double *mu = (d <= 256u) ? stack_mu : (double *)malloc(d * sizeof(double));
    if (!mu) return;
    wubu_ball_flow_geodesic(c, x0, x1, tt, mu, d);
    wubu_log_map_x(c, mu, x1, v_out, d);
    double inv = 1.0 / (1.0 - tt);
    for (size_t j = 0; j < d; j++) v_out[j] *= inv;
    if (mu != stack_mu) free(mu);
}

void wubu_ball_flow_transport(double c, const double *x0, const double *x1,
                              const double *v0, double *v1, size_t d)
{
    if (!x0 || !x1 || !v0 || !v1 || d == 0u) return;
    wubu_parallel_transport(c, x0, x1, v0, v1, d);
}

/* Lift a ball coordinate derivative v at p into the hyperboloid tangent and
 * return <P, V>_L (zero for a true manifold tangent, up to round-off). */
double wubu_ball_flow_lorentz_residual(double c, const double *p, const double *v, size_t d)
{
    if (!p || !v || d == 0u) return 0.0;
    double cc = (c > 0.0 && isfinite(c)) ? c : 1.0;
    double r2 = wubu_vec_norm_sq(p, d);
    double a = 1.0 - cc * r2;
    if (a < WUBU_BALL_EPS) a = WUBU_BALL_EPS;
    double pv = 0.0;
    for (size_t i = 0; i < d; i++) pv += p[i] * v[i];
    double sc = sqrt(cc);
    double Pt = (1.0 + cc * r2) / a;
    double dPt = 4.0 * cc * pv / (a * a);
    double dot_s = 0.0;
    for (size_t i = 0; i < d; i++) {
        double Ps = 2.0 * sc * p[i] / a;
        double dPs = 2.0 * sc * (v[i] / a + 2.0 * cc * p[i] * pv / (a * a));
        dot_s += Ps * dPs;
    }
    return dot_s - Pt * dPt;
}

void wubu_ball_flow_tangent_project(double c, const double *p, double *v, size_t d)
{
    if (!p || !v || d == 0u) return;
    double cc = (c > 0.0 && isfinite(c)) ? c : 1.0;
    double r2 = wubu_vec_norm_sq(p, d);
    double a = 1.0 - cc * r2;
    if (a < WUBU_BALL_EPS) a = WUBU_BALL_EPS;
    double pv = 0.0;
    for (size_t i = 0; i < d; i++) pv += p[i] * v[i];
    double sc = sqrt(cc);
    double Pt = (1.0 + cc * r2) / a;
    double dPt = 4.0 * cc * pv / (a * a);
    double Qs[256], Qv[256];
    double *Qs_p = (d <= 256u) ? Qs : (double *)malloc(d * sizeof(double));
    double *Qv_p = (d <= 256u) ? Qv : (double *)malloc(d * sizeof(double));
    if (!Qs_p || !Qv_p) { if (Qs_p != Qs) free(Qs_p); if (Qv_p != Qv) free(Qv_p); return; }
    double res = 0.0;
    for (size_t i = 0; i < d; i++) {
        double Ps = 2.0 * sc * p[i] / a;
        double dPs = 2.0 * sc * (v[i] / a + 2.0 * cc * p[i] * pv / (a * a));
        Qs_p[i] = Ps;
        Qv_p[i] = dPs;
        res += Ps * dPs;
    }
    res -= Pt * dPt;
    /* Project V -> V + res * P (P has <P,P>_L = -1). */
    double Qt = dPt + res * Pt;
    for (size_t i = 0; i < d; i++) {
        double Qs_t = Qv_p[i] + res * Qs_p[i];
        v[i] = (a / (2.0 * sc)) * Qs_t - 0.5 * p[i] * Qt;
    }
    if (Qs_p != Qs) free(Qs_p);
    if (Qv_p != Qv) free(Qv_p);
}

void wubu_ball_flow_tangent_noise(double c, double *x, size_t d, double sigma, uint64_t seed)
{
    if (!x || d == 0u) return;
    if (!(sigma > 0.0) || !isfinite(sigma)) return;
    double stack_v[256], stack_y[256];
    double *v = (d <= 256u) ? stack_v : (double *)malloc(d * sizeof(double));
    double *y = (d <= 256u) ? stack_y : (double *)malloc(d * sizeof(double));
    if (!v || !y) { if (v != stack_v) free(v); if (y != stack_y) free(y); return; }
    for (size_t j = 0; j < d; j++) v[j] = sigma * ball_flow_normal(seed, j);
    wubu_exp_map_x(c, x, v, y, d);
    wubu_ball_barrier(c, WUBU_BALL_EPS, y, y, d);
    memcpy(x, y, d * sizeof(double));
    if (v != stack_v) free(v);
    if (y != stack_y) free(y);
}

void wubu_ball_flow_heun_step(double c, const double *x, double *x_next,
                              double t, double dt, WuBuBallFlowVelocityFn fn,
                              void *ctx, size_t d)
{
    if (!x || !x_next || !fn || d == 0u) return;
    double stack_v1[256], stack_v2[256], stack_mid[256], stack_pred[256], stack_vf[256];
    double *v1 = (d <= 256u) ? stack_v1 : (double *)malloc(d * sizeof(double));
    double *v2 = (d <= 256u) ? stack_v2 : (double *)malloc(d * sizeof(double));
    double *mid = (d <= 256u) ? stack_mid : (double *)malloc(d * sizeof(double));
    double *pred = (d <= 256u) ? stack_pred : (double *)malloc(d * sizeof(double));
    double *vf = (d <= 256u) ? stack_vf : (double *)malloc(d * sizeof(double));
    if (!v1 || !v2 || !mid || !pred || !vf) {
        if (v1 != stack_v1) free(v1);
        if (v2 != stack_v2) free(v2);
        if (mid != stack_mid) free(mid);
        if (pred != stack_pred) free(pred);
        if (vf != stack_vf) free(vf);
        memcpy(x_next, x, d * sizeof(double));
        return;
    }
    fn(x, t, v1, ctx);
    for (size_t j = 0; j < d; j++) mid[j] = dt * v1[j];
    wubu_exp_map_x(c, x, mid, pred, d);
    wubu_ball_barrier(c, WUBU_BALL_EPS, pred, pred, d);
    fn(pred, t + dt, v2, ctx);
    wubu_parallel_transport(c, pred, x, v2, vf, d);
    for (size_t j = 0; j < d; j++) {
        mid[j] = 0.5 * dt * (v1[j] + vf[j]);
    }
    wubu_exp_map_x(c, x, mid, x_next, d);
    wubu_ball_barrier(c, WUBU_BALL_EPS, x_next, x_next, d);
    if (v1 != stack_v1) free(v1);
    if (v2 != stack_v2) free(v2);
    if (mid != stack_mid) free(mid);
    if (pred != stack_pred) free(pred);
    if (vf != stack_vf) free(vf);
}

typedef struct {
    double c;
    const double *x0;
    const double *x1;
    size_t d;
} WuBuBallFlowTargetCtx;

/* Finite-at-t=1 representation of the geodesic target field:
 * parallel transport of the shooting vector log_{x0}(x1) to the geodesic
 * point mu_t and then to x.  Along the trajectory this equals
 * log_x(x1)/(1-t), but it stays finite as t -> 1. */
static void wubu_ball_flow_target_field(const double *x, double t, double *v, void *ctx)
{
    WuBuBallFlowTargetCtx *tc = (WuBuBallFlowTargetCtx *)ctx;
    double tt = t;
    if (tt < 0.0) tt = 0.0;
    if (tt > 1.0) tt = 1.0;
    double shoot[256], mu[256], vmu[256];
    double *shoot_p = (tc->d <= 256u) ? shoot : (double *)malloc(tc->d * sizeof(double));
    double *mu_p = (tc->d <= 256u) ? mu : (double *)malloc(tc->d * sizeof(double));
    double *vmu_p = (tc->d <= 256u) ? vmu : (double *)malloc(tc->d * sizeof(double));
    if (!shoot_p || !mu_p || !vmu_p) {
        if (shoot_p != shoot) free(shoot_p);
        if (mu_p != mu) free(mu_p);
        if (vmu_p != vmu) free(vmu_p);
        for (size_t j = 0; j < tc->d; j++) v[j] = 0.0;
        return;
    }
    wubu_log_map_x(tc->c, tc->x0, tc->x1, shoot_p, tc->d);
    wubu_ball_flow_geodesic(tc->c, tc->x0, tc->x1, tt, mu_p, tc->d);
    wubu_parallel_transport(tc->c, tc->x0, mu_p, shoot_p, vmu_p, tc->d);
    wubu_parallel_transport(tc->c, mu_p, x, vmu_p, v, tc->d);
    if (shoot_p != shoot) free(shoot_p);
    if (mu_p != mu) free(mu_p);
    if (vmu_p != vmu) free(vmu_p);
}

int wubu_ball_flow_heun_path(double c, const double *x0, const double *x1,
                             double *path, int steps, size_t d,
                             double *out_off_manifold)
{
    if (!x0 || !x1 || !path || steps <= 0 || d == 0u) return -1;
    double max_off = 0.0;
    memcpy(path, x0, d * sizeof(double));
    WuBuBallFlowTargetCtx tc = { (c > 0.0) ? c : 1.0, x0, x1, d };
    double dt = 1.0 / (double)steps;
    for (int s = 0; s < steps; s++) {
        const double *cur = path + (size_t)s * d;
        double *nxt = path + (size_t)(s + 1) * d;
        wubu_ball_flow_heun_step(c, cur, nxt, (double)s * dt, dt,
                                 wubu_ball_flow_target_field, &tc, d);
        double n2 = wubu_vec_norm_sq(nxt, d);
        double over = ((c > 0.0) ? c : 1.0) * n2 - (1.0 - WUBU_BALL_EPS);
        if (over > max_off) max_off = over;
    }
    if (out_off_manifold) *out_off_manifold = max_off;
    return 0;
}

typedef struct {
    const float *w;
    const float *b;
    const float *wt;
    size_t d;
} WuBuBallFlowLinearCtx;

static void wubu_ball_flow_linear_field(const double *x, double t, double *v, void *ctx)
{
    const WuBuBallFlowLinearCtx *lc = (const WuBuBallFlowLinearCtx *)ctx;
    for (size_t j = 0; j < lc->d; j++) {
        const float *row = lc->w + j * lc->d;
        double acc = (double)lc->b[j] + (double)lc->wt[j] * t;
        for (size_t k = 0; k < lc->d; k++) acc += (double)row[k] * x[k];
        v[j] = acc;
    }
}

/* Reverse one on-manifold Heun step (exact derivative of the forward step
 * used in wubu_ball_flow_heun_step for the learned linear velocity field). */
static void wubu_ball_flow_heun_step_bwd(
    double c, const double *x, const double *v1, const double *pred,
    const double *v2, const double *vf, double t, double dt,
    const double *g_next, const float *w,
    double *dx_acc, double *dw_acc, double *db_acc, double *dwt_acc, size_t d)
{
    double *dx = (double *)calloc(d, sizeof(double));
    double *dv1 = (double *)calloc(d, sizeof(double));
    double *dv2 = (double *)calloc(d, sizeof(double));
    double *dvf = (double *)calloc(d, sizeof(double));
    double *dpred = (double *)calloc(d, sizeof(double));
    double *vec = (double *)calloc(d, sizeof(double));
    double *tmp = (double *)calloc(d, sizeof(double));
    double *tmp2 = (double *)calloc(d, sizeof(double));
    double *tmp3 = (double *)calloc(d, sizeof(double));
    double *y_exp = (double *)calloc(d, sizeof(double));
    if (!dx || !dv1 || !dv2 || !dvf || !dpred || !vec || !tmp || !tmp2 || !tmp3 || !y_exp) {
        free(dx); free(dv1); free(dv2); free(dvf); free(dpred);
        free(vec); free(tmp); free(tmp2); free(tmp3); free(y_exp);
        return;
    }
    /* x_next = smooth_proj(exp_x(x, 0.5*dt*(v1 + vf))) */
    for (size_t j = 0; j < d; j++) vec[j] = 0.5 * dt * (v1[j] + vf[j]);
    wubu_exp_map_x(c, x, vec, y_exp, d);
    memset(tmp, 0, d * sizeof(double));
    wubu_ball_barrier_bwd(c, WUBU_BALL_EPS, y_exp, g_next, tmp, NULL, d);
    wubu_exp_map_x_bwd(c, x, vec, tmp, dx, tmp2, NULL, d);
    for (size_t j = 0; j < d; j++) {
        dv1[j] = 0.5 * dt * tmp2[j];
        dvf[j] = 0.5 * dt * tmp2[j];
    }
    /* vf = PT_{pred -> x}(v2) */
    memset(tmp, 0, d * sizeof(double));
    memset(tmp2, 0, d * sizeof(double));
    wubu_parallel_transport_bwd(c, pred, x, v2, dvf, tmp, dpred, tmp2, NULL, d);
    for (size_t j = 0; j < d; j++) {
        dx[j] += tmp[j];
        dv2[j] += tmp2[j];
    }
    /* v2 = W pred + b + wt (t + dt) */
    for (size_t j = 0; j < d; j++) {
        db_acc[j] += dv2[j];
        dwt_acc[j] += dv2[j] * (t + dt);
        for (size_t k = 0; k < d; k++) {
            dw_acc[j * d + k] += dv2[j] * pred[k];
            dpred[k] += dv2[j] * (double)w[j * d + k];
        }
    }
    /* pred = smooth_proj(exp_x(x, dt*v1)) */
    for (size_t j = 0; j < d; j++) vec[j] = dt * v1[j];
    wubu_exp_map_x(c, x, vec, y_exp, d);
    memset(tmp, 0, d * sizeof(double));
    wubu_ball_barrier_bwd(c, WUBU_BALL_EPS, y_exp, dpred, tmp, NULL, d);
    wubu_exp_map_x_bwd(c, x, vec, tmp, tmp3, tmp2, NULL, d);
    for (size_t j = 0; j < d; j++) {
        dx[j] += tmp3[j];
        dv1[j] += dt * tmp2[j];
    }
    /* v1 = W x + b + wt t */
    for (size_t j = 0; j < d; j++) {
        db_acc[j] += dv1[j];
        dwt_acc[j] += dv1[j] * t;
        for (size_t k = 0; k < d; k++) {
            dw_acc[j * d + k] += dv1[j] * x[k];
            dx[k] += dv1[j] * (double)w[j * d + k];
        }
    }
    for (size_t j = 0; j < d; j++) dx_acc[j] += dx[j];
    free(dx); free(dv1); free(dv2); free(dvf); free(dpred);
    free(vec); free(tmp); free(tmp2); free(tmp3); free(y_exp);
}

double wubu_ball_flow_loss_bwd(const float *w, const float *b, const float *wt,
                               const float *h, size_t T, size_t D, double c,
                               double noise, uint64_t seed, int steps,
                               double *gw, double *gb, double *gwt,
                               float *dh, int compute_grad,
                               double *out_off_manifold)
{
    if (!w || !b || !wt || !h || T == 0u || D == 0u) return 0.0;
    if (steps < 1) steps = 1;
    if (steps > 32) steps = 32;
    const double cc = (c > 0.0 && isfinite(c)) ? c : 1.0;
    const double inv_n = 1.0 / ((double)T * (double)D);
    const double scale = 1.0 / sqrt((double)D);
    double loss = 0.0;
    double max_off = 0.0;
    size_t nd = D;
    double *xr = (double *)malloc(nd * sizeof(double));
    double *x1 = (double *)malloc(nd * sizeof(double));
    double *x0 = (double *)malloc(nd * sizeof(double));
    double *mu = (double *)malloc(nd * sizeof(double));
    double *vt = (double *)malloc(nd * sizeof(double));
    double *vp = (double *)malloc(nd * sizeof(double));
    double *vnoise = (double *)malloc(nd * sizeof(double));
    double *gvec = (double *)malloc(nd * sizeof(double));
    double *vec = (double *)malloc(nd * sizeof(double));
    double *ymu = (double *)malloc(nd * sizeof(double));
    double *y0 = (double *)malloc(nd * sizeof(double));
    double *path = (double *)malloc((size_t)(steps + 1) * nd * sizeof(double));
    double *d_x1 = (double *)calloc(nd, sizeof(double));
    double *d_x0 = (double *)calloc(nd, sizeof(double));
    double *d_mu = (double *)calloc(nd, sizeof(double));
    double *d_g = (double *)calloc(nd, sizeof(double));
    double *d_vt = (double *)calloc(nd, sizeof(double));
    double *d_tmp = (double *)calloc(nd, sizeof(double));
    double *d_tmp2 = (double *)calloc(nd, sizeof(double));
    double *d_tmp3 = (double *)calloc(nd, sizeof(double));
    double *g_cur = (double *)calloc(nd, sizeof(double));
    double *g_next = (double *)calloc(nd, sizeof(double));
    double *h_v1 = (double *)calloc(nd, sizeof(double));
    double *h_pred = (double *)calloc(nd, sizeof(double));
    double *h_v2 = (double *)calloc(nd, sizeof(double));
    double *h_vf = (double *)calloc(nd, sizeof(double));
    if (!xr || !x1 || !x0 || !mu || !vt || !vp || !vnoise || !gvec || !vec ||
        !ymu || !y0 || !path || !d_x1 || !d_x0 || !d_mu || !d_g || !d_vt ||
        !d_tmp || !d_tmp2 || !d_tmp3 || !g_cur || !g_next || !h_v1 ||
        !h_pred || !h_v2 || !h_vf) {
        free(xr); free(x1); free(x0); free(mu); free(vt); free(vp);
        free(vnoise); free(gvec); free(vec); free(ymu); free(y0); free(path);
        free(d_x1); free(d_x0); free(d_mu); free(d_g); free(d_vt);
        free(d_tmp); free(d_tmp2); free(d_tmp3); free(g_cur); free(g_next);
        free(h_v1); free(h_pred); free(h_v2); free(h_vf);
        return 0.0;
    }
    WuBuBallFlowLinearCtx lc = { w, b, wt, D };
    for (size_t i = 0; i < T; i++) {
        const float *hi = h + i * D;
        for (size_t j = 0; j < D; j++) xr[j] = (double)hi[j] * scale;
        wubu_lorentz_project_to_ball(cc, xr, x1, D);
        uint64_t tok_seed = seed ^ (uint64_t)i * 0x9E3779B97F4A7C15ULL;
        for (size_t j = 0; j < D; j++)
            vnoise[j] = noise * ball_flow_normal(tok_seed, j);
        wubu_exp_map_x(cc, x1, vnoise, y0, D);
        wubu_ball_barrier(cc, WUBU_BALL_EPS, y0, x0, D);
        double t = 0.1 + 0.8 * ball_flow_uniform(seed, i + 1u);
        wubu_log_map_x(cc, x0, x1, gvec, D);
        for (size_t j = 0; j < D; j++) vec[j] = t * gvec[j];
        wubu_exp_map_x(cc, x0, vec, ymu, D);
        wubu_ball_barrier(cc, WUBU_BALL_EPS, ymu, mu, D);
        wubu_log_map_x(cc, mu, x1, vt, D);
        double inv_one_minus_t = 1.0 / (1.0 - t);
        for (size_t j = 0; j < D; j++) vt[j] *= inv_one_minus_t;
        for (size_t j = 0; j < D; j++) {
            double acc = (double)b[j] + (double)wt[j] * t;
            const float *row = w + j * D;
            for (size_t k = 0; k < D; k++) acc += (double)row[k] * mu[k];
            vp[j] = acc;
        }
        double off = cc * wubu_vec_norm_sq(mu, D) - (1.0 - WUBU_BALL_EPS);
        if (off > max_off) max_off = off;
        double tok_loss = 0.0;
        for (size_t j = 0; j < D; j++) {
            double diff = vp[j] - vt[j];
            tok_loss += 0.5 * diff * diff * inv_n;
        }
        /* Learned-velocity Heun rollout from (mu, t) to the clean target. */
        double dt = (1.0 - t) / (double)steps;
        memcpy(path, mu, D * sizeof(double));
        for (int s = 0; s < steps; s++) {
            double tau = t + (double)s * dt;
            wubu_ball_flow_heun_step(cc, path + (size_t)s * D,
                                     path + (size_t)(s + 1) * D,
                                     tau, dt, wubu_ball_flow_linear_field, &lc, D);
            off = cc * wubu_vec_norm_sq(path + (size_t)(s + 1) * D, D)
                  - (1.0 - WUBU_BALL_EPS);
            if (off > max_off) max_off = off;
        }
        const double *x_end = path + (size_t)steps * D;
        for (size_t j = 0; j < D; j++) {
            double diff = x_end[j] - x1[j];
            tok_loss += 0.5 * diff * diff * inv_n;
        }
        loss += tok_loss;

        if (compute_grad) {
            for (size_t j = 0; j < D; j++) {
                d_x1[j] = 0.0; d_x0[j] = 0.0; d_mu[j] = 0.0;
                d_g[j] = 0.0; d_vt[j] = 0.0;
            }
            /* Velocity loss: diff = vp - vt. */
            for (size_t j = 0; j < D; j++) {
                double dv = (vp[j] - vt[j]) * inv_n;
                if (gw) {
                    double *grow = gw + j * D;
                    for (size_t k = 0; k < D; k++) grow[k] += dv * mu[k];
                }
                if (gb) gb[j] += dv;
                if (gwt) gwt[j] += dv * t;
                const float *row = w + j * D;
                for (size_t k = 0; k < D; k++) d_mu[k] += dv * (double)row[k];
                d_vt[j] -= dv;
            }
            /* Endpoint loss through the Heun rollout. */
            for (size_t j = 0; j < D; j++) {
                double dv = (x_end[j] - x1[j]) * inv_n;
                g_cur[j] = dv;
                d_x1[j] -= dv;
            }
            for (int s = steps - 1; s >= 0; s--) {
                const double *x = path + (size_t)s * D;
                double tau = t + (double)s * dt;
                wubu_ball_flow_linear_field(x, tau, h_v1, &lc);
                for (size_t j = 0; j < D; j++) vec[j] = dt * h_v1[j];
                wubu_exp_map_x(cc, x, vec, y0, D);
                wubu_ball_barrier(cc, WUBU_BALL_EPS, y0, h_pred, D);
                wubu_ball_flow_linear_field(h_pred, tau + dt, h_v2, &lc);
                wubu_parallel_transport(cc, h_pred, x, h_v2, h_vf, D);
                memset(g_next, 0, D * sizeof(double));
                wubu_ball_flow_heun_step_bwd(cc, x, h_v1, h_pred, h_v2, h_vf,
                                              tau, dt, g_cur, w,
                                              g_next, gw, gb, gwt, D);
                memcpy(g_cur, g_next, D * sizeof(double));
            }
            for (size_t j = 0; j < D; j++) d_mu[j] += g_cur[j];

            /* vt = log_mu(x1) / (1 - t) */
            for (size_t j = 0; j < D; j++) d_tmp[j] = d_vt[j] * inv_one_minus_t;
            wubu_log_map_x_bwd(cc, mu, x1, d_tmp, d_tmp2, d_tmp3, NULL, D);
            for (size_t j = 0; j < D; j++) {
                d_mu[j] += d_tmp2[j];
                d_x1[j] += d_tmp3[j];
            }
            /* mu = smooth_barrier(exp_x(x0, t*gvec)) */
            memset(d_tmp, 0, D * sizeof(double));
            wubu_ball_barrier_bwd(cc, WUBU_BALL_EPS, ymu, d_mu, d_tmp, NULL, D);
            for (size_t j = 0; j < D; j++) vec[j] = t * gvec[j];
            wubu_exp_map_x_bwd(cc, x0, vec, d_tmp, d_tmp2, d_tmp3, NULL, D);
            for (size_t j = 0; j < D; j++) {
                d_x0[j] += d_tmp2[j];
                d_g[j] += t * d_tmp3[j];
            }
            /* gvec = log_x0(x1) */
            wubu_log_map_x_bwd(cc, x0, x1, d_g, d_tmp, d_tmp2, NULL, D);
            for (size_t j = 0; j < D; j++) {
                d_x0[j] += d_tmp[j];
                d_x1[j] += d_tmp2[j];
            }
            /* x0 = smooth_barrier(exp_x(x1, vnoise)) */
            memset(d_tmp, 0, D * sizeof(double));
            wubu_ball_barrier_bwd(cc, WUBU_BALL_EPS, y0, d_x0, d_tmp, NULL, D);
            wubu_exp_map_x_bwd(cc, x1, vnoise, d_tmp, d_tmp2, d_tmp3, NULL, D);
            for (size_t j = 0; j < D; j++) d_x1[j] += d_tmp2[j];
            /* x1 = smooth_proj(xr) */
            if (dh) {
                memset(d_tmp, 0, D * sizeof(double));
                wubu_lorentz_project_to_ball_bwd(cc, xr, d_x1, d_tmp, D);
                for (size_t k = 0; k < D; k++)
                    dh[i * D + k] += (float)(d_tmp[k] * scale);
            }
        }
    }
    free(xr); free(x1); free(x0); free(mu); free(vt); free(vp);
    free(vnoise); free(gvec); free(vec); free(ymu); free(y0); free(path);
    free(d_x1); free(d_x0); free(d_mu); free(d_g); free(d_vt);
    free(d_tmp); free(d_tmp2); free(d_tmp3); free(g_cur); free(g_next);
    free(h_v1); free(h_pred); free(h_v2); free(h_vf);
    if (out_off_manifold) *out_off_manifold = max_off;
    return loss;
}

/* -------------------------------------------------------------------------
 * Hyperbolic VAE on the Poincare ball (WuBuMath test_wubu_hvae /
 * test_wubu_hvae_kl contract).
 *
 * Wrapped normal: draw eps ~ N(0, I_d) in the tangent space at mu and map
 * with z = exp_mu^c(sigma * eps). Every sample is on-ball by construction.
 * The log density adds the conformal Jacobian D * log(lambda_c(z)) to the
 * tangent-space Gaussian. The KL between two wrapped normals has no closed
 * form, so we use the exact closed-form diagonal-Gaussian KL in the exact
 * origin tangent chart u = log_0^c(mu) (curvature enters through log_0).
 * ------------------------------------------------------------------------- */

static uint64_t hvae_mix64(uint64_t z)
{
    z += 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static double hvae_normal(uint64_t seed, uint64_t idx)
{
    uint64_t s = seed ^ (idx * 0x9E3779B97F4A7C15ULL);
    uint64_t a = hvae_mix64(s);
    uint64_t b = hvae_mix64(s ^ 0xA5A5A5A5A5A5A5A5ULL);
    double u1 = ((double)(a >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    double u2 = (double)(b >> 11) * (1.0 / 9007199254740992.0);
    return sqrt(-2.0 * log(u1)) * cos(6.28318530717958647692 * u2);
}

static double hvae_safe_sigma(double sigma)
{
    if (!(sigma > 0.0) || !isfinite(sigma)) return 1e-3;
    if (sigma > 4.0) sigma = 4.0;
    return sigma;
}

void wubu_hvae_sample(double c, const double *mu, double sigma, double *z,
                      size_t d, uint64_t seed)
{
    if (!mu || !z || d == 0u) return;
    double cc = (c > 0.0 && isfinite(c)) ? c : 1.0;
    double *v = (double *)malloc(d * sizeof(double));
    double *u = (double *)malloc(d * sizeof(double));
    if (!v || !u) { free(v); free(u); memcpy(z, mu, d * sizeof(double)); return; }
    wubu_log_map_zero(cc, mu, u, d);
    for (size_t j = 0; j < d; j++)
        v[j] = u[j] + sigma * hvae_normal(seed, j);
    wubu_exp_map_zero(cc, v, z, d);
    wubu_ball_project(cc, z, d, 1e-9);
    free(v); free(u);
}

double wubu_hvae_log_density(double c, const double *z, const double *mu,
                             double sigma, size_t d)
{
    if (!z || !mu || d == 0u) return -INFINITY;
    double cc = (c > 0.0 && isfinite(c)) ? c : 1.0;
    double s = hvae_safe_sigma(sigma);
    double *v = (double *)malloc(d * sizeof(double));
    if (!v) return -INFINITY;
    wubu_log_map_x(cc, mu, z, v, d);
    double n2 = wubu_vec_norm_sq(v, d);
    double nv = sqrt(n2);
    double s2 = s * s;
    double u = sqrt(cc) * nv;
    double jac = 0.0;
    if (u > 1e-8) {
        jac = (double)(d - 1u) * log(sinh(u) / u);
    }
    double ld = -0.5 * (n2 / s2) - 0.5 * (double)d * log(6.28318530717958647692 * s2)
                - jac;
    free(v);
    return ld;
}

double wubu_hvae_kl(double c, const double *mu_q, double sigma_q,
                    const double *mu_p, double sigma_p, size_t d)
{
    if (!mu_q || !mu_p || d == 0u) return 0.0;
    double cc = (c > 0.0 && isfinite(c)) ? c : 1.0;
    double sq = hvae_safe_sigma(sigma_q);
    double sp = hvae_safe_sigma(sigma_p);
    double sq2 = sq * sq, sp2 = sp * sp;
    double *uq = (double *)malloc(d * sizeof(double));
    double *up = (double *)malloc(d * sizeof(double));
    if (!uq || !up) { free(uq); free(up); return 0.0; }
    wubu_log_map_zero(cc, mu_q, uq, d);
    wubu_log_map_zero(cc, mu_p, up, d);
    double diff2 = 0.0;
    for (size_t j = 0; j < d; j++) {
        double dd = uq[j] - up[j];
        diff2 += dd * dd;
    }
    double kl = 0.5 * ((double)d * (sq2 / sp2) + diff2 / sp2
                       - (double)d + (double)d * log(sp2 / sq2));
    free(uq); free(up);
    return kl;
}

double wubu_hvae_kl_prior(double c, const double *mu, double sigma, size_t d)
{
    if (!mu || d == 0u) return 0.0;
    double cc = (c > 0.0 && isfinite(c)) ? c : 1.0;
    double s = hvae_safe_sigma(sigma);
    double s2 = s * s;
    double *u = (double *)malloc(d * sizeof(double));
    if (!u) return 0.0;
    wubu_log_map_zero(cc, mu, u, d);
    double un2 = wubu_vec_norm_sq(u, d);
    double kl = 0.5 * ((double)d * s2 + un2 - (double)d
                       - (double)d * log(s2));
    free(u);
    return kl;
}

double wubu_ball_vae_forward(double c, float *h, size_t T, size_t D, double sigma,
                             uint64_t seed, double *mu_out, double *vnoise_out,
                             double *out_max_bn2)
{
    if (!h || T == 0u || D == 0u || !mu_out || !vnoise_out) return 0.0;
    double cc = (c > 0.0 && isfinite(c)) ? c : 1.0;
    double s = hvae_safe_sigma(sigma);
    double s2 = s * s;
    double scale = 1.0 / sqrt((double)D);
    double *xr = (double *)malloc(D * sizeof(double));
    double *mu = (double *)malloc(D * sizeof(double));
    double *vn = (double *)malloc(D * sizeof(double));
    double *u  = (double *)malloc(D * sizeof(double));
    double *v  = (double *)malloc(D * sizeof(double));
    double *z  = (double *)malloc(D * sizeof(double));
    if (!xr || !mu || !vn || !u || !v || !z) {
        free(xr); free(mu); free(vn); free(u); free(v); free(z);
        return 0.0;
    }
    double kl_sum = 0.0;
    double max_bn2 = 0.0;
    for (size_t t = 0; t < T; t++) {
        const float *ht = h + t * D;
        for (size_t j = 0; j < D; j++) xr[j] = (double)ht[j] * scale;
        wubu_lorentz_project_to_ball(cc, xr, mu, D);
        wubu_log_map_zero(cc, mu, u, D);
        uint64_t tok_seed = seed ^ ((uint64_t)t * 0x9E3779B97F4A7C15ULL);
        for (size_t j = 0; j < D; j++) {
            vn[j] = s * hvae_normal(tok_seed, j);
            v[j] = u[j] + vn[j];
        }
        wubu_exp_map_zero(cc, v, z, D);
        wubu_ball_project(cc, z, D, 1e-9);
        double un2 = wubu_vec_norm_sq(u, D);
        kl_sum += 0.5 * ((double)D * s2 + un2 - (double)D
                         - (double)D * log(s2));
        double bn2 = cc * wubu_vec_norm_sq(z, D);
        if (bn2 > max_bn2) max_bn2 = bn2;
        for (size_t j = 0; j < D; j++) {
            mu_out[t * D + j] = mu[j];
            vnoise_out[t * D + j] = vn[j];
            h[t * D + j] = (float)z[j];
        }
    }
    free(xr); free(mu); free(vn); free(u); free(v); free(z);
    if (out_max_bn2) *out_max_bn2 = max_bn2;
    return kl_sum / (double)T;
}

void wubu_ball_vae_backward(double c, const double *mu, const double *vnoise,
                            const float *h_in, size_t T, size_t D, double sigma,
                            double weight, const float *dz, float *dh)
{
    if (!mu || !vnoise || !h_in || !dz || !dh || T == 0u || D == 0u) return;
    (void)sigma;
    double cc = (c > 0.0 && isfinite(c)) ? c : 1.0;
    double scale = 1.0 / sqrt((double)D);
    double kl_scale = weight / (double)T;
    double *d_z = (double *)malloc(D * sizeof(double));
    double *u = (double *)malloc(D * sizeof(double));
    double *v = (double *)malloc(D * sizeof(double));
    double *dv = (double *)malloc(D * sizeof(double));
    double *d_u = (double *)malloc(D * sizeof(double));
    double *d_mu = (double *)malloc(D * sizeof(double));
    double *dxr = (double *)malloc(D * sizeof(double));
    double *xr = (double *)malloc(D * sizeof(double));
    if (!d_z || !u || !v || !dv || !d_u || !d_mu || !dxr || !xr) {
        free(d_z); free(u); free(v); free(dv); free(d_u); free(d_mu);
        free(dxr); free(xr);
        return;
    }
    for (size_t t = 0; t < T; t++) {
        for (size_t j = 0; j < D; j++) {
            d_z[j] = (double)dz[t * D + j];
            xr[j] = (double)h_in[t * D + j] * scale;
        }
        wubu_log_map_zero(cc, mu + t * D, u, D);
        for (size_t j = 0; j < D; j++) v[j] = u[j] + vnoise[t * D + j];
        wubu_exp_map_zero_bwd(cc, v, d_z, dv, NULL, D);
        for (size_t j = 0; j < D; j++) d_u[j] = dv[j] + kl_scale * u[j];
        memset(d_mu, 0, D * sizeof(double));
        wubu_log_map_zero_bwd(cc, mu + t * D, d_u, d_mu, NULL, D);
        memset(dxr, 0, D * sizeof(double));
        wubu_lorentz_project_to_ball_bwd(cc, xr, d_mu, dxr, D);
        for (size_t j = 0; j < D; j++)
            dh[t * D + j] = (float)(dxr[j] * scale);
    }
    free(d_z); free(u); free(v); free(dv); free(d_u); free(d_mu);
    free(dxr); free(xr);
}
