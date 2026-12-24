#include "wubu_space.h"
#include <math.h>
#include <string.h>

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
    for (size_t i = 0; i < d; i++) s += x[i] * x[i];
    return s;
}

double wubu_vec_dot(const double *x, const double *y, size_t d)
{
    double s = 0.0;
    for (size_t i = 0; i < d; i++) s += x[i] * y[i];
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

    double coef_u = 1.0 + 2.0 * c * uv + c * vv;
    double coef_v = 1.0 - c * uu;
    double denom  = 1.0 + 2.0 * c * uv + c * c * uu * vv;
    if (fabs(denom) < 1e-15) denom = 1e-15;

    for (size_t i = 0; i < d; i++) {
        out[i] = (coef_u * u[i] + coef_v * v[i]) / denom;
    }
}

void wubu_exp_map_zero(double c, const double *v, double *out, size_t d)
{
    double sc = sqrt(c);
    double n  = sqrt(wubu_vec_norm_sq(v, d));
    if (n < 1e-12) {
        memcpy(out, v, d * sizeof(double));
        return;
    }
    double factor = tanh(sc * n) / (sc * n);
    for (size_t i = 0; i < d; i++) out[i] = factor * v[i];
}

void wubu_log_map_zero(double c, const double *y, double *out, size_t d)
{
    double sc = sqrt(c);
    double n  = sqrt(wubu_vec_norm_sq(y, d));
    if (n < 1e-12) {
        memcpy(out, y, d * sizeof(double));
        return;
    }
    double arg = sc * n;
    if (arg >= 1.0 - 1e-12) arg = 1.0 - 1e-12;
    double factor = atanh(arg) / (sc * n);
    for (size_t i = 0; i < d; i++) out[i] = factor * y[i];
}

double wubu_poincare_dist(double c, const double *x, const double *y, size_t d)
{
    double xx = wubu_vec_norm_sq(x, d);
    double yy = wubu_vec_norm_sq(y, d);
    double diff_sq = 0.0;
    for (size_t i = 0; i < d; i++) {
        double di = x[i] - y[i];
        diff_sq += di * di;
    }
    double d1 = 1.0 - c * xx;
    double d2 = 1.0 - c * yy;
    if (d1 < 1e-12) d1 = 1e-12;
    if (d2 < 1e-12) d2 = 1e-12;
    double delta = 2.0 * c * diff_sq / (d1 * d2);
    return (1.0 / sqrt(c)) * acosh(1.0 + delta);
}

void wubu_shell_transition(const WuBuBallShell *from,
                           const WuBuBallShell *to,
                           const double *x_in,
                           double *x_out)
{
    double ratio = to->s / from->s; /* equals sqrt(c_from / c_to) */
    size_t copy_d = (from->dim < to->dim) ? from->dim : to->dim;
    for (size_t i = 0; i < copy_d; i++) {
        x_out[i] = ratio * x_in[i];
    }
    for (size_t i = copy_d; i < to->dim; i++) {
        x_out[i] = 0.0;
    }
    if (to->dim < from->dim) {
        wubu_ball_project(to->c, x_out, to->dim, WUBU_BALL_EPS);
    }
}

void wubu_riemannian_sgd_step(double c, double *x, const double *euc_grad, double lr, size_t d)
{
    double nsq = wubu_vec_norm_sq(x, d);
    double inv_lambda_sq = (1.0 - c * nsq);
    if (inv_lambda_sq < 1e-6) inv_lambda_sq = 1e-6;
    double riemann_scale = 0.25 * inv_lambda_sq * inv_lambda_sq;

    double step_tan[256];
    double step_ball[256];
    double updated[256];
    /* Handle arbitrarily large d via chunked fallback if needed; common d <= 256 */
    if (d <= 256) {
        for (size_t i = 0; i < d; i++) {
            step_tan[i] = -lr * riemann_scale * euc_grad[i];
        }
        wubu_exp_map_zero(c, step_tan, step_ball, d);
        wubu_mobius_add(c, x, step_ball, updated, d);
        wubu_ball_project(c, updated, d, WUBU_BALL_EPS);
        memcpy(x, updated, d * sizeof(double));
    } else {
        for (size_t i = 0; i < d; i++) {
            x[i] -= lr * riemann_scale * euc_grad[i];
        }
        wubu_ball_project(c, x, d, WUBU_BALL_EPS);
    }
}

/* ---------------- Float32 Layer Helpers ---------------- */

void wubu_f32_ball_project(float c, float *x, size_t d)
{
    float nsq = 0.0f;
    for (size_t i = 0; i < d; i++) nsq += x[i] * x[i];
    float max_r = (1.0f - 1e-3f) / sqrtf(c);
    float max_nsq = max_r * max_r;
    if (nsq > max_nsq && nsq > 0.0f) {
        float sc = max_r / sqrtf(nsq);
        for (size_t i = 0; i < d; i++) x[i] *= sc;
    }
}

void wubu_f32_exp_map_zero(float c, const float *v, float *out, size_t d)
{
    float sc = sqrtf(c);
    float nsq = 0.0f;
    for (size_t i = 0; i < d; i++) nsq += v[i] * v[i];
    float n = sqrtf(nsq);
    if (n < 1e-6f) {
        memcpy(out, v, d * sizeof(float));
        return;
    }
    float factor = tanhf(sc * n) / (sc * n);
    for (size_t i = 0; i < d; i++) out[i] = factor * v[i];
    wubu_f32_ball_project(c, out, d);
}

void wubu_f32_log_map_zero(float c, const float *y, float *out, size_t d)
{
    float sc = sqrtf(c);
    float nsq = 0.0f;
    for (size_t i = 0; i < d; i++) nsq += y[i] * y[i];
    float n = sqrtf(nsq);
    if (n < 1e-6f) {
        memcpy(out, y, d * sizeof(float));
        return;
    }
    float arg = sc * n;
    if (arg > 0.999f) arg = 0.999f;
    float factor = atanhf(arg) / (sc * n);
    for (size_t i = 0; i < d; i++) out[i] = factor * y[i];
}

void wubu_f32_mobius_add(float c, const float *u, const float *v, float *out, size_t d)
{
    float uu = 0.0f, vv = 0.0f, uv = 0.0f;
    for (size_t i = 0; i < d; i++) {
        uu += u[i] * u[i];
        vv += v[i] * v[i];
        uv += u[i] * v[i];
    }
    float cu = 1.0f + 2.0f * c * uv + c * vv;
    float cv = 1.0f - c * uu;
    float dn = 1.0f + 2.0f * c * uv + c * c * uu * vv;
    if (fabsf(dn) < 1e-7f) dn = 1e-7f;
    for (size_t i = 0; i < d; i++) {
        out[i] = (cu * u[i] + cv * v[i]) / dn;
    }
    wubu_f32_ball_project(c, out, d);
}

void wubu_f32_riemannian_update(float c, float *x, const float *euc_grad, float lr, size_t d)
{
    float nsq = 0.0f;
    for (size_t i = 0; i < d; i++) nsq += x[i] * x[i];
    float t = 1.0f - c * nsq;
    if (t < 1e-4f) t = 1e-4f;
    float rscale = 0.25f * t * t;
    for (size_t i = 0; i < d; i++) {
        x[i] -= lr * rscale * euc_grad[i];
    }
    wubu_f32_ball_project(c, x, d);
}

float wubu_f32_max_ball_radius_sq(float c, const float *x, size_t d)
{
    float nsq = 0.0f;
    for (size_t i = 0; i < d; i++) nsq += x[i] * x[i];
    return c * nsq;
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
        wubu_shell_transition(a, b, cur, tmp);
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
    lvl.name   = "WuBuSpace (Golden-Ratio Nested Poincare Balls)";
    lvl.scale  = WUBU_SCALE_MANIFOLD;
    lvl.inv    = wubu_invariant_make(2, max_d * sizeof(double), max_d * sizeof(double), d0, dl);
    lvl.ctx    = ctx;
    lvl.pack   = space_pack_fn;
    lvl.step   = space_step_fn;
    lvl.unpack = space_unpack_fn;
    return lvl;
}
