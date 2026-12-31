/*
 * wubu_nest_rot.c -- learned isometric SO(d) per-slot hidden transition.
 * See include/wubu_nest_rot.h for the parameterization.
 */
#include "wubu_nest_rot.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

size_t wubu_nest_rot_param_count(int d)
{
    if (d <= 0) return 0u;
    if (d == 4) return 8u;
    const size_t pairs = (size_t)(d / 2);
    if (pairs == 0u) return 0u;
    return pairs * (size_t)d;
}

void wubu_nest_rot_init(int d, float *raw)
{
    if (!raw || d <= 0) return;
    const size_t n = wubu_nest_rot_param_count(d);
    for (size_t i = 0; i < n; i++) raw[i] = 0.0f;
    if (d == 4) {
        /* canonical identity quaternions (qL, qR) */
        raw[0] = 1.0f;
        raw[4] = 1.0f;
        return;
    }
    const size_t pairs = (size_t)(d / 2);
    for (size_t k = 0; k < pairs; k++) raw[k * (size_t)d + 2u * k] = 1.0f;
}

/* ---------- quaternion helpers (Hamilton convention) ---------- */

static void quat_mul(const double a[4], const double b[4], double r[4])
{
    r[0] = a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3];
    r[1] = a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2];
    r[2] = a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1];
    r[3] = a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0];
}

static void quat_conj(const double a[4], double r[4])
{
    r[0] = a[0];
    r[1] = -a[1];
    r[2] = -a[2];
    r[3] = -a[3];
}

static double quat_norm(const double a[4])
{
    return sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2] + a[3] * a[3]);
}

static int quat_unit(const float *raw, double q[4])
{
    for (int i = 0; i < 4; i++) q[i] = (double)raw[i];
    double n = quat_norm(q);
    if (n < 1e-12) { q[0] = 1.0; q[1] = q[2] = q[3] = 0.0; return 0; }
    for (int i = 0; i < 4; i++) q[i] /= n;
    return 1;
}

static void nest_rot_quat_fwd(const float *raw, const float *x, double y[4])
{
    double qL[4], qR[4], qRc[4], xv[4], t[4];
    for (int i = 0; i < 4; i++) xv[i] = (double)x[i];
    quat_unit(raw, qL);
    quat_unit(raw + 4, qR);
    quat_conj(qR, qRc);
    quat_mul(qL, xv, t);
    quat_mul(t, qRc, y);
}

/* ---------- Householder reflection product ---------- */

static void nest_rot_reflect(const float *v, int d, double *y)
{
    double n2 = 0.0, dot = 0.0;
    for (int i = 0; i < d; i++) {
        double vi = (double)v[i];
        n2 += vi * vi;
        dot += vi * y[i];
    }
    if (n2 < 1e-24) return;
    const double s = 2.0 * dot / n2;
    for (int i = 0; i < d; i++) y[i] -= s * (double)v[i];
}

static int nest_rot_householder_fwd(int d, const float *raw,
                                    const double *x, double *y, int identity)
{
    for (int i = 0; i < d; i++) y[i] = x[i];
    if (identity || !raw) return 0;
    const int pairs = d / 2;
    for (int k = 0; k < pairs; k++) {
        const int c = 2 * k;
        y[c] = -y[c];
        nest_rot_reflect(raw + (size_t)k * (size_t)d, d, y);
    }
    return 0;
}

static int nest_rot_householder_bwd(int d, const float *raw,
                                    const double *x, const double *dy,
                                    double *dx, double *grad_raw, int identity)
{
    if (identity || !raw) {
        for (int i = 0; i < d; i++) dx[i] = dy[i];
        return 0;
    }
    const int pairs = d / 2;
    if (pairs <= 0) {
        for (int i = 0; i < d; i++) dx[i] = dy[i];
        return 0;
    }
    /* Replay forward and remember the post-sign-flip state for each pair so
     * the backward pass is O(pairs * d) per token. */
    const size_t total = (size_t)pairs * (size_t)d;
    double stack_buf[4096];
    double *h = (total <= 4096u) ? stack_buf : (double *)malloc(total * sizeof(double));
    if (!h) return -2;
    double cur_stack[512];
    double *cur = (d <= 512) ? cur_stack : (double *)malloc((size_t)d * sizeof(double));
    if (!cur) { if (h != stack_buf) free(h); return -2; }
    for (int i = 0; i < d; i++) cur[i] = x[i];
    for (int k = 0; k < pairs; k++) {
        const int c = 2 * k;
        cur[c] = -cur[c];
        double *hk = h + (size_t)k * (size_t)d;
        for (int i = 0; i < d; i++) hk[i] = cur[i];
        nest_rot_reflect(raw + (size_t)k * (size_t)d, d, cur);
    }
    /* Reverse through each reflection, then its sign flip. */
    double w_stack[512];
    double *w = (d <= 512) ? w_stack : (double *)malloc((size_t)d * sizeof(double));
    if (!w) {
        if (cur != cur_stack) free(cur);
        if (h != stack_buf) free(h);
        return -2;
    }
    for (int i = 0; i < d; i++) w[i] = dy[i];
    for (int k = pairs - 1; k >= 0; k--) {
        const float *v = raw + (size_t)k * (size_t)d;
        const double *hk = h + (size_t)k * (size_t)d;
        double n2 = 0.0, vh = 0.0, wv = 0.0;
        for (int i = 0; i < d; i++) {
            double vi = (double)v[i];
            n2 += vi * vi;
            vh += vi * hk[i];
            wv += vi * w[i];
        }
        if (n2 > 1e-24 && grad_raw) {
            double *gv = grad_raw + (size_t)k * (size_t)d;
            const double base = -2.0 / n2;
            const double mix = 2.0 * vh * wv / n2;
            for (int i = 0; i < d; i++) {
                double vi = (double)v[i];
                gv[i] += (float)(base * (wv * hk[i] + vh * w[i] - mix * vi));
            }
        }
        /* w_h = H_v w (H is symmetric orthogonal) */
        nest_rot_reflect(v, d, w);
        const int c = 2 * k;
        w[c] = -w[c];
    }
    for (int i = 0; i < d; i++) dx[i] = w[i];
    if (w != w_stack) free(w);
    if (cur != cur_stack) free(cur);
    if (h != stack_buf) free(h);
    return 0;
}

int wubu_nest_rot_forward(int d, const float *raw, const float *x, float *y,
                          int identity)
{
    if (d <= 0 || !x || !y) return -1;
    if (d == 4) {
        if (identity || !raw) {
            for (int i = 0; i < 4; i++) y[i] = x[i];
            return 0;
        }
        double yd[4];
        nest_rot_quat_fwd(raw, x, yd);
        for (int i = 0; i < 4; i++) y[i] = (float)yd[i];
        return 0;
    }
    double xs_stack[512], ys_stack[512];
    double *xs = (d <= 512) ? xs_stack : (double *)malloc((size_t)d * sizeof(double));
    double *ys = (d <= 512) ? ys_stack : (double *)malloc((size_t)d * sizeof(double));
    if (!xs || !ys) {
        if (xs && xs != xs_stack) free(xs);
        if (ys && ys != ys_stack) free(ys);
        return -2;
    }
    for (int i = 0; i < d; i++) xs[i] = (double)x[i];
    nest_rot_householder_fwd(d, raw, xs, ys, identity);
    for (int i = 0; i < d; i++) y[i] = (float)ys[i];
    if (xs != xs_stack) free(xs);
    if (ys != ys_stack) free(ys);
    return 0;
}

int wubu_nest_rot_backward(int d, const float *raw, const float *x,
                           const float *dy, float *dx, float *grad_raw,
                           int identity)
{
    if (d <= 0 || !x || !dy || !dx) return -1;
    if (d == 4) {
        if (identity || !raw) {
            for (int i = 0; i < 4; i++) dx[i] = dy[i];
            return 0;
        }
        double qL[4], qR[4], qRc[4], qLc[4];
        const int haveL = quat_unit(raw, qL);
        const int haveR = quat_unit(raw + 4, qR);
        double xv[4], yv[4], dyd[4];
        for (int i = 0; i < 4; i++) { xv[i] = (double)x[i]; dyd[i] = (double)dy[i]; }
        quat_conj(qR, qRc);
        quat_conj(qL, qLc);
        double t[4];
        quat_mul(qL, xv, t);
        quat_mul(t, qRc, yv);
        /* dx = conj(qL) * dy * qR */
        double t2[4], dxd[4];
        quat_mul(qLc, dyd, t2);
        quat_mul(t2, qR, dxd);
        for (int i = 0; i < 4; i++) dx[i] = (float)dxd[i];
        if (grad_raw) {
            double gL[4] = {0,0,0,0}, gR[4] = {0,0,0,0};
            for (int j = 0; j < 4; j++) {
                double e[4] = {0,0,0,0};
                e[j] = 1.0;
                double term[4], tmp[4];
                quat_mul(e, xv, tmp);
                quat_mul(tmp, qRc, term);
                for (int i = 0; i < 4; i++) gL[j] += dyd[i] * term[i];
                double ec[4];
                quat_conj(e, ec);
                quat_mul(qL, xv, tmp);
                quat_mul(tmp, ec, term);
                for (int i = 0; i < 4; i++) gR[j] += dyd[i] * term[i];
            }
            double projL = 0.0, projR = 0.0, nL = 0.0, nR = 0.0;
            for (int i = 0; i < 4; i++) {
                projL += gL[i] * qL[i];
                projR += gR[i] * qR[i];
                nL += gL[i] * gL[i];
                nR += gR[i] * gR[i];
            }
            (void)nL; (void)nR;
            double normL = 0.0, normR = 0.0;
            for (int i = 0; i < 4; i++) {
                normL += (double)raw[i] * (double)raw[i];
                normR += (double)raw[4 + i] * (double)raw[4 + i];
            }
            normL = sqrt(normL);
            normR = sqrt(normR);
            if (normL < 1e-12) { projL = 0.0; normL = 1.0; }
            if (normR < 1e-12) { projR = 0.0; normR = 1.0; }
            for (int i = 0; i < 4; i++) {
                grad_raw[i] += (float)((gL[i] - projL * qL[i]) / normL);
                grad_raw[4 + i] += (float)((gR[i] - projR * qR[i]) / normR);
            }
        }
        (void)haveL; (void)haveR;
        return 0;
    }
    double xs_stack[512], dys_stack[512], dxs_stack[512];
    double *xs = (d <= 512) ? xs_stack : (double *)malloc((size_t)d * sizeof(double));
    double *dys = (d <= 512) ? dys_stack : (double *)malloc((size_t)d * sizeof(double));
    double *dxs = (d <= 512) ? dxs_stack : (double *)malloc((size_t)d * sizeof(double));
    if (!xs || !dys || !dxs) {
        if (xs && xs != xs_stack) free(xs);
        if (dys && dys != dys_stack) free(dys);
        if (dxs && dxs != dxs_stack) free(dxs);
        return -2;
    }
    for (int i = 0; i < d; i++) { xs[i] = (double)x[i]; dys[i] = (double)dy[i]; }
    double *gtmp = NULL;
    if (grad_raw) {
        gtmp = (double *)calloc((size_t)(d / 2) * (size_t)d, sizeof(double));
        if (!gtmp) {
            if (xs != xs_stack) free(xs);
            if (dys != dys_stack) free(dys);
            if (dxs != dxs_stack) free(dxs);
            return -2;
        }
    }
    int rc = nest_rot_householder_bwd(d, raw, xs, dys, dxs, gtmp, identity);
    if (rc == 0 && grad_raw) {
        for (size_t i = 0; i < (size_t)(d / 2) * (size_t)d; i++)
            grad_raw[i] += (float)gtmp[i];
    }
    if (gtmp) free(gtmp);
    if (rc == 0)
        for (int i = 0; i < d; i++) dx[i] = (float)dxs[i];
    if (xs != xs_stack) free(xs);
    if (dys != dys_stack) free(dys);
    if (dxs != dxs_stack) free(dxs);
    return rc;
}
