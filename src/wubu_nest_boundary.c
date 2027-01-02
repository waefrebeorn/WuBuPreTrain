/*
 * wubu_nest_boundary.c -- per-level learnable boundary points for the nested
 * WuBu transition.  See include/wubu_nest_boundary.h.
 */
#include "wubu_nest_boundary.h"
#include "wubu_nest_rot.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#define NB_STACK_D 512

static double nb_dot(const double *a, const double *b, int d)
{
    double s = 0.0;
    for (int i = 0; i < d; i++) s += a[i] * b[i];
    return s;
}

static double nb_norm(const double *a, int d)
{
    return sqrt(nb_dot(a, a, d));
}

/* y = exp_0^c(v) = tanh(sc |v|) / (sc |v|) * v. */
static void nb_exp0(double c, const double *v, double *y, int d)
{
    const double sc = (c > 0.0) ? sqrt(c) : 1.0;
    const double r = nb_norm(v, d);
    if (r < 1e-12) {
        memcpy(y, v, (size_t)d * sizeof(double));
        return;
    }
    const double u = sc * r;
    double f;
    if (u < 1e-6) {
        f = 1.0 - u * u / 3.0;
    } else {
        f = tanh(u) / u;
    }
    for (int i = 0; i < d; i++) y[i] = f * v[i];
}

/* dv = J^T dy for nb_exp0. */
static void nb_exp0_bwd(double c, const double *v, const double *dy,
                        double *dv, int d)
{
    const double sc = (c > 0.0) ? sqrt(c) : 1.0;
    const double r2 = nb_dot(v, v, d);
    const double r = sqrt(r2);
    if (r < 1e-8) {
        memcpy(dv, dy, (size_t)d * sizeof(double));
        return;
    }
    const double u = sc * r;
    double f, fp;
    if (u < 1e-6) {
        f = 1.0 - u * u / 3.0;
        fp = -u / 3.0;
    } else {
        const double th = tanh(u);
        const double sech2 = 1.0 - th * th;
        f = th / u;
        fp = (u * sech2 - th) / (u * u);
    }
    const double proj = nb_dot(dy, v, d);
    const double coef = fp * sc / r * proj;
    for (int i = 0; i < d; i++) dv[i] = f * dy[i] + coef * v[i];
}

/* q = clamp(sc*|y|, 0, qmax).  v = log_0^c(y). */
static double nb_log0_clamp(double sc, const double *y, int d, double *q_out,
                            double *r_out)
{
    const double r = nb_norm(y, d);
    double q = sc * r;
    if (q > 0.999999) q = 0.999999;
    if (q_out) *q_out = q;
    if (r_out) *r_out = r;
    return r;
}

static void nb_log0(double c, const double *y, double *v, int d)
{
    const double sc = (c > 0.0) ? sqrt(c) : 1.0;
    double q = 0.0, r = 0.0;
    r = nb_log0_clamp(sc, y, d, &q, &r);
    if (r < 1e-12) {
        memcpy(v, y, (size_t)d * sizeof(double));
        return;
    }
    /* If clamped, |v| = atanh(q)/sc ; else factor = atanh(q)/q. */
    const double g = atanh(q) / q;
    const double fs = g * q / (sc * r);
    for (int i = 0; i < d; i++) v[i] = fs * y[i];
}

/* dy = J^T dv for nb_log0. */
static void nb_log0_bwd(double c, const double *y, const double *dv,
                        double *dy, int d)
{
    const double sc = (c > 0.0) ? sqrt(c) : 1.0;
    double q = 0.0, r = 0.0;
    r = nb_log0_clamp(sc, y, d, &q, &r);
    if (r < 1e-12) {
        memcpy(dy, dv, (size_t)d * sizeof(double));
        return;
    }
    const double raw_q = sc * r;
    const double ydot = nb_dot(dv, y, d);
    if (raw_q > 0.999999) {
        /* On the clamp: v = atanh(q)/(sc r) y, derivative projects radially. */
        const double fs = atanh(q) / (sc * r);
        const double rad = fs * ydot / (r * r);
        for (int i = 0; i < d; i++) dy[i] = fs * dv[i] - rad * y[i];
        return;
    }
    const double g = atanh(q) / q;
    const double gp = (q / (1.0 - q * q) - atanh(q)) / (q * q);
    const double coef = gp * sc / r * ydot;
    for (int i = 0; i < d; i++) dy[i] = g * dv[i] + coef * y[i];
}

size_t wubu_nest_boundary_param_count(int d, int k_total)
{
    if (d <= 0 || k_total < 0) return 0u;
    return (size_t)k_total * (size_t)d + (size_t)WUBU_NEST_BOUNDARY_GATE_N;
}

void wubu_nest_boundary_init(int d, int k_total, float *raw)
{
    if (!raw || d <= 0 || k_total < 0) return;
    const size_t n = wubu_nest_boundary_param_count(d, k_total);
    for (size_t i = 0; i < n; i++) raw[i] = 0.0f;
    /* Distinct small tangent vectors so the K boundaries do not collapse by
     * symmetry: v_b[j] = 0.05 * sin(0.7*(b+1)*(j+1)). */
    for (int b = 0; b < k_total; b++) {
        float *vb = raw + (size_t)b * (size_t)d;
        for (int j = 0; j < d; j++) {
            vb[j] = (float)(0.05 * sin(0.7 * (double)(b + 1) * (double)(j + 1)));
        }
    }
    float *gate = raw + (size_t)k_total * (size_t)d;
    gate[0] = 0.0f;   /* mean/max softmax weight */
    gate[1] = 0.0f;
    gate[2] = 0.0f;   /* scale: exact identity at init */
}

static int nb_gate_mix(const float *gate, double *a0, double *s)
{
    const double g0 = (double)gate[0];
    const double g1 = (double)gate[1];
    const double m = (g0 > g1) ? g0 : g1;
    const double e0 = exp(g0 - m);
    const double e1 = exp(g1 - m);
    *a0 = e0 / (e0 + e1);
    *s = (double)gate[2];
    return 0;
}

/* Compute the per-token intermediates needed by both passes. */
typedef struct {
    double tm[NB_STACK_D];
    double mean[NB_STACK_D];
    double maxv[NB_STACK_D];
    int    argmax[NB_STACK_D];
    double agg[NB_STACK_D];
    double a0, scale;
} NbToken;

static int nb_forward_core(int d, int k_use, int k_total,
                           double c_from, double c_to, int transport_on,
                           const float *raw,
                           const float *rot_raw, int rot_identity,
                           const float *x_main, float *x_out,
                           NbToken *tk, double *bb_all, double *rb_all,
                           double *tb_all)
{
    double xd[NB_STACK_D] = {0}, teff[NB_STACK_D] = {0}, bd[NB_STACK_D] = {0};
    double rd[NB_STACK_D] = {0}, td[NB_STACK_D] = {0};
    for (int i = 0; i < d; i++) xd[i] = (double)x_main[i];
    nb_log0(c_to, xd, tk->tm, d);

    const double tscale = (transport_on && c_to > 0.0 && c_from > 0.0)
                              ? sqrt(c_from / c_to) : 1.0;
    const double c_ball = (transport_on && c_to > 0.0) ? c_to : c_from;

    for (int i = 0; i < d; i++) { tk->mean[i] = 0.0; tk->maxv[i] = -1e300; tk->argmax[i] = 0; }

    for (int b = 0; b < k_use; b++) {
        const float *vb = raw + (size_t)b * (size_t)d;
        for (int i = 0; i < d; i++) teff[i] = (double)vb[i] * tscale;
        nb_exp0(c_ball, teff, bd, d);
        if (bb_all) for (int i = 0; i < d; i++) bb_all[(size_t)b * (size_t)d + i] = bd[i];
        if (rot_raw && !rot_identity) {
            float bf[NB_STACK_D], rf[NB_STACK_D];
            for (int i = 0; i < d; i++) bf[i] = (float)bd[i];
            if (wubu_nest_rot_forward(d, rot_raw, bf, rf, 0) != 0) {
                for (int i = 0; i < d; i++) rf[i] = bf[i];
            }
            for (int i = 0; i < d; i++) rd[i] = (double)rf[i];
        } else {
            for (int i = 0; i < d; i++) rd[i] = bd[i];
        }
        if (rb_all) for (int i = 0; i < d; i++) rb_all[(size_t)b * (size_t)d + i] = rd[i];
        nb_log0(c_to, rd, td, d);
        if (tb_all) for (int i = 0; i < d; i++) tb_all[(size_t)b * (size_t)d + i] = td[i];
        for (int i = 0; i < d; i++) {
            const double db = tk->tm[i] - td[i];
            tk->mean[i] += db;
            if (db > tk->maxv[i]) { tk->maxv[i] = db; tk->argmax[i] = b; }
        }
    }
    if (k_use > 0) {
        for (int i = 0; i < d; i++) tk->mean[i] /= (double)k_use;
    }
    nb_gate_mix(raw + (size_t)k_total * (size_t)d, &tk->a0, &tk->scale);
    for (int i = 0; i < d; i++) {
        tk->agg[i] = tk->a0 * tk->mean[i] + (1.0 - tk->a0) * tk->maxv[i];
    }
    for (int i = 0; i < d; i++) x_out[i] = (float)((double)xd[i] + tk->scale * tk->agg[i]);
   
    return 0;
}

int wubu_nest_boundary_forward(int d, int k_use, int k_total,
                               double c_from, double c_to, int transport_on,
                               const float *raw,
                               const float *rot_raw, int rot_identity,
                               const float *x_main, float *x_out)
{
    if (d <= 0 || !x_main || !x_out) return -1;
    if (d > NB_STACK_D) return -2;
    if (k_use <= 0 || !raw) {
        if (x_out != x_main) memcpy(x_out, x_main, (size_t)d * sizeof(float));
        return 0;
    }
    if (k_total < k_use) k_total = k_use;
    NbToken tk;
    return nb_forward_core(d, k_use, k_total, c_from, c_to, transport_on,
                           raw, rot_raw, rot_identity, x_main, x_out,
                           &tk, NULL, NULL, NULL);
}

int wubu_nest_boundary_backward(int d, int k_use, int k_total,
                                double c_from, double c_to, int transport_on,
                                const float *raw,
                                const float *rot_raw, int rot_identity,
                                const float *x_main, const float *dout,
                                float *dx_out,
                                float *grad_raw, float *grad_rot)
{
    if (d <= 0 || !x_main || !dout || !dx_out) return -1;
    if (d > NB_STACK_D) return -2;
    if (k_use <= 0 || !raw) {
        if (dx_out != dout) memcpy(dx_out, dout, (size_t)d * sizeof(float));
        return 0;
    }
    if (k_total < k_use) k_total = k_use;

    NbToken tk;
    double *bb_all = (double *)calloc((size_t)k_use * (size_t)d, sizeof(double));
    double *rb_all = (double *)calloc((size_t)k_use * (size_t)d, sizeof(double));
    double *tb_all = (double *)calloc((size_t)k_use * (size_t)d, sizeof(double));
    if (!bb_all || !rb_all || !tb_all) {
        free(bb_all); free(rb_all); free(tb_all);
        return -3;
    }
    float dummy_x[NB_STACK_D];
    float *xtmp = (d <= NB_STACK_D) ? dummy_x : NULL;
    (void)xtmp;
    nb_forward_core(d, k_use, k_total, c_from, c_to, transport_on,
                    raw, rot_raw, rot_identity, x_main, dummy_x,
                    &tk, bb_all, rb_all, tb_all);

    double dout_d[NB_STACK_D], dagg[NB_STACK_D], dmean[NB_STACK_D], dmax[NB_STACK_D];
    double dtm[NB_STACK_D], dtb[NB_STACK_D], drb[NB_STACK_D], dbb[NB_STACK_D];
    double dteff[NB_STACK_D], dy[NB_STACK_D], xmain_d[NB_STACK_D];
    for (int i = 0; i < d; i++) {
        dout_d[i] = (double)dout[i];
        xmain_d[i] = (double)x_main[i];
    }

    /* Gate gradients. */
    if (grad_raw) {
        const size_t goff = (size_t)k_total * (size_t)d;
        double g2 = 0.0;
        for (int i = 0; i < d; i++) g2 += dout_d[i] * tk.agg[i];
        grad_raw[goff + 2] += (float)g2;
    }
    const double scale = tk.scale;
    for (int i = 0; i < d; i++) dagg[i] = scale * dout_d[i];
    double da0 = 0.0;
    for (int i = 0; i < d; i++) da0 += dagg[i] * (tk.mean[i] - tk.maxv[i]);
    if (grad_raw) {
        const size_t goff = (size_t)k_total * (size_t)d;
        const double a0 = tk.a0, a1 = 1.0 - a0;
        const double dg0 = a0 * a1 * da0;
        grad_raw[goff + 0] += (float)dg0;
        grad_raw[goff + 1] += (float)(-dg0);
    }
    for (int i = 0; i < d; i++) {
        dmean[i] = tk.a0 * dagg[i];
        dmax[i] = (1.0 - tk.a0) * dagg[i];
        dtm[i] = 0.0;
    }

    /* Per-boundary relative-vector gradients: d_b = tm - tb. */
    for (int b = 0; b < k_use; b++) {
        for (int i = 0; i < d; i++) {
            const double ddb = dmean[i] / (double)k_use +
                               ((tk.argmax[i] == b) ? dmax[i] : 0.0);
            dtm[i] += ddb;
        }
    }
    /* main vector: log0 -> x_main */
    nb_log0_bwd(c_to, xmain_d, dtm, dy, d);
    for (int i = 0; i < d; i++) dx_out[i] = (float)(dout_d[i] + dy[i]);

    const double tscale = (transport_on && c_to > 0.0 && c_from > 0.0)
                              ? sqrt(c_from / c_to) : 1.0;
    const double c_ball = (transport_on && c_to > 0.0) ? c_to : c_from;

    for (int b = 0; b < k_use; b++) {
        const float *vb = raw + (size_t)b * (size_t)d;
        for (int i = 0; i < d; i++) {
            dtb[i] = -(dmean[i] / (double)k_use +
                       ((tk.argmax[i] == b) ? dmax[i] : 0.0));
        }
        /* log0 backward at rb */
        nb_log0_bwd(c_to, rb_all + (size_t)b * (size_t)d, dtb, drb, d);
        /* rotation backward: drb -> d(boundary ball) + grad_rot */
        if (rot_raw && !rot_identity) {
            float drf[NB_STACK_D], dbf[NB_STACK_D], bf[NB_STACK_D];
            for (int i = 0; i < d; i++) {
                drf[i] = (float)drb[i];
                bf[i] = (float)bb_all[(size_t)b * (size_t)d + i];
            }
            if (wubu_nest_rot_backward(d, rot_raw, bf, drf, dbf, grad_rot, 0) != 0) {
                for (int i = 0; i < d; i++) dbf[i] = drf[i];
            }
            for (int i = 0; i < d; i++) dbb[i] = (double)dbf[i];
        } else {
            for (int i = 0; i < d; i++) dbb[i] = drb[i];
        }
        /* exp0 backward at teff */
        if (transport_on && c_to > 0.0 && c_from > 0.0) {
            for (int i = 0; i < d; i++)
                dteff[i] = (double)vb[i] * tscale;
            nb_exp0_bwd(c_ball, dteff, dbb, dteff, d);
            for (int i = 0; i < d; i++) dteff[i] *= tscale;
        } else {
            for (int i = 0; i < d; i++) dteff[i] = (double)vb[i];
            nb_exp0_bwd(c_ball, dteff, dbb, dteff, d);
        }
        if (grad_raw) {
            float *gv = grad_raw + (size_t)b * (size_t)d;
            for (int i = 0; i < d; i++) gv[i] += (float)dteff[i];
        }
    }
    free(bb_all); free(rb_all); free(tb_all);
    return 0;
}
