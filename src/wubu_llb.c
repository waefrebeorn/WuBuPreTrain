/*
 * wubu_llb.c -- Spin Transformer Section 4 True LLB hyperbolic interior
 * integrator (opt-in).  See include/wubu_llb.h.
 *
 * Stage (i)   geodesic Zeeman anchor:  u_anc = (-x1) (+)_c x0,
 *             F_tot = F + lambda_anc u_anc.
 * Stage (ii)  field-aligned SO(dh) gyroscopic precession (plane rotation about
 *             the field direction) and left Mobius boost.
 * Stage (iii) longitudinal purity relaxation and L16 trapping safety net:
 *             x2 = (1+z^8)^(-1/16) * s_llb * x_mob, z = c||x_llb||^2 / q_max.
 * Stage (iv)  exact origin logarithm readout log_0^c(x2).
 *
 * Reuses the Mobius and origin exp/log owner in wubu_space.{h,c}.
 */
#include "wubu_llb.h"
#include "wubu_space.h"

#include <math.h>
#include <stddef.h>
#include <string.h>

static int llb_finite_params(const WuBuLlbParams *p)
{
    if (!p) return 0;
    if (!isfinite(p->c_h) || !(p->c_h > 0.0)) return 0;
    if (!isfinite(p->lambda_anc) || p->lambda_anc < 0.0) return 0;
    if (!isfinite(p->gamma_h) || !(p->gamma_h > 0.0)) return 0;
    if (!isfinite(p->r_omega) || !isfinite(p->dt) || !(p->dt > 0.0)) return 0;
    if (!isfinite(p->vtilde_max) || !(p->vtilde_max > 0.0) ||
        !(p->vtilde_max < 1.0)) return 0;
    if (!isfinite(p->m_e2) || !(p->m_e2 > 0.0) || p->m_e2 >= 1.0) return 0;
    if (!isfinite(p->lambda_par) || !(p->lambda_par > 0.0)) return 0;
    if (!isfinite(p->e_cap) || !(p->e_cap > 0.0)) return 0;
    if (!isfinite(p->q_max) || !(p->q_max > 0.0) || !(p->q_max < 1.0)) return 0;
    return 1;
}

static double llb_norm2(const double *x, size_t dh)
{
    double s = 0.0;
    for (size_t j = 0; j < dh; j++) s += x[j] * x[j];
    return s;
}

static double llb_dot(const double *a, const double *b, size_t dh)
{
    double s = 0.0;
    for (size_t j = 0; j < dh; j++) s += a[j] * b[j];
    return s;
}

static int llb_inside_ball(double c, const double *x, size_t dh)
{
    if (!x) return 0;
    for (size_t j = 0; j < dh; j++)
        if (!isfinite(x[j])) return 0;
    return c * llb_norm2(x, dh) < 1.0 - 1e-12;
}

static int llb_mobius_denom_positive(double c, const double *u, const double *v,
                                     size_t dh)
{
    double uu = llb_norm2(u, dh);
    double vv = llb_norm2(v, dh);
    double uv = llb_dot(u, v, dh);
    double D = 1.0 + 2.0 * c * uv + c * c * uu * vv;
    return isfinite(D) && D > 1e-12;
}

static int llb_vec_finite(const double *x, size_t dh)
{
    for (size_t j = 0; j < dh; j++)
        if (!isfinite(x[j])) return 0;
    return 1;
}

double wubu_llb_sigmoid(double raw)
{
    if (!isfinite(raw)) return raw > 0.0 ? 1.0 : 0.0;
    if (raw >= 0.0) {
        double e = exp(-raw);
        return 1.0 / (1.0 + e);
    }
    double e = exp(raw);
    return e / (1.0 + e);
}

double wubu_llb_softplus(double raw)
{
    if (!isfinite(raw)) return raw > 0.0 ? raw : 0.0;
    if (raw > 30.0) return raw;
    if (raw < -30.0) return exp(raw);
    return log1p(exp(raw));
}

double wubu_llb_m_e2_from_raw(double raw)
{
    double lo = WUBU_LLB_M_E2_MIN;
    double hi = WUBU_LLB_M_E2_MAX;
    double s = wubu_llb_sigmoid(raw);
    return lo + (hi - lo) * s;
}

double wubu_llb_lambda_par_from_raw(double raw)
{
    return wubu_llb_softplus(raw);
}

double wubu_llb_softmax_head(const double *raw, size_t n_heads, size_t head)
{
    if (!raw || n_heads == 0u || head >= n_heads) return 0.0;
    double mx = raw[0];
    for (size_t h = 1; h < n_heads; h++)
        if (raw[h] > mx) mx = raw[h];
    double sum = 0.0;
    for (size_t h = 0; h < n_heads; h++) {
        if (!isfinite(raw[h])) return 0.0;
        sum += exp(raw[h] - mx);
    }
    if (!(sum > 0.0) || !isfinite(sum)) return 0.0;
    return exp(raw[head] - mx) / sum;
}

int wubu_llb_anchor_stem(double c_h, double r0, double q_max,
                         double *x0_out, size_t dh)
{
    if (!x0_out || dh == 0u) return -1;
    if (!isfinite(c_h) || !(c_h > 0.0) ||
        !isfinite(r0) || !(r0 > 0.0) ||
        !isfinite(q_max) || !(q_max > 0.0) || !(q_max < 1.0)) return -1;
    double r_eff = r0;
    double max_r2 = 0.5 * q_max / c_h;
    if (r_eff * r_eff > max_r2) r_eff = sqrt(max_r2);
    double comp = r_eff / sqrt((double)dh);
    for (size_t j = 0; j < dh; j++) x0_out[j] = comp;
    if (!llb_inside_ball(c_h, x0_out, dh)) return -1;
    return 0;
}

static void llb_rotate_field(const double *Ftot, double n, double theta,
                             const double *x1, double *x_gyro, size_t dh)
{
    if (!(n > 1e-12)) {
        memcpy(x_gyro, x1, dh * sizeof(double));
        return;
    }
    double axis[dh];
    for (size_t j = 0; j < dh; j++) axis[j] = Ftot[j] / n;
    double a = llb_dot(axis, x1, dh);
    double perp[dh];
    double b2 = 0.0;
    for (size_t j = 0; j < dh; j++) {
        perp[j] = x1[j] - a * axis[j];
        b2 += perp[j] * perp[j];
    }
    double b = sqrt(b2);
    if (!(b > 1e-12)) {
        memcpy(x_gyro, x1, dh * sizeof(double));
        return;
    }
    double ct = cos(theta);
    double st = sin(theta);
    double n2 = llb_norm2(x1, dh);
    double coef = st / b;
    for (size_t j = 0; j < dh; j++)
        x_gyro[j] = ct * x1[j] + coef * (a * x1[j] - n2 * axis[j]);
}

static int llb_s_llb(const WuBuLlbParams *p, double q, double *s_llb_out,
                     double *th_out, double *e_out, double *sech2_out)
{
    double e = -p->dt * p->lambda_par * (q - p->m_e2) / (2.0 * p->e_cap);
    double th = tanh(e);
    double s = exp(p->e_cap * th);
    if (!isfinite(s) || !isfinite(th)) return 0;
    *s_llb_out = s;
    if (th_out) *th_out = th;
    if (e_out) *e_out = e;
    if (sech2_out) *sech2_out = 1.0 - th * th;
    return 1;
}

static double llb_s_trap(const WuBuLlbParams *p, double q2, double *z_out,
                         double *z8_out)
{
    double z = q2 / p->q_max;
    if (!(z > 0.0)) z = 0.0;
    double z2 = z * z;
    double z4 = z2 * z2;
    double z8 = z4 * z4;
    double s = pow(1.0 + z8, -1.0 / 16.0);
    if (z_out) *z_out = z;
    if (z8_out) *z8_out = z8;
    return s;
}

int wubu_llb_step_forward(const WuBuLlbParams *p,
                          const double *x0, const double *x1, const double *F,
                          double *x_out, double *x_readout, size_t dh)
{
    if (!p || !x0 || !x1 || !F || !x_out || !x_readout || dh == 0u) return -1;
    if (!llb_finite_params(p)) return -1;
    if (!llb_inside_ball(p->c_h, x0, dh) || !llb_inside_ball(p->c_h, x1, dh)) return -1;
    if (!llb_vec_finite(F, dh)) return -1;

    double neg_x1[dh];
    for (size_t j = 0; j < dh; j++) neg_x1[j] = -x1[j];
    if (!llb_mobius_denom_positive(p->c_h, neg_x1, x0, dh)) return -1;
    double u_anc[dh];
    wubu_mobius_add(p->c_h, neg_x1, x0, u_anc, dh);
    if (!llb_vec_finite(u_anc, dh)) return -1;

    double Ftot[dh];
    for (size_t j = 0; j < dh; j++)
        Ftot[j] = F[j] + p->lambda_anc * u_anc[j];
    double n = sqrt(llb_norm2(Ftot, dh));
    if (!isfinite(n)) return -1;

    double x_gyro[dh];
    llb_rotate_field(Ftot, n, p->r_omega, x1, x_gyro, dh);
    if (!llb_inside_ball(p->c_h, x_gyro, dh)) return -1;

    double v[dh];
    memset(v, 0, dh * sizeof(double));
    if (n > 1e-12) {
        double sc = sqrt(p->c_h);
        double k = sc * p->gamma_h * p->dt * n / (2.0 * p->vtilde_max);
        double amp = (p->vtilde_max / sc) * tanh(k);
        if (!isfinite(amp)) return -1;
        for (size_t j = 0; j < dh; j++) v[j] = amp * Ftot[j] / n;
        if (!llb_inside_ball(p->c_h, v, dh)) return -1;
    }

    if (!llb_mobius_denom_positive(p->c_h, v, x_gyro, dh)) return -1;
    double x_mob[dh];
    wubu_mobius_add(p->c_h, v, x_gyro, x_mob, dh);
    if (!llb_inside_ball(p->c_h, x_mob, dh)) return -1;

    double q = p->c_h * llb_norm2(x_mob, dh);
    double s_llb = 0.0;
    if (!llb_s_llb(p, q, &s_llb, NULL, NULL, NULL)) return -1;
    double x_llb[dh];
    for (size_t j = 0; j < dh; j++) x_llb[j] = s_llb * x_mob[j];
    if (!llb_vec_finite(x_llb, dh)) return -1;

    double q2 = p->c_h * llb_norm2(x_llb, dh);
    double s_trap = llb_s_trap(p, q2, NULL, NULL);
    for (size_t j = 0; j < dh; j++) x_out[j] = s_trap * x_llb[j];
    if (!llb_vec_finite(x_out, dh)) return -1;

    double final_q = p->c_h * llb_norm2(x_out, dh);
    if (!(final_q < p->q_max)) return -1;

    wubu_log_map_zero(p->c_h, x_out, x_readout, dh);
    if (!llb_vec_finite(x_readout, dh)) return -1;
    return 0;
}

int wubu_llb_step_backward(const WuBuLlbParams *p,
                           const double *x0, const double *x1, const double *F,
                           const double *d_x_out, const double *d_readout,
                           double *d_x0, double *d_x1, double *d_F,
                           WuBuLlbGradParams *g, size_t dh)
{
    if (!p || !x0 || !x1 || !F || dh == 0u) return -1;
    if (!llb_finite_params(p)) return -1;
    if (!llb_inside_ball(p->c_h, x0, dh) || !llb_inside_ball(p->c_h, x1, dh)) return -1;
    if (!llb_vec_finite(F, dh)) return -1;
    if (d_x_out && !llb_vec_finite(d_x_out, dh)) return -1;
    if (d_readout && !llb_vec_finite(d_readout, dh)) return -1;
    if (d_x0) memset(d_x0, 0, dh * sizeof(double));
    if (d_x1) memset(d_x1, 0, dh * sizeof(double));
    if (d_F)  memset(d_F,  0, dh * sizeof(double));

    /* Recompute forward intermediates (deterministic, same as forward). */
    double neg_x1[dh];
    for (size_t j = 0; j < dh; j++) neg_x1[j] = -x1[j];
    if (!llb_mobius_denom_positive(p->c_h, neg_x1, x0, dh)) return -1;
    double u_anc[dh];
    wubu_mobius_add(p->c_h, neg_x1, x0, u_anc, dh);

    double Ftot[dh];
    for (size_t j = 0; j < dh; j++)
        Ftot[j] = F[j] + p->lambda_anc * u_anc[j];
    double n = sqrt(llb_norm2(Ftot, dh));
    if (!isfinite(n)) return -1;

    double axis[dh];
    if (n > 1e-12) {
        for (size_t j = 0; j < dh; j++) axis[j] = Ftot[j] / n;
    } else {
        memset(axis, 0, dh * sizeof(double));
    }

    double a_ax = (n > 1e-12) ? llb_dot(axis, x1, dh) : 0.0;
    double perp[dh];
    double b2 = 0.0;
    for (size_t j = 0; j < dh; j++) {
        perp[j] = x1[j] - a_ax * axis[j];
        b2 += perp[j] * perp[j];
    }
    double b = sqrt(b2);
    double x_gyro[dh];
    llb_rotate_field(Ftot, n, p->r_omega, x1, x_gyro, dh);

    double v[dh];
    memset(v, 0, dh * sizeof(double));
    double k = 0.0, thk = 0.0, sech2k = 1.0, amp = 0.0;
    if (n > 1e-12) {
        double sc = sqrt(p->c_h);
        k = sc * p->gamma_h * p->dt * n / (2.0 * p->vtilde_max);
        thk = tanh(k);
        sech2k = 1.0 - thk * thk;
        amp = (p->vtilde_max / sc) * thk;
        for (size_t j = 0; j < dh; j++) v[j] = amp * axis[j];
    }

    if (!llb_mobius_denom_positive(p->c_h, v, x_gyro, dh)) return -1;
    double x_mob[dh];
    wubu_mobius_add(p->c_h, v, x_gyro, x_mob, dh);

    double q = p->c_h * llb_norm2(x_mob, dh);
    double s_llb = 0.0, e_val = 0.0, th_e = 0.0, sech2_e = 1.0;
    if (!llb_s_llb(p, q, &s_llb, &th_e, &e_val, &sech2_e)) return -1;
    double x_llb[dh];
    for (size_t j = 0; j < dh; j++) x_llb[j] = s_llb * x_mob[j];

    double q2 = p->c_h * llb_norm2(x_llb, dh);
    double z = 0.0, z8 = 0.0;
    double s_trap = llb_s_trap(p, q2, &z, &z8);
    double x2[dh];
    for (size_t j = 0; j < dh; j++) x2[j] = s_trap * x_llb[j];

    double dx2[dh];
    memset(dx2, 0, dh * sizeof(double));
    if (d_x_out) {
        for (size_t j = 0; j < dh; j++) dx2[j] = d_x_out[j];
    }
    double dc_total = 0.0;
    if (d_readout) {
        double dxr[dh];
        double dcr = 0.0;
        wubu_log_map_zero_bwd(p->c_h, x2, d_readout, dxr, &dcr, dh);
        for (size_t j = 0; j < dh; j++) dx2[j] += dxr[j];
        dc_total += dcr;
    }

    /* Reverse stage (iii) trapping. */
    double dot_xt = llb_dot(dx2, x_llb, dh);
    double sp = 0.0;
    if (z > 0.0) {
        double z7 = z8 / z;
        sp = -0.5 * s_trap * z7 / (1.0 + z8);
    }
    double dz = dot_xt * sp;
    double dq2 = dz / p->q_max;
    double dx_llb[dh];
    double n_llb2 = llb_norm2(x_llb, dh);
    for (size_t j = 0; j < dh; j++)
        dx_llb[j] = s_trap * dx2[j] + 2.0 * p->c_h * dq2 * x_llb[j];
    dc_total += dq2 * n_llb2;

    /* Reverse stage (iii) longitudinal purity relaxation. */
    double dot_xm = llb_dot(dx_llb, x_mob, dh);
    double S_q = s_llb * sech2_e * (-0.5 * p->dt * p->lambda_par);
    double dq = dot_xm * S_q;
    double n_mob2 = llb_norm2(x_mob, dh);
    double dx_mob[dh];
    for (size_t j = 0; j < dh; j++)
        dx_mob[j] = s_llb * dx_llb[j] + 2.0 * p->c_h * dq * x_mob[j];
    dc_total += dq * n_mob2;
    double d_lambda_par = dot_xm * s_llb * sech2_e *
                          (-0.5 * p->dt * (q - p->m_e2));
    double d_m_e2 = dot_xm * s_llb * sech2_e *
                    (0.5 * p->dt * p->lambda_par);
    double d_dt = dot_xm * s_llb * sech2_e *
                  (-0.5 * p->lambda_par * (q - p->m_e2));
    double d_e_cap = dot_xm * s_llb * (th_e - sech2_e * e_val);
    double d_q_max = -dq2 * q2 / p->q_max;

    /* Reverse stage (ii) Mobius boost addition. */
    double dv[dh], dxg[dh], dc_mob = 0.0;
    wubu_mobius_add_bwd(p->c_h, v, x_gyro, dx_mob, dv, dxg, &dc_mob, dh);
    dc_total += dc_mob;

    double dx1[dh];
    memset(dx1, 0, dh * sizeof(double));
    double dFtot[dh];
    memset(dFtot, 0, dh * sizeof(double));
    double d_gamma_h = 0.0, d_r_omega = 0.0, d_vtilde_max = 0.0;

    if (n > 1e-12) {
        double dv_axis = llb_dot(dv, axis, dh);
        double damp_dn = 0.5 * p->gamma_h * p->dt * sech2k;
        for (size_t j = 0; j < dh; j++) {
            double dv_perp = dv[j] - dv_axis * axis[j];
            dFtot[j] += dv_axis * damp_dn * axis[j] + (amp / n) * dv_perp;
        }
        d_gamma_h += dv_axis * sech2k * 0.5 * p->dt * n;
        d_dt += dv_axis * sech2k * 0.5 * p->gamma_h * n;
        double damp_dc = -0.5 * amp / p->c_h +
                         sech2k * p->gamma_h * p->dt * n / (4.0 * p->c_h);
        dc_total += dv_axis * damp_dc;
        d_vtilde_max += dv_axis * (thk - k * sech2k) / sqrt(p->c_h);
    }

    if (n > 1e-12 && b > 1e-12) {
        double ct = cos(p->r_omega);
        double st = sin(p->r_omega);
        double n2 = llb_norm2(x1, dh);
        double w[dh];
        for (size_t j = 0; j < dh; j++) w[j] = a_ax * x1[j] - n2 * axis[j];
        double gx1 = llb_dot(dxg, x1, dh);
        double gdotw = llb_dot(dxg, w, dh);
        double inv_b = 1.0 / b;
        double gw_x1 = (st * inv_b) * gx1;
        double gw_axis = (st * inv_b) * llb_dot(dxg, axis, dh);
        double coef_b = gdotw * (-st / (b * b)) * inv_b;
        for (size_t j = 0; j < dh; j++) {
            dx1[j] += ct * dxg[j];
            dx1[j] += gw_x1 * axis[j] + a_ax * (st * inv_b) * dxg[j]
                      - 2.0 * gw_axis * x1[j];
            dx1[j] += coef_b * (x1[j] - a_ax * axis[j]);
        }
        double grad_u[dh];
        for (size_t j = 0; j < dh; j++) {
            grad_u[j] = (st * inv_b) *
                        (gx1 * x1[j] - n2 * dxg[j] +
                         gdotw * (a_ax / (b * b)) * x1[j]);
        }
        double gad = llb_dot(grad_u, axis, dh);
        for (size_t j = 0; j < dh; j++)
            dFtot[j] += (grad_u[j] - axis[j] * gad) / n;
        double dtheta = 0.0;
        for (size_t j = 0; j < dh; j++) {
            double dydt = -st * x1[j] + (ct * inv_b) * w[j];
            dtheta += dxg[j] * dydt;
        }
        d_r_omega += dtheta;
    } else {
        for (size_t j = 0; j < dh; j++) dx1[j] += dxg[j];
    }

    /* Reverse stage (i) anchor plus driving field. */
    double d_lambda_anc = llb_dot(dFtot, u_anc, dh);
    double d_uanc[dh];
    for (size_t j = 0; j < dh; j++) d_uanc[j] = p->lambda_anc * dFtot[j];
    double dna[dh], dx0_tmp[dh], dc_anc = 0.0;
    wubu_mobius_add_bwd(p->c_h, neg_x1, x0, d_uanc, dna, dx0_tmp, &dc_anc, dh);
    for (size_t j = 0; j < dh; j++) dx1[j] -= dna[j];
    dc_total += dc_anc;

    if (d_F) {
        for (size_t j = 0; j < dh; j++) d_F[j] += dFtot[j];
    }
    if (d_x0) {
        for (size_t j = 0; j < dh; j++) d_x0[j] += dx0_tmp[j];
    }
    if (d_x1) {
        for (size_t j = 0; j < dh; j++) d_x1[j] += dx1[j];
    }
    if (g) {
        g->d_c_h = dc_total;
        g->d_lambda_anc = d_lambda_anc;
        g->d_gamma_h = d_gamma_h;
        g->d_r_omega = d_r_omega;
        g->d_dt = d_dt;
        g->d_vtilde_max = d_vtilde_max;
        g->d_m_e2 = d_m_e2;
        g->d_lambda_par = d_lambda_par;
        g->d_e_cap = d_e_cap;
        g->d_q_max = d_q_max;
    }
    return 0;
}
