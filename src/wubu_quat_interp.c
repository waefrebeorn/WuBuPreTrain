/*
 * wubu_quat_interp.c -- SLERP / dual-quaternion SCLERP for shell interpolation.
 * See include/wubu_quat_interp.h.
 */
#include "wubu_quat_interp.h"

#include <math.h>

/* ---------- small quaternion helpers (Hamilton convention) ---------- */

static double q_dot(const double a[4], const double b[4])
{
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
}

static double q_norm(const double a[4])
{
    return sqrt(q_dot(a, a));
}

/* Normalize a copy of src into dst.  Returns 0 on a valid unit quaternion,
 * -1 when the input is non-finite or has (near) zero norm. */
static int q_unit(const double src[4], double dst[4])
{
    double n = 0.0;
    for (int i = 0; i < 4; i++) {
        if (!isfinite(src[i])) return -1;
        n += src[i] * src[i];
    }
    n = sqrt(n);
    if (!(n > 1e-12)) return -1;
    for (int i = 0; i < 4; i++) dst[i] = src[i] / n;
    return 0;
}

static void q_mul(const double a[4], const double b[4], double r[4])
{
    r[0] = a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3];
    r[1] = a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2];
    r[2] = a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1];
    r[3] = a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0];
}

static void q_conj(const double a[4], double r[4])
{
    r[0] = a[0];
    r[1] = -a[1];
    r[2] = -a[2];
    r[3] = -a[3];
}

/* ---------- SLERP ---------- */

int wubu_quat_slerp(const double a[4], const double b[4], double t, double out[4])
{
    if (!a || !b || !out) return -1;
    double qa[4], qb[4];
    if (q_unit(a, qa) != 0 || q_unit(b, qb) != 0) return -1;
    if (!isfinite(t)) return -1;

    double dot = q_dot(qa, qb);
    if (dot < 0.0) {
        for (int i = 0; i < 4; i++) qb[i] = -qb[i];
        dot = -dot;
    }
    if (dot > 1.0) dot = 1.0;

    if (dot > 0.9999995) {
        /* Nearly parallel: normalized linear blend is stable and agrees with
         * the geodesic to machine precision. */
        double w0 = 1.0 - t, w1 = t;
        double r[4];
        for (int i = 0; i < 4; i++) r[i] = w0 * qa[i] + w1 * qb[i];
        double n = q_norm(r);
        if (!(n > 1e-12)) return -1;
        for (int i = 0; i < 4; i++) out[i] = r[i] / n;
        return 0;
    }

    const double theta = acos(dot);
    const double sin_theta = sin(theta);
    const double w0 = sin((1.0 - t) * theta) / sin_theta;
    const double w1 = sin(t * theta) / sin_theta;
    double r[4];
    for (int i = 0; i < 4; i++) r[i] = w0 * qa[i] + w1 * qb[i];
    double n = q_norm(r);
    if (!(n > 1e-12)) return -1;
    for (int i = 0; i < 4; i++) out[i] = r[i] / n;
    return 0;
}

/* ---------- Dual quaternions (real part + dual part) ---------- */

static void dq_mul(const double a[8], const double b[8], double r[8])
{
    double real[4], d1[4], d2[4], dual[4];
    q_mul(a, b, real);
    q_mul(a, b + 4, d1);
    q_mul(a + 4, b, d2);
    for (int i = 0; i < 4; i++) dual[i] = d1[i] + d2[i];
    for (int i = 0; i < 4; i++) r[i] = real[i];
    for (int i = 0; i < 4; i++) r[4 + i] = dual[i];
}

static void dq_conj(const double a[8], double r[8])
{
    q_conj(a, r);
    q_conj(a + 4, r + 4);
}

/* Normalize a dual quaternion in place: unit real part, dual part orthogonal
 * to it.  Returns -1 on a malformed input. */
static int dq_unit(double q[8])
{
    double r[4];
    if (q_unit(q, r) != 0) return -1;
    for (int i = 0; i < 4; i++) {
        if (!isfinite(q[4 + i])) return -1;
    }
    const double dotrd = q_dot(r, q + 4);
    for (int i = 0; i < 4; i++) {
        q[i] = r[i];
        q[4 + i] = q[4 + i] - dotrd * r[i];
    }
    return 0;
}

int wubu_dualquat_sclerp(const double a[8], const double b[8], double t, double out[8])
{
    if (!a || !b || !out || !isfinite(t)) return -1;
    double qa[8], qb[8];
    for (int i = 0; i < 8; i++) {
        qa[i] = a[i];
        qb[i] = b[i];
    }
    if (dq_unit(qa) != 0 || dq_unit(qb) != 0) return -1;

    /* Shortest arc on the rotation part; the dual part flips with it. */
    if (q_dot(qa, qb) < 0.0) {
        for (int i = 0; i < 8; i++) qb[i] = -qb[i];
    }

    double qac[8], rel[8];
    dq_conj(qa, qac);
    dq_mul(qac, qb, rel);

    double re[4] = { rel[0], rel[1], rel[2], rel[3] };
    double de[4] = { rel[4], rel[5], rel[6], rel[7] };
    const double s = sqrt(re[1] * re[1] + re[2] * re[2] + re[3] * re[3]);
    const double theta = 2.0 * atan2(s, re[0]);

    double step[8];
    if (s < 1e-9) {
        /* Pure translation (or identity): rel = 1 + eps d; raise to t by
         * scaling the translation part. */
        step[0] = 1.0;
        step[1] = step[2] = step[3] = 0.0;
        for (int i = 0; i < 4; i++) step[4 + i] = t * de[i];
    } else {
        /* rel = exp((theta/2) (u + eps m)): q^t has angle t*theta and the
         * dual part scales by sin(t theta/2) / sin(theta/2). */
        const double half = 0.5 * theta;
        const double sin_half = sin(half);
        const double cos_half = cos(half);
        const double th = t * theta;
        const double c_t = cos(0.5 * th);
        const double s_t = sin(0.5 * th);
        const double ux = re[1] / s, uy = re[2] / s, uz = re[3] / s;
        step[0] = c_t;
        step[1] = ux * s_t;
        step[2] = uy * s_t;
        step[3] = uz * s_t;
        const double dual_scale = (sin_half > 1e-12) ? (s_t / sin_half) : t;
        /* m = dual / sin(theta/2) is folded into dual_scale. */
        for (int i = 0; i < 4; i++) step[4 + i] = de[i] * dual_scale;
        (void)cos_half;
    }

    double res[8];
    dq_mul(qa, step, res);
    if (dq_unit(res) != 0) return -1;
    for (int i = 0; i < 8; i++) out[i] = res[i];
    return 0;
}

/* ---------- Block interpolation for the merge path ---------- */

bool wubu_quat_interp_size_supported(size_t n)
{
    return n == 4u || n == 8u;
}

int wubu_quat_interp_blocks(const float *const *blocks, size_t n_blocks,
                            size_t n, float *out)
{
    if (!blocks || !out || n_blocks == 0u || !wubu_quat_interp_size_supported(n))
        return -1;
    const size_t n_quat = n / 4u; /* 1 or 2 independent quaternions */

    /* Validate every slot up front so a malformed block leaves out untouched. */
    for (size_t b = 0u; b < n_blocks; b++) {
        if (!blocks[b]) return -1;
        for (size_t q = 0u; q < n_quat; q++) {
            double p[4], u[4];
            for (int i = 0; i < 4; i++) p[i] = (double)blocks[b][q * 4u + (size_t)i];
            if (q_unit(p, u) != 0) return -1;
        }
    }

    double acc[2][4];
    for (size_t q = 0u; q < n_quat; q++) {
        for (int i = 0; i < 4; i++) acc[q][i] = (double)blocks[0][q * 4u + (size_t)i];
        double tmp[4];
        if (q_unit(acc[q], tmp) != 0) return -1;
        for (int i = 0; i < 4; i++) acc[q][i] = tmp[i];
    }
    for (size_t b = 1u; b < n_blocks; b++) {
        const double w = 1.0 / (double)(b + 1u);
        for (size_t q = 0u; q < n_quat; q++) {
            double cur[4], nxt[4];
            for (int i = 0; i < 4; i++) cur[i] = (double)blocks[b][q * 4u + (size_t)i];
            if (wubu_quat_slerp(acc[q], cur, w, nxt) != 0) return -1;
            for (int i = 0; i < 4; i++) acc[q][i] = nxt[i];
        }
    }
    for (size_t q = 0u; q < n_quat; q++)
        for (int i = 0; i < 4; i++) out[q * 4u + (size_t)i] = (float)acc[q][i];
    return 0;
}
