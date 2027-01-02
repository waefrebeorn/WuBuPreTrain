/*
 * wubu_linear_attn.c -- Causal ELU+1 linear attention (C11, CPU).
 *
 * Ported from WuBuMath/src/nn/wubu_hyp_linear_attn.c into the live shape
 * contract used by the WuBu attention block:
 *   phi(x) = elu(x) + 1 = (x > 0) ? x + 1 : exp(x)
 * Per head h and causal position t (s <= t):
 *   KV_t = sum_{s<=t} phi(k_s) outer v_s
 *   Z_t  = sum_{s<=t} phi(k_s)
 *   y_t  = (KV_t^T phi(q_t)) / (phi(q_t) . Z_t + eps)
 * The backward pass is analytic through the ELU+1 feature map and uses a
 * forward state pass for dq plus a reverse state pass for dk/dv (O(T d^2)
 * time, O(d^2) state, no T x T materialization).
 */
#include "wubu_linear_attn.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static inline double la_phi(double x)
{
    return (x > 0.0) ? (x + 1.0) : exp(x);
}

static inline double la_dphi(double x)
{
    return (x > 0.0) ? 1.0 : exp(x);
}

static int la_shape_ok(const WuBuLinearAttnShape *sh)
{
    if (!sh) return 0;
    if (sh->T == 0u || sh->D == 0u || sh->H == 0u || sh->DH == 0u) return 0;
    if (sh->DH * sh->H != sh->D) return 0;
    if (!(sh->eps > 0.0f) || !isfinite(sh->eps)) return 0;
    return 1;
}

int wubu_linear_attn_fwd(const WuBuLinearAttnShape *sh,
                         const float *q, const float *k, const float *v,
                         float *y, float *den)
{
    if (!la_shape_ok(sh) || !q || !k || !v || !y || !den) return -1;
    const size_t T = sh->T, D = sh->D, H = sh->H, DH = sh->DH;
    const double eps = (double)sh->eps;

    double *kv = (double *)malloc(DH * DH * sizeof(double));
    double *z  = (double *)malloc(DH * sizeof(double));
    if (!kv || !z) { free(kv); free(z); return -1; }

    for (size_t h = 0; h < H; h++) {
        memset(kv, 0, DH * DH * sizeof(double));
        memset(z, 0, DH * sizeof(double));
        for (size_t t = 0; t < T; t++) {
            const size_t base = t * D + h * DH;
            for (size_t i = 0; i < DH; i++) {
                const double kf = la_phi((double)k[base + i]);
                z[i] += kf;
                for (size_t j = 0; j < DH; j++)
                    kv[i * DH + j] += kf * (double)v[base + j];
            }
            double dsum = eps;
            for (size_t i = 0; i < DH; i++)
                dsum += la_phi((double)q[base + i]) * z[i];
            if (!(dsum > 0.0) || !isfinite(dsum)) dsum = eps;
            den[t * H + h] = (float)dsum;
            for (size_t j = 0; j < DH; j++) {
                double acc = 0.0;
                for (size_t i = 0; i < DH; i++)
                    acc += la_phi((double)q[base + i]) * kv[i * DH + j];
                y[base + j] = (float)(acc / dsum);
            }
        }
    }
    free(kv);
    free(z);
    return 0;
}

int wubu_linear_attn_bwd(const WuBuLinearAttnShape *sh,
                         const float *q, const float *k, const float *v,
                         const float *y, const float *den, const float *dy,
                         float *dq, float *dk, float *dv)
{
    if (!la_shape_ok(sh) || !q || !k || !v || !y || !den || !dy ||
        !dq || !dk || !dv)
        return -1;
    const size_t T = sh->T, D = sh->D, H = sh->H, DH = sh->DH;

    double *kv = (double *)malloc(DH * DH * sizeof(double));
    double *z  = (double *)malloc(DH * sizeof(double));
    double *bmat = (double *)malloc(DH * DH * sizeof(double));
    double *cvec = (double *)malloc(DH * sizeof(double));
    double *dn = (double *)malloc(DH * sizeof(double));
    double *qf = (double *)malloc(DH * sizeof(double));
    if (!kv || !z || !bmat || !cvec || !dn || !qf) {
        free(kv); free(z); free(bmat); free(cvec); free(dn); free(qf);
        return -1;
    }

    for (size_t h = 0; h < H; h++) {
        /* Pass 1 (forward): recompute KV_t / Z_t and accumulate dq. */
        memset(kv, 0, DH * DH * sizeof(double));
        memset(z, 0, DH * sizeof(double));
        for (size_t t = 0; t < T; t++) {
            const size_t base = t * D + h * DH;
            const double r = 1.0 / (double)den[t * H + h];
            double dD = 0.0;
            for (size_t j = 0; j < DH; j++) {
                dn[j] = (double)dy[base + j] * r;
                dD -= (double)dy[base + j] * (double)y[base + j] * r;
            }
            for (size_t i = 0; i < DH; i++) {
                const double kf = la_phi((double)k[base + i]);
                z[i] += kf;
                for (size_t j = 0; j < DH; j++)
                    kv[i * DH + j] += kf * (double)v[base + j];
            }
            for (size_t i = 0; i < DH; i++) {
                double dqf = 0.0;
                for (size_t j = 0; j < DH; j++) dqf += kv[i * DH + j] * dn[j];
                dqf += z[i] * dD;
                dq[base + i] = (float)(dqf * la_dphi((double)q[base + i]));
            }
        }
        /* Pass 2 (reverse): B_s = sum_{t>=s} phi(q_t) outer dN_t, c_s. */
        memset(bmat, 0, DH * DH * sizeof(double));
        memset(cvec, 0, DH * sizeof(double));
        for (size_t ti = T; ti > 0u; ti--) {
            const size_t t = ti - 1u;
            const size_t base = t * D + h * DH;
            const double r = 1.0 / (double)den[t * H + h];
            double dD = 0.0;
            for (size_t j = 0; j < DH; j++) {
                dn[j] = (double)dy[base + j] * r;
                dD -= (double)dy[base + j] * (double)y[base + j] * r;
            }
            for (size_t i = 0; i < DH; i++) {
                qf[i] = la_phi((double)q[base + i]);
                cvec[i] += qf[i] * dD;
                for (size_t j = 0; j < DH; j++)
                    bmat[i * DH + j] += qf[i] * dn[j];
            }
            for (size_t i = 0; i < DH; i++) {
                double dkf = cvec[i];
                for (size_t j = 0; j < DH; j++)
                    dkf += bmat[i * DH + j] * (double)v[base + j];
                dk[base + i] = (float)(dkf * la_dphi((double)k[base + i]));
            }
            for (size_t j = 0; j < DH; j++) {
                double dvf = 0.0;
                for (size_t i = 0; i < DH; i++)
                    dvf += bmat[i * DH + j] * la_phi((double)k[base + i]);
                dv[base + j] = (float)dvf;
            }
        }
    }
    free(kv); free(z); free(bmat); free(cvec); free(dn); free(qf);
    return 0;
}

int wubu_linear_attn_state_init(WuBuLinearAttnState *st,
                                size_t D, size_t H, size_t DH)
{
    if (!st) return -1;
    memset(st, 0, sizeof(*st));
    if (D == 0u || H == 0u || DH == 0u || H * DH != D) return -1;
    st->D = D; st->H = H; st->DH = DH;
    st->kv = (float *)calloc(H * DH * DH, sizeof(float));
    st->z  = (float *)calloc(H * DH, sizeof(float));
    if (!st->kv || !st->z) {
        free(st->kv); free(st->z);
        st->kv = NULL; st->z = NULL;
        return -1;
    }
    return 0;
}

void wubu_linear_attn_state_reset(WuBuLinearAttnState *st)
{
    if (!st || !st->kv || !st->z) return;
    memset(st->kv, 0, st->H * st->DH * st->DH * sizeof(float));
    memset(st->z, 0, st->H * st->DH * sizeof(float));
}

void wubu_linear_attn_state_free(WuBuLinearAttnState *st)
{
    if (!st) return;
    free(st->kv);
    free(st->z);
    st->kv = NULL; st->z = NULL;
    st->D = st->H = st->DH = 0u;
}

int wubu_linear_attn_step(const WuBuLinearAttnShape *sh,
                          WuBuLinearAttnState *st,
                          const float *q, const float *k, const float *v,
                          float *y)
{
    if (!la_shape_ok(sh) || !st || !q || !k || !v || !y) return -1;
    if (st->D != sh->D || st->H != sh->H || st->DH != sh->DH) return -1;
    const size_t D = sh->D, H = sh->H, DH = sh->DH;
    const double eps = (double)sh->eps;
    for (size_t h = 0; h < H; h++) {
        const size_t base = h * DH;
        float *kv = st->kv + h * DH * DH;
        float *z  = st->z + h * DH;
        for (size_t i = 0; i < DH; i++) {
            const double kf = la_phi((double)k[base + i]);
            z[i] = (float)((double)z[i] + kf);
            for (size_t j = 0; j < DH; j++)
                kv[i * DH + j] = (float)((double)kv[i * DH + j] +
                                         kf * (double)v[base + j]);
        }
        double dsum = eps;
        for (size_t i = 0; i < DH; i++)
            dsum += la_phi((double)q[base + i]) * (double)z[i];
        if (!(dsum > 0.0) || !isfinite(dsum)) dsum = eps;
        for (size_t j = 0; j < DH; j++) {
            double acc = 0.0;
            for (size_t i = 0; i < DH; i++)
                acc += la_phi((double)q[base + i]) * (double)kv[i * DH + j];
            y[base + j] = (float)(acc / dsum);
        }
    }
    return 0;
}