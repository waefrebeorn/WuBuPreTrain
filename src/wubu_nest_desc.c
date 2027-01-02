/*
 * wubu_nest_desc.c -- learnable level descriptor ld_i and spread sigma_i.
 * See include/wubu_nest_desc.h for the parameterization.
 */
#include "wubu_nest_desc.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static double desc_softplus(double x)
{
    if (x > 30.0) return x;
    if (x < -30.0) return exp(x);
    return log1p(exp(x));
}

static double desc_sigmoid(double x)
{
    if (x >= 0.0) {
        double e = exp(-x);
        return 1.0 / (1.0 + e);
    }
    double e = exp(x);
    return e / (1.0 + e);
}

size_t wubu_nest_desc_param_count(int d)
{
    if (d <= 0) return 0u;
    const size_t dd = (size_t)d;
    return dd + 1u + dd * dd + dd + dd * (dd + 1u) + dd;
}

void wubu_nest_desc_init(int d, float *raw)
{
    if (!raw || d <= 0) return;
    const size_t n = wubu_nest_desc_param_count(d);
    for (size_t i = 0; i < n; i++) raw[i] = 0.0f;
    /* sigma_raw such that softplus(sigma_raw) == 1.0 */
    raw[(size_t)d] = (float)log(exp(1.0) - 1.0);
}

float wubu_nest_desc_sigma(const float *raw, int d)
{
    if (!raw || d <= 0) return 1.0f;
    double sp = desc_softplus((double)raw[(size_t)d]);
    if (sp < 1e-6) sp = 1e-6;
    return (float)sp;
}

int wubu_nest_desc_forward(int d, const float *raw, const float *ld_rot,
                           float *ld_in, float *ctx, float *sigma_out)
{
    if (d <= 0 || !raw || !ld_rot || !ld_in || !ctx) return -1;
    const size_t dd = (size_t)d;
    const float *W  = raw + dd + 1u;
    const float *b  = W + dd * dd;
    const float *P  = b + dd;
    const float *pb = P + dd * (dd + 1u);
    const double sigma = (double)wubu_nest_desc_sigma(raw, d);
    for (size_t j = 0; j < dd; j++) {
        double acc = (double)b[j];
        const float *row = W + j * dd;
        for (size_t k = 0; k < dd; k++) acc += (double)row[k] * (double)ld_rot[k];
        ld_in[j] = (float)tanh(acc);
    }
    for (size_t j = 0; j < dd; j++) {
        const float *row = P + j * (dd + 1u);
        double acc = (double)pb[j];
        for (size_t k = 0; k < dd; k++) acc += (double)row[k] * (double)ld_in[k];
        acc += (double)row[dd] * sigma;
        ctx[j] = (float)acc;
    }
    if (sigma_out) *sigma_out = (float)sigma;
    return 0;
}

int wubu_nest_desc_backward(int d, const float *raw, const float *ld_in,
                            const float *ld_rot, float sigma,
                            const float *d_ctx, const float *d_sigma_in,
                            float *d_ld_rot, float *grad_raw)
{
    if (d <= 0 || !raw || !ld_in || !ld_rot || !d_ctx || !grad_raw) return -1;
    const size_t dd = (size_t)d;
    const float *W  = raw + dd + 1u;
    const float *P  = raw + dd + 1u + dd * dd + dd;
    float *g_sig = grad_raw + dd;
    float *g_W   = grad_raw + dd + 1u;
    float *g_b   = g_W + dd * dd;
    float *g_P   = g_b + dd;
    float *g_pb  = g_P + dd * (dd + 1u);

    double d_sigma = (d_sigma_in != NULL) ? (double)(*d_sigma_in) : 0.0;
    double d_ld_in_stack[1024];
    double *d_ld_in = (dd <= 1024u) ? d_ld_in_stack
                                    : (double *)calloc(dd, sizeof(double));
    if (!d_ld_in) return -2;
    for (size_t j = 0; j < dd; j++) d_ld_in[j] = 0.0;

    /* ctx = P * [ld_in ; sigma] + pb */
    for (size_t j = 0; j < dd; j++) {
        const double dc = (double)d_ctx[j];
        const float *row = P + j * (dd + 1u);
        for (size_t k = 0; k < dd; k++) {
            g_P[j * (dd + 1u) + k] += (float)(dc * (double)ld_in[k]);
            d_ld_in[k] += (double)row[k] * dc;
        }
        g_P[j * (dd + 1u) + dd] += (float)(dc * (double)sigma);
        d_sigma += (double)row[dd] * dc;
        g_pb[j] += (float)dc;
    }

    /* ld_in = tanh(map_w * ld_rot + map_b) */
    for (size_t j = 0; j < dd; j++) {
        const double lin = (double)ld_in[j];
        const double dz = d_ld_in[j] * (1.0 - lin * lin);
        g_b[j] += (float)dz;
        float *wrow = g_W + j * dd;
        const float *Wrow = W + j * dd;
        for (size_t k = 0; k < dd; k++) {
            wrow[k] += (float)(dz * (double)ld_rot[k]);
            if (d_ld_rot) d_ld_rot[k] += (float)(dz * (double)Wrow[k]);
        }
    }

    /* sigma = softplus(sigma_raw) */
    const double sr = (double)raw[dd];
    g_sig[0] += (float)(d_sigma * desc_sigmoid(sr));

    if (d_ld_in != d_ld_in_stack) free(d_ld_in);
    return 0;
}
