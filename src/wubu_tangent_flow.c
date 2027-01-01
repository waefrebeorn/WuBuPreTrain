/*
 * wubu_tangent_flow.c -- per-level low-rank tangent flow field.
 * See include/wubu_tangent_flow.h for the parameterization.
 */
#include "wubu_tangent_flow.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

size_t wubu_tangent_flow_param_count(int d, int rank)
{
    if (d <= 0 || rank <= 0) return 0u;
    if (rank > d) rank = d;
    return 2u * (size_t)d * (size_t)rank + (size_t)rank + (size_t)d;
}

static float tf_init_value(size_t idx, int d)
{
    uint64_t x = (uint64_t)(idx + 1u) * 0x9E3779B97F4A7C15ULL;
    x ^= x >> 33;
    x *= 0xFF51AFD7ED558CCDULL;
    x ^= x >> 33;
    const double u = (double)(x >> 11) * (1.0 / 9007199254740992.0);
    const double scale = 1.0 / sqrt((double)(d > 0 ? d : 1));
    return (float)((2.0 * u - 1.0) * scale);
}

void wubu_tangent_flow_init(int d, int rank, float *raw)
{
    if (!raw || d <= 0 || rank <= 0) return;
    if (rank > d) rank = d;
    const size_t D = (size_t)d, R = (size_t)rank;
    float *w1 = raw;
    float *b1 = w1 + R * D;
    float *w2 = b1 + R;
    float *b2 = w2 + D * R;
    for (size_t i = 0; i < R * D; i++) w1[i] = tf_init_value(i, d);
    for (size_t i = 0; i < R; i++) b1[i] = 0.0f;
    for (size_t i = 0; i < D * R; i++) w2[i] = 0.0f;
    for (size_t i = 0; i < D; i++) b2[i] = 0.0f;
}

static double silu_d(double z)
{
    const double s = 1.0 / (1.0 + exp(-z));
    return z * s;
}

static double silu_grad_d(double z)
{
    const double s = 1.0 / (1.0 + exp(-z));
    return s * (1.0 + z * (1.0 - s));
}

int wubu_tangent_flow_forward(int d, int rank, const float *raw,
                              const float *v, float *y, float gain,
                              int identity)
{
    if (d <= 0 || rank <= 0 || !v || !y) return -1;
    if (rank > d) rank = d;
    const size_t D = (size_t)d, R = (size_t)rank;
    if (identity || !raw || gain == 0.0f) {
        if (y != v) memcpy(y, v, D * sizeof(float));
        return 0;
    }
    const float *w1 = raw;
    const float *b1 = w1 + R * D;
    const float *w2 = b1 + R;
    const float *b2 = w2 + D * R;

    double hstack[256];
    double *h = (R <= 256u) ? hstack : (double *)malloc(R * sizeof(double));
    if (!h) return -1;
    for (size_t a = 0; a < R; a++) {
        const float *row = w1 + a * D;
        double z = (double)b1[a];
        for (size_t k = 0; k < D; k++) z += (double)row[k] * (double)v[k];
        h[a] = silu_d(z);
    }
    for (size_t j = 0; j < D; j++) {
        const float *row = w2 + j * R;
        double acc = (double)b2[j];
        for (size_t a = 0; a < R; a++) acc += (double)row[a] * h[a];
        y[j] = (float)((double)v[j] + (double)gain * acc);
    }
    if (h != hstack) free(h);
    return 0;
}

int wubu_tangent_flow_backward(int d, int rank, const float *raw,
                               const float *v, const float *dy, float *dv,
                               float *grad_raw, float gain, int identity)
{
    if (d <= 0 || rank <= 0 || !v || !dy || !dv) return -1;
    if (rank > d) rank = d;
    const size_t D = (size_t)d, R = (size_t)rank;
    if (identity || !raw || gain == 0.0f) {
        if (dv != dy) memcpy(dv, dy, D * sizeof(float));
        return 0;
    }
    const float *w1 = raw;
    const float *b1 = w1 + R * D;
    const float *w2 = (const float *)(b1 + R);

    double hstack[256], gstack[256];
    double *h = (R <= 256u) ? hstack : (double *)malloc(R * sizeof(double));
    double *gz = (R <= 256u) ? gstack : (double *)malloc(R * sizeof(double));
    if (!h || !gz) {
        if (h != hstack) free(h);
        if (gz != gstack) free(gz);
        return -1;
    }
    /* h = silu(W_down v + b_down); gz = gain * silu'(z) * (W_up^T dy) */
    for (size_t a = 0; a < R; a++) {
        const float *row = w1 + a * D;
        double z = (double)b1[a];
        for (size_t k = 0; k < D; k++) z += (double)row[k] * (double)v[k];
        h[a] = silu_d(z);
        double dhd = 0.0;
        for (size_t j = 0; j < D; j++) dhd += (double)w2[j * R + a] * (double)dy[j];
        gz[a] = (double)gain * silu_grad_d(z) * dhd;
    }
    if (grad_raw) {
        float *gw1 = grad_raw;
        float *gb1 = gw1 + R * D;
        float *gw2 = gb1 + R;
        float *gb2 = gw2 + D * R;
        for (size_t j = 0; j < D; j++) {
            const double dyg = (double)gain * (double)dy[j];
            gb2[j] += (float)dyg;
            for (size_t a = 0; a < R; a++) gw2[j * R + a] += (float)(dyg * h[a]);
        }
        for (size_t a = 0; a < R; a++) {
            gb1[a] += (float)gz[a];
            float *gw = gw1 + a * D;
            for (size_t k = 0; k < D; k++) gw[k] += (float)(gz[a] * (double)v[k]);
        }
    }
    /* dv = dy + W_down^T gz, written last so dv may alias dy */
    for (size_t k = 0; k < D; k++) {
        double acc = (double)dy[k];
        for (size_t a = 0; a < R; a++) acc += (double)w1[a * D + k] * gz[a];
        dv[k] = (float)acc;
    }
    if (h != hstack) free(h);
    if (gz != gstack) free(gz);
    return 0;
}
