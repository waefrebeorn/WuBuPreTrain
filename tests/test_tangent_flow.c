/* Standalone test for the per-level low-rank tangent flow field. */
#include "wubu_tangent_flow.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static double frand(unsigned *s)
{
    *s = (*s) * 1664525u + 1013904223u;
    return ((double)(*s & 0xFFFFFFu) / (double)0x1000000u) * 2.0 - 1.0;
}

static int check_dims(int d, int rank)
{
    const size_t P = wubu_tangent_flow_param_count(d, rank);
    const int rc_eff = (rank > d) ? d : rank;
    const size_t want = 2u * (size_t)d * (size_t)rc_eff + (size_t)rc_eff + (size_t)d;
    if (P != want) {
        printf("FAIL param_count d=%d r=%d (%zu vs %zu)\n", d, rank, P, want);
        return 1;
    }
    float *raw = (float *)calloc(P, sizeof(float));
    float *x = (float *)calloc((size_t)d, sizeof(float));
    float *y = (float *)calloc((size_t)d, sizeof(float));
    float *dy = (float *)calloc((size_t)d, sizeof(float));
    float *dx = (float *)calloc((size_t)d, sizeof(float));
    float *g = (float *)calloc(P, sizeof(float));
    float *rp = (float *)calloc(P, sizeof(float));
    float *yi = (float *)calloc((size_t)d, sizeof(float));
    if (!raw || !x || !y || !dy || !dx || !g || !rp || !yi) return 1;
    wubu_tangent_flow_init(d, rank, raw);
    unsigned seed = 7919u + (unsigned)d * 13u + (unsigned)rank;
    for (int i = 0; i < d; i++) x[i] = (float)frand(&seed);
    /* init must be the exact identity map (W_up = b_up = 0) */
    wubu_tangent_flow_forward(d, rank, raw, x, y, 1.0f, 0);
    for (int i = 0; i < d; i++) {
        if (fabs((double)y[i] - (double)x[i]) > 1e-7) {
            printf("FAIL init identity d=%d r=%d i=%d\n", d, rank, i);
            return 1;
        }
    }
    /* zero gain is the identity as well */
    for (size_t i = 0; i < P; i++) raw[i] += (float)(0.4 * frand(&seed));
    wubu_tangent_flow_forward(d, rank, raw, x, y, 0.0f, 0);
    for (int i = 0; i < d; i++) {
        if (fabs((double)y[i] - (double)x[i]) > 1e-7) {
            printf("FAIL gain0 identity d=%d r=%d\n", d, rank);
            return 1;
        }
    }
    /* finite flow: output must be finite and non-identical to input */
    wubu_tangent_flow_forward(d, rank, raw, x, y, 1.0f, 0);
    double diff = 0.0, ny2 = 0.0;
    for (int i = 0; i < d; i++) {
        if (!isfinite(y[i])) { printf("FAIL nonfinite d=%d\n", d); return 1; }
        diff += fabs((double)y[i] - (double)x[i]);
        ny2 += (double)y[i] * y[i];
    }
    if (!(diff > 1e-7) || !(ny2 > 0.0)) {
        printf("FAIL identity-collapse d=%d r=%d\n", d, rank);
        return 1;
    }
    /* in-place forward must match out-of-place */
    memcpy(yi, x, (size_t)d * sizeof(float));
    wubu_tangent_flow_forward(d, rank, raw, yi, yi, 1.0f, 0);
    for (int i = 0; i < d; i++) {
        if (fabs((double)yi[i] - (double)y[i]) > 1e-6) {
            printf("FAIL in-place forward d=%d\n", d);
            return 1;
        }
    }
    for (int i = 0; i < d; i++) dy[i] = (float)frand(&seed);
    if (wubu_tangent_flow_backward(d, rank, raw, x, dy, dx, g, 1.0f, 0) != 0)
        return 1;
    /* finite-difference check of dv = dL/dv */
    for (int i = 0; i < d; i++) {
        float xp[64], xm[64], yp[64], ym[64];
        if (d > 64) { printf("FAIL test width\n"); return 1; }
        for (int j = 0; j < d; j++) { xp[j] = x[j]; xm[j] = x[j]; }
        xp[i] += 1e-3f;
        xm[i] -= 1e-3f;
        wubu_tangent_flow_forward(d, rank, raw, xp, yp, 1.0f, 0);
        wubu_tangent_flow_forward(d, rank, raw, xm, ym, 1.0f, 0);
        double lp = 0.0, lm = 0.0;
        for (int j = 0; j < d; j++) { lp += (double)yp[j] * dy[j]; lm += (double)ym[j] * dy[j]; }
        const double fd = (lp - lm) / 2e-3;
        if (fabs(fd - (double)dx[i]) > 2e-2 * (1.0 + fabs(fd))) {
            printf("FAIL dv d=%d r=%d i=%d fd=%.6f analytic=%.6f\n",
                   d, rank, i, fd, dx[i]);
            return 1;
        }
    }
    /* finite-difference check of every parameter gradient */
    for (size_t p = 0; p < P; p++) {
        const float orig = raw[p];
        const double eps = 1e-3;
        memcpy(rp, raw, P * sizeof(float));
        rp[p] = (float)(orig + eps);
        wubu_tangent_flow_forward(d, rank, rp, x, yi, 1.0f, 0);
        double lp = 0.0;
        for (int i = 0; i < d; i++) lp += (double)dy[i] * yi[i];
        rp[p] = (float)(orig - eps);
        wubu_tangent_flow_forward(d, rank, rp, x, yi, 1.0f, 0);
        double lm = 0.0;
        for (int i = 0; i < d; i++) lm += (double)dy[i] * yi[i];
        const double fd = (lp - lm) / (2.0 * eps);
        if (fabs(fd - (double)g[p]) > 2e-2 * (1.0 + fabs(fd))) {
            printf("FAIL grad d=%d r=%d p=%zu fd=%.6f analytic=%.6f\n",
                   d, rank, p, fd, g[p]);
            return 1;
        }
    }
    /* identity-flow matched control: same parameter count, exact identity */
    memset(g, 0, P * sizeof(float));
    wubu_tangent_flow_forward(d, rank, raw, x, y, 1.0f, 1);
    if (wubu_tangent_flow_backward(d, rank, raw, x, dy, dx, g, 1.0f, 1) != 0)
        return 1;
    for (int i = 0; i < d; i++) {
        if (fabs((double)y[i] - (double)x[i]) > 1e-7 ||
            fabs((double)dx[i] - (double)dy[i]) > 1e-7) {
            printf("FAIL identity control d=%d r=%d\n", d, rank);
            return 1;
        }
    }
    for (size_t p = 0; p < P; p++) {
        if (g[p] != 0.0f) {
            printf("FAIL identity control leaves params untouched p=%zu\n", p);
            return 1;
        }
    }
    printf("PASS tangent_flow d=%d rank=%d params=%zu\n", d, rank, P);
    free(raw); free(x); free(y); free(dy); free(dx); free(g); free(rp); free(yi);
    return 0;
}

int main(void)
{
    int rc = 0;
    rc |= check_dims(6, 3);
    rc |= check_dims(8, 1);
    rc |= check_dims(16, 4);
    rc |= check_dims(5, 9);   /* rank clamps to d */
    return rc;
}
