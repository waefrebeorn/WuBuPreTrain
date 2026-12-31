/* Standalone finite-difference test for the SO(d) nest rotation transition. */
#include "wubu_nest_rot.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static double frand(unsigned *s)
{
    *s = (*s) * 1664525u + 1013904223u;
    return ((double)(*s & 0xFFFFFFu) / (double)0x1000000u) * 2.0 - 1.0;
}

static int check_dims(int d)
{
    const size_t P = wubu_nest_rot_param_count(d);
    float *raw = (float *)calloc(P, sizeof(float));
    float *x = (float *)calloc((size_t)d, sizeof(float));
    float *y = (float *)calloc((size_t)d, sizeof(float));
    float *dy = (float *)calloc((size_t)d, sizeof(float));
    float *dx = (float *)calloc((size_t)d, sizeof(float));
    float *g = (float *)calloc(P, sizeof(float));
    if (!raw || !x || !y || !dy || !dx || !g) return 1;
    wubu_nest_rot_init(d, raw);
    unsigned seed = 12345u + (unsigned)d;
    for (int i = 0; i < d; i++) x[i] = (float)frand(&seed);
    /* identity init must be an exact identity map */
    wubu_nest_rot_forward(d, raw, x, y, 0);
    for (int i = 0; i < d; i++) {
        if (fabs((double)y[i] - (double)x[i]) > 1e-5) {
            printf("FAIL init identity d=%d i=%d (%.6f vs %.6f)\n", d, i, y[i], x[i]);
            return 1;
        }
    }
    /* perturb params away from identity */
    for (size_t i = 0; i < P; i++) raw[i] += (float)(0.35 * frand(&seed));
    for (int i = 0; i < d; i++) dy[i] = (float)frand(&seed);
    wubu_nest_rot_forward(d, raw, x, y, 0);
    /* orthogonality: ||y|| == ||x|| */
    double nx = 0.0, ny = 0.0;
    for (int i = 0; i < d; i++) { nx += (double)x[i] * x[i]; ny += (double)y[i] * y[i]; }
    if (fabs(nx - ny) > 1e-4 * (1.0 + nx)) {
        printf("FAIL orthogonality d=%d (%.8f vs %.8f)\n", d, nx, ny);
        return 1;
    }
    if (wubu_nest_rot_backward(d, raw, x, dy, dx, g, 0) != 0) return 1;
    double loss0 = 0.0;
    for (int i = 0; i < d; i++) loss0 += (double)dy[i] * y[i];
    for (size_t p = 0; p < P; p++) {
        const float orig = raw[p];
        const double eps = 1e-4;
        float *rp = (float *)malloc(P * sizeof(float));
        float *yi = (float *)malloc((size_t)d * sizeof(float));
        memcpy(rp, raw, P * sizeof(float));
        rp[p] = (float)(orig + eps);
        wubu_nest_rot_forward(d, rp, x, yi, 0);
        double lp = 0.0;
        for (int i = 0; i < d; i++) lp += (double)dy[i] * yi[i];
        rp[p] = (float)(orig - eps);
        wubu_nest_rot_forward(d, rp, x, yi, 0);
        double lm = 0.0;
        for (int i = 0; i < d; i++) lm += (double)dy[i] * yi[i];
        double fd = (lp - lm) / (2.0 * eps);
        if (fabs(fd - (double)g[p]) > 2e-2 * (1.0 + fabs(fd))) {
            printf("FAIL grad d=%d p=%zu fd=%.6f analytic=%.6f\n", d, p, fd, g[p]);
            free(rp); free(yi);
            return 1;
        }
        free(rp); free(yi);
    }
    /* adjoint check: <R x, dy> == <x, R^T dy> */
    double a = 0.0, b = 0.0;
    for (int i = 0; i < d; i++) { a += (double)y[i] * dy[i]; b += (double)x[i] * dx[i]; }
    if (fabs(a - b) > 1e-3 * (1.0 + fabs(a))) {
        printf("FAIL adjoint d=%d (%.6f vs %.6f)\n", d, a, b);
        return 1;
    }
    /* matched-parameter identity control: same params, exact identity */
    wubu_nest_rot_forward(d, raw, x, y, 1);
    float *dx0 = (float *)calloc((size_t)d, sizeof(float));
    wubu_nest_rot_backward(d, raw, x, dy, dx0, g, 1);
    int bad = 0;
    for (int i = 0; i < d; i++) {
        if (fabs((double)y[i] - (double)x[i]) > 1e-7 || fabs((double)dx0[i] - (double)dy[i]) > 1e-7)
            bad = 1;
    }
    free(dx0);
    if (bad) { printf("FAIL identity control d=%d\n", d); return 1; }
    printf("PASS nest_rot d=%d params=%zu\n", d, P);
    free(raw); free(x); free(y); free(dy); free(dx); free(g);
    return 0;
}

int main(void)
{
    int rc = 0;
    rc |= check_dims(4);
    rc |= check_dims(8);
    rc |= check_dims(16);
    rc |= check_dims(7);
    return rc;
}
