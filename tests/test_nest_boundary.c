/* Finite-difference + control test for the learnable nest boundary points. */
#include "wubu_nest_boundary.h"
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

static double loss_of(int d, int k_use, int k_total, double c_from, double c_to,
                      int transport_on, const float *raw, const float *rot,
                      const float *x, const float *dy, float *x_out)
{
    wubu_nest_boundary_forward(d, k_use, k_total, c_from, c_to, transport_on,
                               raw, rot, 0, x, x_out);
    double l = 0.0;
    for (int i = 0; i < d; i++) l += (double)dy[i] * (double)x_out[i];
    return l;
}

static int check_dims(int d, int k_use, int k_total, int transport_on)
{
    const size_t P = wubu_nest_boundary_param_count(d, k_total);
    const size_t RP = wubu_nest_rot_param_count(d);
    float *raw = (float *)calloc(P, sizeof(float));
    float *rot = (float *)calloc(RP, sizeof(float));
    float *x = (float *)calloc((size_t)d, sizeof(float));
    float *y = (float *)calloc((size_t)d, sizeof(float));
    float *dy = (float *)calloc((size_t)d, sizeof(float));
    float *dx = (float *)calloc((size_t)d, sizeof(float));
    float *gr = (float *)calloc(P, sizeof(float));
    float *grot = (float *)calloc(RP, sizeof(float));
    if (!raw || !rot || !x || !y || !dy || !dx || !gr || !grot) return 1;

    wubu_nest_boundary_init(d, k_total, raw);
    /* gate = 0 init must be an exact identity */
    unsigned seed = 777u + (unsigned)d * 13u + (unsigned)transport_on;
    for (int i = 0; i < d; i++) x[i] = (float)(0.4 * frand(&seed));
    wubu_nest_boundary_forward(d, k_use, k_total, 0.8, 1.3, transport_on,
                               raw, rot, 0, x, y);
    for (int i = 0; i < d; i++) {
        if (fabs((double)y[i] - (double)x[i]) > 1e-6) {
            printf("FAIL init identity d=%d i=%d\n", d, i);
            return 1;
        }
    }
    /* K=0 control is identity while keeping a full parameter block */
    {
        float *r0 = (float *)calloc(P, sizeof(float));
        wubu_nest_boundary_init(d, k_total, r0);
        wubu_nest_boundary_forward(d, 0, k_total, 0.8, 1.3, transport_on,
                                   r0, rot, 0, x, y);
        for (int i = 0; i < d; i++) {
            if (fabs((double)y[i] - (double)x[i]) > 0.0) {
                printf("FAIL K=0 control changed x d=%d i=%d\n", d, i);
                return 1;
            }
        }
        free(r0);
    }

    /* perturb away from identity/zero */
    wubu_nest_rot_init(d, rot);
    for (size_t i = 0; i < RP; i++) rot[i] += (float)(0.25 * frand(&seed));
    for (int b = 0; b < k_use; b++) {
        float *vb = raw + (size_t)b * (size_t)d;
        for (int j = 0; j < d; j++) vb[j] += (float)(0.2 * frand(&seed));
    }
    raw[(size_t)k_total * (size_t)d + 0] = (float)(0.3 * frand(&seed));
    raw[(size_t)k_total * (size_t)d + 1] = (float)(0.3 * frand(&seed));
    raw[(size_t)k_total * (size_t)d + 2] = (float)(0.4 + 0.2 * frand(&seed));
    for (int i = 0; i < d; i++) dy[i] = (float)frand(&seed);

    if (wubu_nest_boundary_backward(d, k_use, k_total, 0.8, 1.3, transport_on,
                                    raw, rot, 0, x, dy, dx, gr, grot) != 0) {
        printf("FAIL backward rc\n");
        return 1;
    }
    const double eps = 2e-4;
    float *rp = (float *)malloc(P * sizeof(float));
    float *rr = (float *)malloc(RP * sizeof(float));
    /* boundary + gate params */
    for (size_t p = 0; p < P; p++) {
        memcpy(rp, raw, P * sizeof(float));
        rp[p] = (float)((double)raw[p] + eps);
        const double lp = loss_of(d, k_use, k_total, 0.8, 1.3, transport_on,
                                  rp, rot, x, dy, y);
        rp[p] = (float)((double)raw[p] - eps);
        const double lm = loss_of(d, k_use, k_total, 0.8, 1.3, transport_on,
                                  rp, rot, x, dy, y);
        const double fd = (lp - lm) / (2.0 * eps);
        if (fabs(fd - (double)gr[p]) > 5e-3 * (1.0 + fabs(fd))) {
            printf("FAIL grad_raw d=%d tr=%d p=%zu analytic=%.6g fd=%.6g\n",
                   d, transport_on, p, gr[p], fd);
            return 1;
        }
    }
    /* rotation params */
    for (size_t p = 0; p < RP; p++) {
        memcpy(rr, rot, RP * sizeof(float));
        rr[p] = (float)((double)rot[p] + eps);
        const double lp = loss_of(d, k_use, k_total, 0.8, 1.3, transport_on,
                                  raw, rr, x, dy, y);
        rr[p] = (float)((double)rot[p] - eps);
        const double lm = loss_of(d, k_use, k_total, 0.8, 1.3, transport_on,
                                  raw, rr, x, dy, y);
        const double fd = (lp - lm) / (2.0 * eps);
        if (fabs(fd - (double)grot[p]) > 5e-3 * (1.0 + fabs(fd))) {
            printf("FAIL grad_rot d=%d tr=%d p=%zu analytic=%.6g fd=%.6g\n",
                   d, transport_on, p, grot[p], fd);
            return 1;
        }
    }
    /* dx_out */
    for (int p = 0; p < d; p++) {
        float *xp = (float *)malloc((size_t)d * sizeof(float));
        memcpy(xp, x, (size_t)d * sizeof(float));
        xp[p] = (float)((double)x[p] + eps);
        const double lp = loss_of(d, k_use, k_total, 0.8, 1.3, transport_on,
                                  raw, rot, xp, dy, y);
        xp[p] = (float)((double)x[p] - eps);
        const double lm = loss_of(d, k_use, k_total, 0.8, 1.3, transport_on,
                                  raw, rot, xp, dy, y);
        const double fd = (lp - lm) / (2.0 * eps);
        if (fabs(fd - (double)dx[p]) > 5e-3 * (1.0 + fabs(fd))) {
            printf("FAIL grad_x d=%d tr=%d p=%d analytic=%.6g fd=%.6g\n",
                   d, transport_on, p, dx[p], fd);
            free(xp);
            return 1;
        }
        free(xp);
    }
    free(rp); free(rr);
    free(raw); free(rot); free(x); free(y); free(dy); free(dx); free(gr); free(grot);
    return 0;
}

int main(void)
{
    int fail = 0;
    /* matched-parameter control block size */
    if (wubu_nest_boundary_param_count(16, WUBU_NEST_BOUNDARY_CTRL_K) !=
        wubu_nest_boundary_param_count(16, 3)) {
        printf("FAIL control param count\n");
        return 1;
    }
    fail |= check_dims(6, 2, 3, 0);
    fail |= check_dims(6, 2, 3, 1);
    fail |= check_dims(8, 3, 3, 1);
    if (fail) {
        printf("FAIL test_nest_boundary\n");
        return 1;
    }
    printf("PASS test_nest_boundary\n");
    return 0;
}
