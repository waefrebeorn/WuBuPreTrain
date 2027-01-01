/* Standalone finite-difference test for the level descriptor / spread module. */
#include "wubu_nest_desc.h"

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
    const size_t P = wubu_nest_desc_param_count(d);
    float *raw = (float *)calloc(P, sizeof(float));
    float *ld_rot = (float *)calloc((size_t)d, sizeof(float));
    float *ld_in = (float *)calloc((size_t)d, sizeof(float));
    float *ctx = (float *)calloc((size_t)d, sizeof(float));
    float *dctx = (float *)calloc((size_t)d, sizeof(float));
    float *dldr = (float *)calloc((size_t)d, sizeof(float));
    float *g = (float *)calloc(P, sizeof(float));
    float *g2 = (float *)calloc(P, sizeof(float));
    if (!raw || !ld_rot || !ld_in || !ctx || !dctx || !dldr || !g || !g2) {
        free(raw); free(ld_rot); free(ld_in); free(ctx); free(dctx);
        free(dldr); free(g); free(g2);
        return 1;
    }
    wubu_nest_desc_init(d, raw);
    unsigned seed = 9001u + (unsigned)d;
    for (int i = 0; i < d; i++) ld_rot[i] = (float)frand(&seed);
    float sigma = 0.0f;
    wubu_nest_desc_forward(d, raw, ld_rot, ld_in, ctx, &sigma);
    if (fabs((double)sigma - 1.0) > 1e-5) {
        printf("FAIL init sigma d=%d (%.6f)\n", d, sigma);
        return 1;
    }
    for (int i = 0; i < d; i++) {
        if (fabs((double)ctx[i]) > 1e-6 || fabs((double)ld_in[i]) > 1e-6) {
            printf("FAIL init identity d=%d i=%d\n", d, i);
            return 1;
        }
    }
    /* sigma stays strictly positive across the raw range */
    for (int i = 0; i < 12; i++) {
        float probe[64];
        memset(probe, 0, sizeof(probe));
        probe[d] = (float)((i - 6) * 3.0);
        float sv = wubu_nest_desc_sigma(probe, d);
        if (!(sv > 0.0f) || !isfinite(sv)) {
            printf("FAIL sigma positivity %g -> %g\n", probe[d], sv);
            return 1;
        }
    }
    /* perturb away from the identity init */
    for (size_t i = 0; i < P; i++) raw[i] += (float)(0.2 * frand(&seed));
    for (int i = 0; i < d; i++) dctx[i] = (float)frand(&seed);
    const float dsig = (float)(0.3 * frand(&seed));
    wubu_nest_desc_forward(d, raw, ld_rot, ld_in, ctx, &sigma);
    memset(dldr, 0, (size_t)d * sizeof(float));
    wubu_nest_desc_backward(d, raw, ld_in, ld_rot, sigma, dctx, &dsig, dldr, g);

    /* finite differences over all params and over ld_rot */
    const double eps = 1e-3;
    for (size_t i = 0; i < P; i++) {
        double orig = (double)raw[i];
        float li1[64], c1[64], li2[64], c2[64], s1, s2;
        raw[i] = (float)(orig + eps);
        wubu_nest_desc_forward(d, raw, ld_rot, li1, c1, &s1);
        double v1 = 0.0;
        for (int j = 0; j < d; j++) v1 += (double)dctx[j] * (double)c1[j];
        v1 += (double)dsig * (double)s1;
        raw[i] = (float)(orig - eps);
        wubu_nest_desc_forward(d, raw, ld_rot, li2, c2, &s2);
        double v2 = 0.0;
        for (int j = 0; j < d; j++) v2 += (double)dctx[j] * (double)c2[j];
        v2 += (double)dsig * (double)s2;
        raw[i] = (float)orig;
        double fd = (v1 - v2) / (2.0 * eps);
        if (fabs(fd - (double)g[i]) > 2e-2 * (1.0 + fabs(fd))) {
            printf("FAIL grad d=%d param=%zu analytic=%.6f fd=%.6f\n",
                   d, i, (double)g[i], fd);
            return 1;
        }
    }
    for (int i = 0; i < d; i++) {
        double orig = (double)ld_rot[i];
        float li1[64], c1[64], li2[64], c2[64], s1, s2;
        ld_rot[i] = (float)(orig + eps);
        wubu_nest_desc_forward(d, raw, ld_rot, li1, c1, &s1);
        double v1 = 0.0;
        for (int j = 0; j < d; j++) v1 += (double)dctx[j] * (double)c1[j];
        ld_rot[i] = (float)(orig - eps);
        wubu_nest_desc_forward(d, raw, ld_rot, li2, c2, &s2);
        double v2 = 0.0;
        for (int j = 0; j < d; j++) v2 += (double)dctx[j] * (double)c2[j];
        ld_rot[i] = (float)orig;
        double fd = (v1 - v2) / (2.0 * eps);
        if (fabs(fd - (double)dldr[i]) > 2e-2 * (1.0 + fabs(fd))) {
            printf("FAIL grad d=%d ld_rot[%d] analytic=%.6f fd=%.6f\n",
                   d, i, (double)dldr[i], fd);
            return 1;
        }
    }
    free(raw); free(ld_rot); free(ld_in); free(ctx); free(dctx);
    free(dldr); free(g); free(g2);
    return 0;
}

int main(void)
{
    int fails = 0;
    int dims[] = {4, 8, 16, 32, 64};
    for (size_t i = 0; i < sizeof(dims) / sizeof(dims[0]); i++)
        fails += check_dims(dims[i]);
    if (fails) { printf("FAILED %d\n", fails); return 1; }
    printf("OK nest_desc\n");
    return 0;
}
