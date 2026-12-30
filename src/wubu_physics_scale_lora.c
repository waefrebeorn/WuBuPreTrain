/*
 * wubu_physics_scale_lora.c -- Global-attention Ball-LoRA tangent adapter.
 */
#include "wubu_ball_lora.h"
#include "wubu_physics_scale_internal.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* =====================================================================
 * Global-Attention Ball-LoRA tangent adapter
 * ===================================================================== */

static size_t scale_lora_layer_stride(const WuBuBallLora *l)
{
    return l->rank * l->dim;
}

int wubu_ball_lora_init(WuBuBallLora *lora, size_t n_layers, size_t dim,
                        size_t rank, double alpha, uint64_t seed)
{
    if (!lora || n_layers == 0u || dim == 0u || rank == 0u ||
        !isfinite(alpha) || alpha <= 0.0) return -1;
    memset(lora, 0, sizeof(*lora));
    lora->n_layers = n_layers;
    lora->dim = dim;
    lora->rank = rank;
    lora->alpha = alpha;
    size_t n = n_layers * rank * dim;
    if (n == 0u || n > (SIZE_MAX / sizeof(float)) / 2u) return -2;
    lora->A = (float *)calloc(n, sizeof(float));
    lora->B = (float *)calloc(n, sizeof(float));
    if (!lora->A || !lora->B) { wubu_ball_lora_free(lora); return -3; }
    uint64_t st = seed ? seed : 0x1a2b3c4d5e6f7788ULL;
    double scale = 1.0 / sqrt((double)dim);
    for (size_t i = 0; i < n; i++) lora->A[i] = (float)(scale_urand(&st) * scale);
    return 0;
}

void wubu_ball_lora_free(WuBuBallLora *lora)
{
    if (!lora) return;
    free(lora->A);
    free(lora->B);
    memset(lora, 0, sizeof(*lora));
}

size_t wubu_ball_lora_params(const WuBuBallLora *lora)
{
    if (!lora) return 0u;
    return 2u * lora->n_layers * lora->rank * lora->dim;
}

int wubu_ball_lora_forward(const WuBuBallLora *lora, size_t layer,
                           const float *x, float *y, size_t n_vec)
{
    if (!lora || !x || !y || layer >= lora->n_layers) return -1;
    const size_t D = lora->dim;
    const size_t R = lora->rank;
    const size_t stride = scale_lora_layer_stride(lora);
    const float *A = lora->A + layer * stride;
    const float *B = lora->B + layer * stride;
    const double sc = lora->alpha / (double)R;
    float *h = (float *)calloc(R, sizeof(float));
    if (!h) return -2;
    for (size_t t = 0; t < n_vec; t++) {
        const float *xt = x + t * D;
        float *yt = y + t * D;
        for (size_t r = 0; r < R; r++) {
            double acc = 0.0;
            const float *ar = A + r * D;
            for (size_t j = 0; j < D; j++) acc += (double)ar[j] * (double)xt[j];
            h[r] = (float)acc;
        }
        for (size_t i = 0; i < D; i++) {
            double acc = (double)xt[i];
            const float *bi = B + i * R;
            for (size_t r = 0; r < R; r++) acc += sc * (double)bi[r] * (double)h[r];
            yt[i] = (float)acc;
        }
    }
    free(h);
    return 0;
}

static int scale_lora_backward_accum(const WuBuBallLora *lora, size_t layer,
                                     const float *x, const float *dy,
                                     float *dx, double *dA_acc, double *dB_acc,
                                     size_t n_vec)
{
    if (!lora || !x || !dy || layer >= lora->n_layers) return -1;
    const size_t D = lora->dim;
    const size_t R = lora->rank;
    const size_t stride = scale_lora_layer_stride(lora);
    const float *A = lora->A + layer * stride;
    const float *B = lora->B + layer * stride;
    const double sc = lora->alpha / (double)R;
    float *h = (float *)calloc(R, sizeof(float));
    double *dh = (double *)calloc(R, sizeof(double));
    if (!h || !dh) { free(h); free(dh); return -2; }
    for (size_t t = 0; t < n_vec; t++) {
        const float *xt = x + t * D;
        const float *dyt = dy + t * D;
        float *dxt = dx ? (dx + t * D) : NULL;
        for (size_t r = 0; r < R; r++) {
            double acc = 0.0;
            const float *ar = A + r * D;
            for (size_t j = 0; j < D; j++) acc += (double)ar[j] * (double)xt[j];
            h[r] = (float)acc;
        }
        for (size_t r = 0; r < R; r++) {
            double acc = 0.0;
            for (size_t i = 0; i < D; i++) acc += sc * (double)B[i * R + r] * (double)dyt[i];
            dh[r] = acc;
            if (dA_acc) {
                double *gar = dA_acc + r * D;
                for (size_t j = 0; j < D; j++) gar[j] += acc * (double)xt[j];
            }
        }
        if (dB_acc) {
            for (size_t i = 0; i < D; i++) {
                double *gbi = dB_acc + i * R;
                for (size_t r = 0; r < R; r++)
                    gbi[r] += sc * (double)dyt[i] * (double)h[r];
            }
        }
        if (dxt) {
            for (size_t j = 0; j < D; j++) {
                double acc = (double)dyt[j];
                for (size_t r = 0; r < R; r++) acc += (double)A[r * D + j] * dh[r];
                dxt[j] = (float)acc;
            }
        }
    }
    free(h); free(dh);
    return 0;
}

int wubu_ball_lora_backward(const WuBuBallLora *lora, size_t layer,
                            const float *x, const float *dy,
                            float *dx, float *dA, float *dB, size_t n_vec)
{
    if (!lora || !x || !dy || layer >= lora->n_layers) return -1;
    const size_t stride = scale_lora_layer_stride(lora);
    double *ga = (double *)calloc(stride, sizeof(double));
    double *gb = (double *)calloc(stride, sizeof(double));
    if (!ga || !gb) { free(ga); free(gb); return -2; }
    int rc = scale_lora_backward_accum(lora, layer, x, dy, dx, ga, gb, n_vec);
    if (rc == 0) {
        if (dA) for (size_t i = 0; i < stride; i++) dA[i] = (float)ga[i];
        if (dB) for (size_t i = 0; i < stride; i++) dB[i] = (float)gb[i];
    }
    free(ga); free(gb);
    return rc;
}

int wubu_ball_lora_step(WuBuBallLora *lora, size_t layer,
                        const float *x, const float *dy,
                        size_t n_vec, double lr)
{
    if (!lora || !x || !dy || layer >= lora->n_layers || lr < 0.0) return -1;
    const size_t stride = scale_lora_layer_stride(lora);
    double *ga = (double *)calloc(stride, sizeof(double));
    double *gb = (double *)calloc(stride, sizeof(double));
    if (!ga || !gb) { free(ga); free(gb); return -2; }
    int rc = scale_lora_backward_accum(lora, layer, x, dy, NULL, ga, gb, n_vec);
    if (rc == 0) {
        float *A = lora->A + layer * stride;
        float *B = lora->B + layer * stride;
        for (size_t i = 0; i < stride; i++) {
            A[i] -= (float)(lr * ga[i]);
            B[i] -= (float)(lr * gb[i]);
        }
        lora->steps++;
    }
    free(ga); free(gb);
    return rc;
}

typedef struct {
    char     magic[8];
    uint64_t n_layers;
    uint64_t dim;
    uint64_t rank;
    double   alpha;
    uint64_t steps;
} ScaleLoraHeader;

int wubu_ball_lora_save(const WuBuBallLora *lora, const char *path)
{
    if (!lora || !path || !lora->A || !lora->B) return -1;
    FILE *fp = fopen(path, "wb");
    if (!fp) return -2;
    ScaleLoraHeader h;
    memset(&h, 0, sizeof(h));
    memcpy(h.magic, "WUBULORA", 8);
    h.n_layers = (uint64_t)lora->n_layers;
    h.dim = (uint64_t)lora->dim;
    h.rank = (uint64_t)lora->rank;
    h.alpha = lora->alpha;
    h.steps = lora->steps;
    size_t n = lora->n_layers * lora->rank * lora->dim;
    bool ok = fwrite(&h, sizeof(h), 1, fp) == 1 &&
              fwrite(lora->A, sizeof(float), n, fp) == n &&
              fwrite(lora->B, sizeof(float), n, fp) == n;
    int rc = fclose(fp);
    return (ok && rc == 0) ? 0 : -3;
}

int wubu_ball_lora_load(WuBuBallLora *lora, const char *path)
{
    if (!lora || !path) return -1;
    FILE *fp = fopen(path, "rb");
    if (!fp) return -2;
    ScaleLoraHeader h;
    if (fread(&h, sizeof(h), 1, fp) != 1 || memcmp(h.magic, "WUBULORA", 8) != 0) {
        fclose(fp);
        return -3;
    }
    if (h.n_layers == 0u || h.dim == 0u || h.rank == 0u ||
        h.n_layers > 1024u || h.dim > 100000u || h.rank > 100000u) {
        fclose(fp);
        return -4;
    }
    size_t n = (size_t)h.n_layers * (size_t)h.rank * (size_t)h.dim;
    if (n > (SIZE_MAX / sizeof(float)) / 2u) { fclose(fp); return -4; }
    WuBuBallLora tmp;
    memset(&tmp, 0, sizeof(tmp));
    tmp.A = (float *)malloc(n * sizeof(float));
    tmp.B = (float *)malloc(n * sizeof(float));
    if (!tmp.A || !tmp.B) { wubu_ball_lora_free(&tmp); fclose(fp); return -5; }
    bool ok = fread(tmp.A, sizeof(float), n, fp) == n &&
              fread(tmp.B, sizeof(float), n, fp) == n;
    fclose(fp);
    if (!ok) { wubu_ball_lora_free(&tmp); return -6; }
    tmp.n_layers = (size_t)h.n_layers;
    tmp.dim = (size_t)h.dim;
    tmp.rank = (size_t)h.rank;
    tmp.alpha = h.alpha;
    tmp.steps = h.steps;
    wubu_ball_lora_free(lora);
    *lora = tmp;
    return 0;
}
