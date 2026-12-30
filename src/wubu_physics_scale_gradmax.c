/*
 * wubu_physics_scale_gradmax.c -- GradMax input-direction estimation.
 */
#include "wubu_physics_scale_internal.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

#define WUBU_SCALE_EPS 1e-12

/* =====================================================================
 * GradMax input-direction estimation
 * ===================================================================== */

double *scale_embedding_cov(const WuBuModel *m)
{
    const size_t V = (size_t)m->cfg.vocab_size;
    const size_t D = (size_t)m->cfg.d_model;
    double *cov = (double *)calloc(D * D, sizeof(double));
    if (!cov) return NULL;
    const float *emb = m->params + m->off_emb;
    for (size_t v = 0; v < V; v++) {
        const float *e = emb + v * D;
        for (size_t i = 0; i < D; i++) {
            double ei = (double)e[i];
            for (size_t j = 0; j < D; j++) cov[i * D + j] += ei * (double)e[j];
        }
    }
    double inv = (V > 0u) ? 1.0 / (double)V : 0.0;
    for (size_t i = 0; i < D * D; i++) cov[i] *= inv;
    return cov;
}

int scale_top_eigenvector(const double *cov, size_t D, double *v)
{
    if (!cov || !v || D == 0u) return -1;
    double norm = 0.0;
    for (size_t i = 0; i < D; i++) {
        v[i] = sin((double)(i + 1u) * 0.731) + 0.25 * cos((double)i * 0.417);
        norm += v[i] * v[i];
    }
    norm = sqrt(norm);
    if (norm < WUBU_SCALE_EPS) return -1;
    for (size_t i = 0; i < D; i++) v[i] /= norm;
    double *w = (double *)calloc(D, sizeof(double));
    if (!w) return -1;
    for (int it = 0; it < 12; it++) {
        for (size_t i = 0; i < D; i++) {
            double s = 0.0;
            for (size_t j = 0; j < D; j++) s += cov[i * D + j] * v[j];
            w[i] = s;
        }
        double nrm = 0.0;
        for (size_t i = 0; i < D; i++) nrm += w[i] * w[i];
        nrm = sqrt(nrm);
        if (nrm < WUBU_SCALE_EPS) break;
        for (size_t i = 0; i < D; i++) v[i] = w[i] / nrm;
    }
    free(w);
    return 0;
}

void scale_gradmax_rows(float *out, size_t n_rows, size_t D,
                               const double *dir, double entry_rms, uint64_t seed)
{
    double mag = entry_rms * sqrt((double)D);
    uint64_t st = seed ? seed : 0x51ed270b1234567ULL;
    for (size_t r = 0; r < n_rows; r++) {
        double sign = (r & 1u) ? -1.0 : 1.0;
        for (size_t i = 0; i < D; i++) {
            double jitter = 0.02 * entry_rms * scale_urand(&st);
            out[r * D + i] = (float)(sign * mag * dir[i] + jitter);
        }
    }
}
