/*
 * wubu_hpq.c -- staged geodesic k-means residual vector quantization on the
 * Poincare ball, with a CABAC-coded index stream.
 *
 * Port of WuBuMath/src/audio/wubu_hpq.c (GAP-E009) into the live Omni latent
 * path. Each stage quantizes the previous stage's residual: at every stage
 * the nearest codeword is chosen with an acosh geodesic distance and the
 * residual is projected back into the ball. The reconstructed vector is the
 * sum of the chosen codewords, projected into the ball.
 */
#include "wubu_hpq.h"
#include "wubu_cabac.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#define WUBU_HPQ_STREAM_MAGIC0 'W'
#define WUBU_HPQ_STREAM_MAGIC1 'H'
#define WUBU_HPQ_STREAM_MAGIC2 'P'
#define WUBU_HPQ_STREAM_MAGIC3 'Q'

double wubu_hpq_geodesic(const float *a, const float *b, int D, float c)
{
    if (!a || !b || D <= 0) return 0.0;
    double ab2 = 0.0, a2 = 0.0, b2 = 0.0;
    for (int d = 0; d < D; d++) {
        double va = (double)a[d], vb = (double)b[d];
        double df = va - vb;
        ab2 += df * df;
        a2 += va * va;
        b2 += vb * vb;
    }
    if (!(c > 1e-12f)) return sqrt(ab2);
    double den = (1.0 - (double)c * a2) * (1.0 - (double)c * b2);
    if (den < 1e-9) den = 1e-9;
    double v = 1.0 + 2.0 * (double)c * ab2 / den;
    if (!(v > 1.0)) v = 1.0;
    return acosh(v) / sqrt((double)c);
}

void wubu_hpq_project(float *v, int D, float cap)
{
    if (!v || D <= 0 || !(cap > 0.0f)) return;
    double n2 = 0.0;
    for (int d = 0; d < D; d++) n2 += (double)v[d] * (double)v[d];
    if (n2 > (double)cap * (double)cap) {
        double s = (double)cap / sqrt(n2);
        for (int d = 0; d < D; d++) v[d] = (float)((double)v[d] * s);
    }
}

static int hpq_valid(const WuBuHPQ *q)
{
    return q && q->L > 0 && q->K > 0 && q->D > 0 && q->codebooks != NULL;
}

int wubu_hpq_build(const float *pts, int n, int D, int L, int K,
                   float curvature, float cap_frac, int iters,
                   unsigned seed, WuBuHPQ *q)
{
    if (!pts || !q || n <= 0 || D <= 0 || L <= 0 || K <= 0) return -1;
    if (!(curvature > 1e-12f) || !(cap_frac > 0.0f)) return -1;
    if (iters < 0) iters = 0;

    memset(q, 0, sizeof(*q));
    q->L = L;
    q->K = K;
    q->D = D;
    q->c = curvature;
    q->cap = cap_frac / sqrtf(curvature);

    q->codebooks = (float *)calloc((size_t)L * (size_t)K * (size_t)D, sizeof(float));
    if (!q->codebooks) return -1;

    float *resid = (float *)malloc(sizeof(float) * (size_t)n * (size_t)D);
    int *assign = (int *)malloc(sizeof(int) * (size_t)n);
    double *sums = (double *)malloc(sizeof(double) * (size_t)K * (size_t)D);
    int *counts = (int *)malloc(sizeof(int) * (size_t)K);
    float *centroid = (float *)malloc(sizeof(float) * (size_t)D);
    if (!resid || !assign || !sums || !counts || !centroid) {
        free(resid); free(assign); free(sums); free(counts); free(centroid);
        wubu_hpq_free(q);
        return -1;
    }
    memcpy(resid, pts, sizeof(float) * (size_t)n * (size_t)D);
    for (int i = 0; i < n; i++)
        wubu_hpq_project(resid + (size_t)i * D, D, q->cap);

    for (int l = 0; l < L; l++) {
        float *cbl = q->codebooks + (size_t)l * (size_t)K * (size_t)D;
        for (int k = 0; k < K; k++) {
            int idx = (int)(((unsigned)seed + (unsigned)k * 7u + (unsigned)l * 13u) % (unsigned)n);
            memcpy(cbl + (size_t)k * D, resid + (size_t)idx * D, sizeof(float) * (size_t)D);
        }
        for (int it = 0; it < iters; it++) {
            memset(sums, 0, sizeof(double) * (size_t)K * (size_t)D);
            memset(counts, 0, sizeof(int) * (size_t)K);
            for (int i = 0; i < n; i++) {
                const float *r = resid + (size_t)i * D;
                double best = 1e300;
                int bk = 0;
                for (int k = 0; k < K; k++) {
                    double dd = wubu_hpq_geodesic(r, cbl + (size_t)k * D, D, q->c);
                    if (dd < best) { best = dd; bk = k; }
                }
                assign[i] = bk;
                counts[bk]++;
                for (int d = 0; d < D; d++)
                    sums[(size_t)bk * D + d] += (double)r[d];
            }
            for (int k = 0; k < K; k++) {
                if (counts[k] <= 0) continue;
                for (int d = 0; d < D; d++)
                    centroid[d] = (float)(sums[(size_t)k * D + d] / (double)counts[k]);
                wubu_hpq_project(centroid, D, q->cap);
                memcpy(cbl + (size_t)k * D, centroid, sizeof(float) * (size_t)D);
            }
        }
        for (int i = 0; i < n; i++) {
            float *r = resid + (size_t)i * D;
            double best = 1e300;
            int bk = 0;
            for (int k = 0; k < K; k++) {
                double dd = wubu_hpq_geodesic(r, cbl + (size_t)k * D, D, q->c);
                if (dd < best) { best = dd; bk = k; }
            }
            for (int d = 0; d < D; d++) r[d] -= cbl[(size_t)bk * D + d];
            wubu_hpq_project(r, D, q->cap);
        }
    }

    free(resid); free(assign); free(sums); free(counts); free(centroid);
    return 0;
}

void wubu_hpq_free(WuBuHPQ *q)
{
    if (!q) return;
    free(q->codebooks);
    q->codebooks = NULL;
    q->L = q->K = q->D = 0;
}

int wubu_hpq_encode(const WuBuHPQ *q, const float *x, int *codes)
{
    if (!hpq_valid(q) || !x || !codes) return -1;
    float *resid = (float *)malloc(sizeof(float) * (size_t)q->D);
    if (!resid) return -1;
    memcpy(resid, x, sizeof(float) * (size_t)q->D);
    wubu_hpq_project(resid, q->D, q->cap);
    for (int l = 0; l < q->L; l++) {
        const float *cbl = q->codebooks + (size_t)l * (size_t)q->K * (size_t)q->D;
        double best = 1e300;
        int bk = 0;
        for (int k = 0; k < q->K; k++) {
            double dd = wubu_hpq_geodesic(resid, cbl + (size_t)k * q->D, q->D, q->c);
            if (dd < best) { best = dd; bk = k; }
        }
        codes[l] = bk;
        const float *cb = cbl + (size_t)bk * q->D;
        for (int d = 0; d < q->D; d++) resid[d] -= cb[d];
        wubu_hpq_project(resid, q->D, q->cap);
    }
    free(resid);
    return 0;
}

void wubu_hpq_decode(const WuBuHPQ *q, const int *codes, float *out)
{
    if (!hpq_valid(q) || !codes || !out) return;
    memset(out, 0, sizeof(float) * (size_t)q->D);
    for (int l = 0; l < q->L; l++) {
        int k = codes[l];
        if (k < 0) k = 0;
        if (k >= q->K) k = q->K - 1;
        const float *cb = q->codebooks + ((size_t)l * (size_t)q->K + (size_t)k) * (size_t)q->D;
        for (int d = 0; d < q->D; d++) out[d] += cb[d];
    }
    wubu_hpq_project(out, q->D, q->cap);
}

double wubu_hpq_distortion(const WuBuHPQ *q, const float *pts, int n,
                           const int *codes, double *out_geodesic)
{
    if (!hpq_valid(q) || !pts || n <= 0) return 0.0;
    float *rec = (float *)malloc(sizeof(float) * (size_t)q->D);
    int *tmp = (int *)malloc(sizeof(int) * (size_t)q->L);
    if (!rec || !tmp) { free(rec); free(tmp); return 0.0; }
    double mse = 0.0, geo = 0.0;
    for (int i = 0; i < n; i++) {
        const float *x = pts + (size_t)i * (size_t)q->D;
        const int *c = codes ? codes + (size_t)i * (size_t)q->L : tmp;
        if (!codes) wubu_hpq_encode(q, x, tmp);
        wubu_hpq_decode(q, c, rec);
        double s = 0.0;
        for (int d = 0; d < q->D; d++) {
            double df = (double)x[d] - (double)rec[d];
            s += df * df;
        }
        mse += s / (double)q->D;
        geo += wubu_hpq_geodesic(x, rec, q->D, q->c);
    }
    if (out_geodesic) *out_geodesic = geo / (double)n;
    free(rec); free(tmp);
    return mse / (double)n;
}

int wubu_hpq_bits_per_vector(const WuBuHPQ *q)
{
    if (!q || q->L <= 0 || q->K <= 0) return 0;
    int bits = 0;
    unsigned k = (unsigned)q->K;
    while ((1u << bits) < k) bits++;
    return bits * q->L;
}

size_t wubu_hpq_stream_bound(const WuBuHPQ *q, int n)
{
    if (!q || n <= 0) return 0;
    size_t codebook = sizeof(float) * (size_t)q->L * (size_t)q->K * (size_t)q->D;
    /* Worst case per bin is under two bytes, each vector emits at most
     * L*(K+1) unary bins plus one flush word. */
    size_t payload = (size_t)n * (size_t)q->L * (size_t)(q->K + 1) * 2u + 16u;
    return WUBU_HPQ_STREAM_HEADER + codebook + payload;
}

int wubu_hpq_stream_encode(const WuBuHPQ *q, const float *pts, int n,
                           uint8_t *out, size_t cap, size_t *out_bytes)
{
    if (!hpq_valid(q) || !pts || n <= 0 || !out || !out_bytes) return -1;
    if (cap < WUBU_HPQ_STREAM_HEADER) return -1;
    size_t cb_floats = (size_t)q->L * (size_t)q->K * (size_t)q->D;
    size_t cb_bytes = cb_floats * sizeof(float);

    size_t off = 0u;
    out[off++] = WUBU_HPQ_STREAM_MAGIC0;
    out[off++] = WUBU_HPQ_STREAM_MAGIC1;
    out[off++] = WUBU_HPQ_STREAM_MAGIC2;
    out[off++] = WUBU_HPQ_STREAM_MAGIC3;
    int32_t i32;
    float f32;
    i32 = (int32_t)q->L; memcpy(out + off, &i32, 4u); off += 4u;
    i32 = (int32_t)q->K; memcpy(out + off, &i32, 4u); off += 4u;
    i32 = (int32_t)q->D; memcpy(out + off, &i32, 4u); off += 4u;
    f32 = q->c;          memcpy(out + off, &f32, 4u); off += 4u;
    f32 = q->cap;        memcpy(out + off, &f32, 4u); off += 4u;
    i32 = (int32_t)n;    memcpy(out + off, &i32, 4u); off += 4u;
    if (off != WUBU_HPQ_STREAM_HEADER) return -1;
    if (cap - off < cb_bytes) return -1;
    memcpy(out + off, q->codebooks, cb_bytes);
    off += cb_bytes;

    WuBuCabacEnc enc;
    wubu_cabac_enc_init(&enc, out + off, cap - off);
    int stage_bits = 0;
    while ((1u << stage_bits) < (unsigned)q->K) stage_bits++;
    if (stage_bits < 1) stage_bits = 1;
    int n_ctx = q->L * stage_bits;
    WuBuCabacContext *ctx = (WuBuCabacContext *)calloc((size_t)n_ctx, sizeof(WuBuCabacContext));
    int *codes = (int *)malloc(sizeof(int) * (size_t)q->L);
    if (!ctx || !codes) { free(ctx); free(codes); return -1; }
    wubu_cabac_ctx_init(ctx, n_ctx, 0);

    for (int i = 0; i < n; i++) {
        if (wubu_hpq_encode(q, pts + (size_t)i * (size_t)q->D, codes) != 0) {
            free(ctx); free(codes);
            return -1;
        }
        for (int l = 0; l < q->L; l++) {
            for (int b = stage_bits - 1; b >= 0; b--)
                wubu_cabac_enc_bin(&enc, &ctx[l * stage_bits + b],
                                   (codes[l] >> b) & 1);
        }
    }
    long nbytes = wubu_cabac_enc_finish(&enc);
    if (nbytes < 0) { free(ctx); free(codes); return -1; }
    off += (size_t)nbytes;
    free(ctx); free(codes);
    *out_bytes = off;
    return 0;
}

int wubu_hpq_stream_decode(const uint8_t *buf, size_t len, WuBuHPQ *q_out,
                           float *pts_out, size_t max_vecs, int *n_out)
{
    if (!buf || len < WUBU_HPQ_STREAM_HEADER || !q_out || !pts_out || !n_out)
        return -1;
    if (buf[0] != WUBU_HPQ_STREAM_MAGIC0 || buf[1] != WUBU_HPQ_STREAM_MAGIC1 ||
        buf[2] != WUBU_HPQ_STREAM_MAGIC2 || buf[3] != WUBU_HPQ_STREAM_MAGIC3)
        return -1;
    size_t off = 4u;
    int32_t L, K, D, n;
    float c, cap;
    memcpy(&L, buf + off, 4u); off += 4u;
    memcpy(&K, buf + off, 4u); off += 4u;
    memcpy(&D, buf + off, 4u); off += 4u;
    memcpy(&c, buf + off, 4u); off += 4u;
    memcpy(&cap, buf + off, 4u); off += 4u;
    memcpy(&n, buf + off, 4u); off += 4u;
    if (L <= 0 || K <= 0 || D <= 0 || n <= 0) return -1;
    if (L > WUBU_HPQ_MAX_STAGES || K > WUBU_HPQ_MAX_CODEWORDS ||
        D > WUBU_HPQ_MAX_DIM) return -1;
    if ((size_t)n > max_vecs) return -1;
    if (!(c > 1e-12f) || !(cap > 0.0f)) return -1;

    memset(q_out, 0, sizeof(*q_out));
    q_out->L = L;
    q_out->K = K;
    q_out->D = D;
    q_out->c = c;
    q_out->cap = cap;
    if ((size_t)L > SIZE_MAX / (size_t)K) { wubu_hpq_free(q_out); return -1; }
    size_t cb_lk = (size_t)L * (size_t)K;
    if (cb_lk > SIZE_MAX / (size_t)D) { wubu_hpq_free(q_out); return -1; }
    size_t cb_floats = cb_lk * (size_t)D;
    if (cb_floats > SIZE_MAX / sizeof(float)) { wubu_hpq_free(q_out); return -1; }
    size_t cb_bytes = cb_floats * sizeof(float);
    if (cb_bytes > len - off) { wubu_hpq_free(q_out); return -1; }
    q_out->codebooks = (float *)malloc(cb_bytes);
    if (!q_out->codebooks) return -1;
    memcpy(q_out->codebooks, buf + off, cb_bytes);
    off += cb_bytes;

    WuBuCabacDec dec;
    wubu_cabac_dec_init(&dec, buf + off, len - off);
    int stage_bits = 0;
    while ((1u << stage_bits) < (unsigned)K) stage_bits++;
    if (stage_bits < 1) stage_bits = 1;
    int n_ctx = L * stage_bits;
    WuBuCabacContext *ctx = (WuBuCabacContext *)calloc((size_t)n_ctx, sizeof(WuBuCabacContext));
    int *codes = (int *)malloc(sizeof(int) * (size_t)L);
    if (!ctx || !codes) { free(ctx); free(codes); wubu_hpq_free(q_out); return -1; }
    wubu_cabac_ctx_init(ctx, n_ctx, 0);
    for (int i = 0; i < n; i++) {
        for (int l = 0; l < L; l++) {
            int idx = 0;
            for (int b = stage_bits - 1; b >= 0; b--)
                idx = (idx << 1) | wubu_cabac_dec_bin(&dec, &ctx[l * stage_bits + b]);
            if (idx >= K) idx = K - 1;
            codes[l] = idx;
        }
        wubu_hpq_decode(q_out, codes, pts_out + (size_t)i * (size_t)D);
    }
    free(ctx); free(codes);
    *n_out = n;
    return 0;
}
