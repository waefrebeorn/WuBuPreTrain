/* wubu_hpq.h -- staged geodesic residual vector quantization on the ball.
 *
 * Port of WuBuMath/src/audio/wubu_hpq.c into the live Omni latent path.
 * A latent x is stored as L codeword indices (log2(K)*L bits instead of
 * 32*D bits). Every stage quantizes the previous stage's residual with an
 * acosh geodesic distance on the Poincare ball and projects the residual back
 * into the ball. CABAC (wubu_cabac.h) codes the index stream.
 */
#ifndef WUBU_HPQ_H
#define WUBU_HPQ_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int L;            /* stages                                       */
    int K;            /* codewords per stage                          */
    int D;            /* latent dimension                             */
    float c;          /* Poincare curvature                           */
    float cap;        /* ball projection radius cap (absolute)        */
    float *codebooks; /* [L, K, D]                                    */
} WuBuHPQ;

/* Hard bounds enforced on anything read from an untrusted stream header.
 * They match the CUDA kernel's stack budget (WUBU_HPQ_KERNEL_MAX_D) and keep
 * the codebook size (L*K*D) and context table (L*ceil(log2 K)) bounded. */
#define WUBU_HPQ_MAX_STAGES     64
#define WUBU_HPQ_MAX_CODEWORDS  4096
#define WUBU_HPQ_MAX_DIM        256
/* Serialized stream header: 4-byte magic + L,K,D,c,cap,n (6 x 4 bytes). */
#define WUBU_HPQ_STREAM_HEADER  28u

/* Build the staged codebook from n points (n*D floats).
 * curvature is the Poincare c (> 0); cap_frac is the ball radius cap as a
 * fraction of 1/sqrt(c) (e.g. 0.999); iters is the k-means refinement count. */
int wubu_hpq_build(const float *pts, int n, int D, int L, int K,
                   float curvature, float cap_frac, int iters,
                   unsigned seed, WuBuHPQ *q);
void wubu_hpq_free(WuBuHPQ *q);

/* acosh geodesic distance on the Poincare ball of curvature c. */
double wubu_hpq_geodesic(const float *a, const float *b, int D, float c);

/* Project a vector into the ball of radius cap. */
void wubu_hpq_project(float *v, int D, float cap);

/* Encode one vector to L codeword indices and decode L indices back. */
int  wubu_hpq_encode(const WuBuHPQ *q, const float *x, int *codes);
void wubu_hpq_decode(const WuBuHPQ *q, const int *codes, float *out);

/* Mean squared error and (optional) mean geodesic reconstruction distance.
 * codes may be NULL, in which case encoding happens internally. */
double wubu_hpq_distortion(const WuBuHPQ *q, const float *pts, int n,
                           const int *codes, double *out_geodesic);

/* Nominal bits per vector: L * ceil(log2(K)). */
int wubu_hpq_bits_per_vector(const WuBuHPQ *q);

/* Serialized stream: header + codebooks + CABAC-coded stage indices. */
size_t wubu_hpq_stream_bound(const WuBuHPQ *q, int n);
int wubu_hpq_stream_encode(const WuBuHPQ *q, const float *pts, int n,
                           uint8_t *out, size_t cap, size_t *out_bytes);
int wubu_hpq_stream_decode(const uint8_t *buf, size_t len, WuBuHPQ *q_out,
                           float *pts_out, size_t max_vecs, int *n_out);

#ifdef __cplusplus
}
#endif
#endif
