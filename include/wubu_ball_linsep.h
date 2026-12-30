/*
 * wubu_ball_linsep.h -- Poincare-ball linear-separability recognizer.
 *
 * A cheap fixed nonlinear feature map followed by packed linear class
 * hyperplanes (the MNIST "second-derivative field -> low-frequency inverse
 * real FFT -> linear classifier" trick, lifted to the Poincare ball):
 *
 *   1. Map x in B_c^n to the origin tangent v = log_0^c(x) (WuBuMath).
 *   2. Build a curvature-aware second-derivative field gated by
 *      lambda_c(x) and Mobius-relative vectors to fixed interior landmarks.
 *   3. Project onto a fixed low-rank DCT-II basis (~32-64 coefficients).
 *   4. Score against packed class hyperplanes; final decision is argmin.
 *
 * The class hyperplanes/bias are stored as a compact printable-ASCII seed
 * string that expands at init through an unsigned 64-bit overflow-power
 * mixer (char^11 ... char^20, modulo 2^64) plus base64.
 */
#ifndef WUBU_BALL_LINSEP_H
#define WUBU_BALL_LINSEP_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define WUBU_BALL_LINSEP_MAX_FEATURES  64u
#define WUBU_BALL_LINSEP_MAX_LANDMARKS 8u
#define WUBU_BALL_LINSEP_MAX_SEED      1024u
#define WUBU_BALL_LINSEP_BOUNDARY_RATIO 0.79

typedef struct {
    size_t  dim;
    size_t  n_features;
    size_t  n_lin;
    size_t  n_quad;
    size_t  n_classes;
    size_t  n_landmarks;
    double  c;

    double *landmarks;   /* [n_landmarks * dim], interior shell radius^2 = 0.30/c */
    double *basis_lin;   /* [n_lin * dim], fixed DCT-II rows */
    double *basis_quad;  /* [n_quad * dim], fixed DCT-II rows */
    double *weights;     /* [n_classes * n_features], negated discriminants */
    double *bias;        /* [n_classes] */

    char    seed[WUBU_BALL_LINSEP_MAX_SEED];
} WuBuBallLinsep;

int  wubu_ball_linsep_init(WuBuBallLinsep *bl, size_t dim, double c,
                           size_t n_features, size_t n_classes,
                           const char *seed);
void wubu_ball_linsep_free(WuBuBallLinsep *bl);

/* Emit n_features coefficients for a point x in B_c^dim. */
int  wubu_ball_linsep_features(const WuBuBallLinsep *bl, const double *x,
                               double *feat_out);

/* Score all classes; returns class index with minimum score. */
int  wubu_ball_linsep_classify(const WuBuBallLinsep *bl, const double *x,
                               double *feat_out, double *scores_out);

/* Full router route: map a Euclidean point x into B_c via the bounded
 * exponential map at the origin, then classify it.  Callers that time the
 * router must time this entry point so the per-token exp-map cost is included
 * in the latency/energy they report. */
int  wubu_ball_linsep_route(const WuBuBallLinsep *bl, double c,
                            const double *x, double *feat_out,
                            double *scores_out);

/* Byte -> 4-class label used by the shell router (letters, digits,
 * punctuation, whitespace/other). */
uint8_t wubu_ball_linsep_byte_class(uint8_t b);

/* Pareto verdict: the candidate is only a win when it improves accuracy and
 * is no more expensive in per-token latency or resident table bytes. */
bool wubu_ball_linsep_pareto_win(double acc_candidate, double acc_baseline,
                                 double latency_ns_candidate,
                                 double latency_ns_baseline,
                                 size_t bytes_candidate,
                                 size_t bytes_baseline);

/* Fit packed class hyperplanes from labelled points (multi-class ridge). */
int  wubu_ball_linsep_fit(WuBuBallLinsep *bl, const double *points,
                          const int *labels, size_t n_samples, double ridge);

/* Serialize current hyperplanes into a printable-ASCII seed string. */
int  wubu_ball_linsep_pack_seed(const WuBuBallLinsep *bl, char *seed_out,
                                size_t seed_cap);

/* Expand a seed string into weights/bias (geometry must already be built). */
int  wubu_ball_linsep_unpack_seed(WuBuBallLinsep *bl, const char *seed);

#endif /* WUBU_BALL_LINSEP_H */
