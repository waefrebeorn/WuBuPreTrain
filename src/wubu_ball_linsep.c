/*
 * wubu_ball_linsep.c -- fixed nonlinear Poincare-ball feature map + packed
 * linear class hyperplanes (MNIST second-derivative / low-frequency trick).
 *
 * See include/wubu_ball_linsep.h for the recipe.
 */
#include "wubu_ball_linsep.h"
#include "wubu_space.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define WUBU_BALL_LINSEP_PI 3.14159265358979323846

static uint64_t overflow_power_u64(uint64_t base, int exponent)
{
    uint64_t acc = 1u;
    for (int i = 0; i < exponent; ++i) {
        acc *= base; /* unsigned overflow is modulo 2^64 (well-defined C11) */
    }
    return acc;
}

static uint8_t seed_mask_byte(size_t index)
{
    static const char key[] = "WuBuBallLinsepSeed!";
    const size_t key_len = sizeof(key) - 1u;
    unsigned char base = (unsigned char)key[index % key_len];
    uint64_t mixed = overflow_power_u64((uint64_t)base, 11 + (int)(index % 10u));
    return (uint8_t)((mixed >> 24) ^ (mixed >> 56));
}

static const char b64_alphabet[] =
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

static int b64_encode(const unsigned char *in, size_t in_len,
                      char *out, size_t out_cap)
{
    size_t out_len = ((in_len + 2u) / 3u) * 4u;
    if (out_len + 1u > out_cap) return -1;
    size_t o = 0u;
    for (size_t i = 0u; i < in_len; i += 3u) {
        uint32_t v = (uint32_t)in[i] << 16;
        if (i + 1u < in_len) v |= (uint32_t)in[i + 1u] << 8;
        if (i + 2u < in_len) v |= (uint32_t)in[i + 2u];
        out[o++] = b64_alphabet[(v >> 18) & 63u];
        out[o++] = b64_alphabet[(v >> 12) & 63u];
        out[o++] = (i + 1u < in_len) ? b64_alphabet[(v >> 6) & 63u] : '=';
        out[o++] = (i + 2u < in_len) ? b64_alphabet[v & 63u] : '=';
    }
    out[o] = '\0';
    return (int)o;
}

static int b64_value(char ch)
{
    if (ch >= 'A' && ch <= 'Z') return ch - 'A';
    if (ch >= 'a' && ch <= 'z') return ch - 'a' + 26;
    if (ch >= '0' && ch <= '9') return ch - '0' + 52;
    if (ch == '+') return 62;
    if (ch == '/') return 63;
    return -1;
}

static int b64_decode(const char *in, unsigned char *out, size_t out_cap,
                      size_t *out_len)
{
    size_t in_len = strlen(in);
    if (in_len == 0u || (in_len % 4u) != 0u) return -1;
    size_t produced = 0u;
    for (size_t i = 0u; i < in_len; i += 4u) {
        int a = b64_value(in[i]);
        int b = b64_value(in[i + 1u]);
        if (a < 0 || b < 0) return -1;
        int c = (in[i + 2u] == '=') ? 0 : b64_value(in[i + 2u]);
        int d = (in[i + 3u] == '=') ? 0 : b64_value(in[i + 3u]);
        if (c < 0 || d < 0) return -1;
        uint32_t v = ((uint32_t)a << 18) | ((uint32_t)b << 12) |
                     ((uint32_t)c << 6) | (uint32_t)d;
        if (produced < out_cap) out[produced++] = (unsigned char)((v >> 16) & 0xFFu);
        if (in[i + 2u] != '=') {
            if (produced < out_cap) out[produced++] = (unsigned char)((v >> 8) & 0xFFu);
        }
        if (in[i + 3u] != '=') {
            if (produced < out_cap) out[produced++] = (unsigned char)(v & 0xFFu);
        }
    }
    *out_len = produced;
    return 0;
}

static void clamp_inside_ball(double c, double *x, size_t d)
{
    double nsq = wubu_vec_norm_sq(x, d);
    double max_nsq = WUBU_BALL_LINSEP_BOUNDARY_RATIO / c;
    if (nsq > max_nsq && nsq > 0.0) {
        double scale = sqrt(max_nsq / nsq);
        for (size_t i = 0u; i < d; ++i) x[i] *= scale;
    }
}

static void build_dct2_basis(double *basis, size_t rows, size_t dim)
{
    for (size_t k = 0u; k < rows; ++k) {
        double alpha = (k == 0u) ? sqrt(1.0 / (double)dim)
                                 : sqrt(2.0 / (double)dim);
        double *row = basis + k * dim;
        for (size_t i = 0u; i < dim; ++i) {
            row[i] = alpha * cos(WUBU_BALL_LINSEP_PI * (double)k *
                                 ((double)i + 0.5) / (double)dim);
        }
    }
}

static void build_landmarks(double *landmarks, size_t count, size_t dim, double c)
{
    const double target_r2 = 0.30 / c;
    const double target_r = sqrt(target_r2);
    for (size_t j = 0u; j < count; ++j) {
        double *row = landmarks + j * dim;
        double nsq = 0.0;
        for (size_t i = 0u; i < dim; ++i) {
            double angle = (double)(j + 1u) * 1.6180339887498949 +
                           (double)(i + 1u) * 0.7548776662466927 +
                           (double)((j + 1u) * (i + 1u)) * 0.123456789;
            row[i] = sin(angle);
            nsq += row[i] * row[i];
        }
        double scale = (nsq > 1e-12) ? target_r / sqrt(nsq) : 0.0;
        for (size_t i = 0u; i < dim; ++i) row[i] *= scale;
    }
}

int wubu_ball_linsep_init(WuBuBallLinsep *bl, size_t dim, double c,
                          size_t n_features, size_t n_classes,
                          const char *seed)
{
    if (!bl || dim == 0u || !(c > 0.0) || n_classes == 0u) return -1;
    memset(bl, 0, sizeof(*bl));

    size_t max_features = 2u * dim;
    if (max_features > WUBU_BALL_LINSEP_MAX_FEATURES) {
        max_features = WUBU_BALL_LINSEP_MAX_FEATURES;
    }
    if (n_features == 0u) n_features = max_features;
    if (n_features > max_features) n_features = max_features;
    if (n_features < 2u) return -1;

    bl->dim = dim;
    bl->c = c;
    bl->n_features = n_features;
    bl->n_lin = n_features / 2u;
    bl->n_quad = n_features - bl->n_lin;
    bl->n_classes = n_classes;
    bl->n_landmarks = (dim < WUBU_BALL_LINSEP_MAX_LANDMARKS)
                          ? dim
                          : WUBU_BALL_LINSEP_MAX_LANDMARKS;
    if (bl->n_landmarks == 0u) bl->n_landmarks = 1u;

    bl->landmarks = (double *)calloc(bl->n_landmarks * dim, sizeof(double));
    bl->basis_lin = (double *)calloc(bl->n_lin * dim, sizeof(double));
    bl->basis_quad = (double *)calloc(bl->n_quad * dim, sizeof(double));
    bl->weights = (double *)calloc(n_classes * n_features, sizeof(double));
    bl->bias = (double *)calloc(n_classes, sizeof(double));
    if (!bl->landmarks || !bl->basis_lin || !bl->basis_quad ||
        !bl->weights || !bl->bias) {
        wubu_ball_linsep_free(bl);
        return -1;
    }

    build_landmarks(bl->landmarks, bl->n_landmarks, dim, c);
    build_dct2_basis(bl->basis_lin, bl->n_lin, dim);
    build_dct2_basis(bl->basis_quad, bl->n_quad, dim);

    if (seed && seed[0] != '\0') {
        if (wubu_ball_linsep_unpack_seed(bl, seed) != 0) {
            wubu_ball_linsep_free(bl);
            return -1;
        }
    }
    return 0;
}

void wubu_ball_linsep_free(WuBuBallLinsep *bl)
{
    if (!bl) return;
    free(bl->landmarks);
    free(bl->basis_lin);
    free(bl->basis_quad);
    free(bl->weights);
    free(bl->bias);
    memset(bl, 0, sizeof(*bl));
}

int wubu_ball_linsep_features(const WuBuBallLinsep *bl, const double *x,
                              double *feat_out)
{
    if (!bl || !x || !feat_out || bl->dim == 0u || bl->n_features == 0u) {
        return -1;
    }
    const size_t d = bl->dim;
    double *work = (double *)malloc(4u * d * sizeof(double));
    if (!work) return -1;
    double *xc = work;
    double *v = work + d;
    double *d2 = work + 2u * d;
    double *rj = work + 3u * d;

    memcpy(xc, x, d * sizeof(double));
    clamp_inside_ball(bl->c, xc, d);

    wubu_log_map_zero(bl->c, xc, v, d);
    double lambda = wubu_conformal_factor(bl->c, xc, d);

    /* Curvature-gated second-derivative field of the origin tangent. */
    for (size_t i = 0u; i < d; ++i) {
        d2[i] = lambda * v[i] * v[i];
    }

    /* Mobius-relative vectors to fixed interior landmarks, gated by lambda_c. */
    double inv_j = 1.0 / (double)bl->n_landmarks;
    for (size_t j = 0u; j < bl->n_landmarks; ++j) {
        const double *landmark = bl->landmarks + j * d;
        wubu_log_map_x(bl->c, landmark, xc, rj, d);
        for (size_t i = 0u; i < d; ++i) {
            d2[i] += lambda * inv_j * rj[i] * rj[i];
        }
    }

    for (size_t k = 0u; k < bl->n_lin; ++k) {
        feat_out[k] = wubu_vec_dot(bl->basis_lin + k * d, v, d);
    }
    for (size_t k = 0u; k < bl->n_quad; ++k) {
        feat_out[bl->n_lin + k] =
            wubu_vec_dot(bl->basis_quad + k * d, d2, d);
    }
    free(work);

    for (size_t k = 0u; k < bl->n_features; ++k) {
        if (!isfinite(feat_out[k])) return -1;
    }
    return 0;
}

int wubu_ball_linsep_classify(const WuBuBallLinsep *bl, const double *x,
                              double *feat_out, double *scores_out)
{
    if (!bl || !x || bl->n_classes == 0u ||
        bl->n_features > WUBU_BALL_LINSEP_MAX_FEATURES) {
        return -1;
    }
    double feat[WUBU_BALL_LINSEP_MAX_FEATURES];
    if (wubu_ball_linsep_features(bl, x, feat) != 0) return -1;
    if (feat_out) {
        memcpy(feat_out, feat, bl->n_features * sizeof(double));
    }

    int best_class = 0;
    double best_score = INFINITY;
    for (size_t c = 0u; c < bl->n_classes; ++c) {
        double score = bl->bias[c];
        const double *w = bl->weights + c * bl->n_features;
        for (size_t k = 0u; k < bl->n_features; ++k) {
            score += w[k] * feat[k];
        }
        if (scores_out) scores_out[c] = score;
        if (score < best_score) {
            best_score = score;
            best_class = (int)c;
        }
    }
    return best_class;
}

int wubu_ball_linsep_route(const WuBuBallLinsep *bl, double c,
                           const double *x, double *feat_out,
                           double *scores_out)
{
    if (!bl || !x || bl->dim == 0u) return -1;
    if (!(c > 0.0) || !isfinite(c)) c = 1.0;
    double *ball = (double *)malloc(bl->dim * sizeof(double));
    if (!ball) return -1;
    wubu_exp_map_zero_bounded(c, x, ball, bl->dim);
    int pred = wubu_ball_linsep_classify(bl, ball, feat_out, scores_out);
    free(ball);
    return pred;
}

uint8_t wubu_ball_linsep_byte_class(uint8_t b)
{
    if ((b >= 'a' && b <= 'z') || (b >= 'A' && b <= 'Z')) return 0u;
    if (b >= '0' && b <= '9') return 1u;
    if (b == ' ' || b == '\t' || b == '\n' || b == '\r') return 3u;
    if (b >= 33u && b <= 126u) return 2u;
    return 3u;
}

bool wubu_ball_linsep_pareto_win(double acc_candidate, double acc_baseline,
                                 double latency_ns_candidate,
                                 double latency_ns_baseline,
                                 size_t bytes_candidate,
                                 size_t bytes_baseline)
{
    if (!isfinite(acc_candidate) || !isfinite(acc_baseline) ||
        !isfinite(latency_ns_candidate) || !isfinite(latency_ns_baseline)) {
        return false;
    }
    if (!(acc_candidate > acc_baseline)) return false;
    if (latency_ns_candidate > latency_ns_baseline) return false;
    if (bytes_candidate > bytes_baseline) return false;
    return true;
}

/* class hyperplanes: score_c(f) = ||mu_c||^2 - 2 mu_c . f  (argmin = nearest centroid) */
int wubu_ball_linsep_fit(WuBuBallLinsep *bl, const double *points,
                         const int *labels, size_t n_samples, double ridge)
{
    if (!bl || !points || !labels || n_samples == 0u || ridge < 0.0) return -1;
    const size_t d = bl->dim;
    const size_t K = bl->n_features;
    const size_t C = bl->n_classes;

    double *means = (double *)calloc(C * K, sizeof(double));
    size_t *counts = (size_t *)calloc(C, sizeof(size_t));
    double *feat = (double *)malloc(K * sizeof(double));
    if (!means || !counts || !feat) {
        free(means);
        free(counts);
        free(feat);
        return -1;
    }

    for (size_t s = 0u; s < n_samples; ++s) {
        if (labels[s] < 0 || (size_t)labels[s] >= C) {
            free(means);
            free(counts);
            free(feat);
            return -1;
        }
        if (wubu_ball_linsep_features(bl, points + s * d, feat) != 0) {
            free(means);
            free(counts);
            free(feat);
            return -1;
        }
        size_t c = (size_t)labels[s];
        double *mu = means + c * K;
        for (size_t k = 0u; k < K; ++k) mu[k] += feat[k];
        counts[c]++;
    }

    for (size_t c = 0u; c < C; ++c) {
        if (counts[c] == 0u) {
            free(means);
            free(counts);
            free(feat);
            return -1;
        }
        double *mu = means + c * K;
        double inv = 1.0 / (double)counts[c];
        for (size_t k = 0u; k < K; ++k) mu[k] *= inv;
    }

    if (ridge > 0.0) {
        double *global = (double *)calloc(K, sizeof(double));
        if (!global) {
            free(means);
            free(counts);
            free(feat);
            return -1;
        }
        for (size_t c = 0u; c < C; ++c) {
            const double *mu = means + c * K;
            for (size_t k = 0u; k < K; ++k) global[k] += mu[k];
        }
        for (size_t k = 0u; k < K; ++k) global[k] /= (double)C;
        double alpha = ridge / (1.0 + ridge);
        for (size_t c = 0u; c < C; ++c) {
            double *mu = means + c * K;
            for (size_t k = 0u; k < K; ++k) {
                mu[k] = (1.0 - alpha) * mu[k] + alpha * global[k];
            }
        }
        free(global);
    }

    for (size_t c = 0u; c < C; ++c) {
        const double *mu = means + c * K;
        double norm2 = 0.0;
        for (size_t k = 0u; k < K; ++k) norm2 += mu[k] * mu[k];
        bl->bias[c] = norm2;
        double *w = bl->weights + c * K;
        for (size_t k = 0u; k < K; ++k) w[k] = -2.0 * mu[k];
    }

    free(means);
    free(counts);
    free(feat);
    return 0;
}

static void quantize_weights(const WuBuBallLinsep *bl, float *scale_out,
                             int16_t *q_out)
{
    const size_t K = bl->n_features;
    const size_t C = bl->n_classes;
    double max_abs = 0.0;
    for (size_t c = 0u; c < C; ++c) {
        double b = fabs(bl->bias[c]);
        if (b > max_abs) max_abs = b;
        for (size_t k = 0u; k < K; ++k) {
            double v = fabs(bl->weights[c * K + k]);
            if (v > max_abs) max_abs = v;
        }
    }
    if (max_abs < 1e-12) max_abs = 1.0;
    *scale_out = (float)max_abs;
    double inv_step = 32767.0 / max_abs;
    size_t idx = 0u;
    for (size_t c = 0u; c < C; ++c) {
        for (size_t k = 0u; k < K; ++k) {
            long q = lround(bl->weights[c * K + k] * inv_step);
            if (q > 32767) q = 32767;
            if (q < -32767) q = -32767;
            q_out[idx++] = (int16_t)q;
        }
        long qb = lround(bl->bias[c] * inv_step);
        if (qb > 32767) qb = 32767;
        if (qb < -32767) qb = -32767;
        q_out[idx++] = (int16_t)qb;
    }
}

int wubu_ball_linsep_pack_seed(const WuBuBallLinsep *bl, char *seed_out,
                               size_t seed_cap)
{
    if (!bl || !seed_out || seed_cap < 8u) return -1;
    size_t total = bl->n_classes * (bl->n_features + 1u);
    size_t raw_len = 4u + 2u * total;
    unsigned char *raw = (unsigned char *)malloc(raw_len);
    int16_t *q = (int16_t *)malloc(total * sizeof(int16_t));
    if (!raw || !q) {
        free(raw);
        free(q);
        return -1;
    }
    float scale = 1.0f;
    quantize_weights(bl, &scale, q);
    memcpy(raw, &scale, sizeof(scale));
    for (size_t i = 0u; i < total; ++i) {
        uint16_t u = (uint16_t)q[i];
        raw[4u + 2u * i] = (unsigned char)(u & 0xFFu);
        raw[4u + 2u * i + 1u] = (unsigned char)((u >> 8) & 0xFFu);
    }
    for (size_t i = 0u; i < raw_len; ++i) {
        raw[i] ^= seed_mask_byte(i);
    }
    int len = b64_encode(raw, raw_len, seed_out, seed_cap);
    free(raw);
    free(q);
    return len;
}

int wubu_ball_linsep_unpack_seed(WuBuBallLinsep *bl, const char *seed)
{
    if (!bl || !seed || bl->n_classes == 0u || bl->n_features == 0u) return -1;
    size_t total = bl->n_classes * (bl->n_features + 1u);
    size_t raw_len = 4u + 2u * total;
    size_t cap = ((raw_len * 4u) / 3u) + 16u;
    unsigned char *raw = (unsigned char *)malloc(cap);
    if (!raw) return -1;
    size_t decoded = 0u;
    if (b64_decode(seed, raw, cap, &decoded) != 0 || decoded != raw_len) {
        free(raw);
        return -1;
    }
    for (size_t i = 0u; i < raw_len; ++i) {
        raw[i] ^= seed_mask_byte(i);
    }
    float scale = 1.0f;
    memcpy(&scale, raw, sizeof(scale));
    double step = (double)scale / 32767.0;
    const size_t K = bl->n_features;
    const size_t C = bl->n_classes;
    size_t idx = 0u;
    for (size_t c = 0u; c < C; ++c) {
        for (size_t k = 0u; k < K; ++k) {
            uint16_t u = (uint16_t)raw[4u + 2u * idx] |
                         (uint16_t)((uint16_t)raw[4u + 2u * idx + 1u] << 8);
            bl->weights[c * K + k] = (double)(int16_t)u * step;
            idx++;
        }
        uint16_t u = (uint16_t)raw[4u + 2u * idx] |
                     (uint16_t)((uint16_t)raw[4u + 2u * idx + 1u] << 8);
        bl->bias[c] = (double)(int16_t)u * step;
        idx++;
    }
    free(raw);

    size_t seed_len = strlen(seed);
    if (seed_len >= WUBU_BALL_LINSEP_MAX_SEED) seed_len = WUBU_BALL_LINSEP_MAX_SEED - 1u;
    memcpy(bl->seed, seed, seed_len);
    bl->seed[seed_len] = '\0';
    return 0;
}
