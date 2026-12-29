/*
 * test_mla_canvas.c -- End-to-end gates for:
 *   1. DeepSeek-style Multi-Head Latent Attention (MLA) compressed KV cache
 *      wired into the live WuBuModel (--mla-rank).
 *   2. Live 2D CanvasGPT page masked diffusion unmasking on WuBuModel logits.
 *
 * Gates:
 *   - MLA single-layer and multi-layer chained finite-difference gradients of
 *     wubu_mla_attn_backward verified to < 1e-6 relative error at non-trivial
 *     ball curvature (c != 0) and mla_rank > 0, plus a directional-derivative
 *     FD check and a curvature-sensitivity proof for the chained loss
 *   - MLA KV cache compression ratio >= 4x at mla_rank = d_model / 4
 *   - MLA checkpoint save/load parity (< 1e-6)
 *   - MLA 100-step training BPC drop (real optimizer steps)
 *   - 2D canvas diffusion monotone unmasking to 100%, finite logits, non-degenerate tokens
 */
#include "wubu_ball_attn.h"
#include "wubu_flex_infer.h"
#include "wubu_model.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg)                                                       \
    do {                                                                       \
        if (cond) {                                                            \
            g_pass++;                                                          \
        } else {                                                               \
            g_fail++;                                                          \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, msg);      \
        }                                                                      \
    } while (0)

#define CHECK_NEAR(actual, expected, tol, msg)                                 \
    do {                                                                       \
        double a_ = (actual);                                                  \
        double e_ = (expected);                                                \
        if (fabs(a_ - e_) <= tol) {                                            \
            g_pass++;                                                          \
        } else {                                                               \
            g_fail++;                                                          \
            fprintf(stderr, "FAIL %s:%d: %s (actual=%.12g expected=%.12g)\n",  \
                    __FILE__, __LINE__, msg, a_, e_);                          \
        }                                                                      \
    } while (0)

static uint64_t g_rng = 0x9e3779b97f4a7c15ULL;

static double rng_u01(void)
{
    g_rng = g_rng * 6364136223846793005ULL + 1442695040888963407ULL;
    return (double)((g_rng >> 11) & 0x1fffffULL) / 2097152.0;
}

static double rng_gauss(void)
{
    double a = rng_u01();
    double b = rng_u01();
    if (a < 1e-12) a = 1e-12;
    return sqrt(-2.0 * log(a)) * cos(6.283185307179586 * b);
}

/* ---------------- 1. MLA finite-difference gradient check ---------------- */

#define MLA_CHAIN_LAYERS 2u

typedef struct {
    double *w_dkv, *w_uk, *w_uv, *w_kr, *w_q, *w_o, *lb;
    double *d_dkv, *d_uk, *d_uv, *d_kr, *d_q, *d_o, *d_lb;
} MlaLayer;

static int mla_layer_alloc(MlaLayer *l, const WuBuMlaAttnCfg *cfg)
{
    const size_t D = cfg->d_model, R = cfg->mla_rank, r = cfg->rope_dim;
    const size_t H = cfg->n_heads;
    memset(l, 0, sizeof(*l));
    l->w_dkv = (double *)malloc(R * D * sizeof(double));
    l->w_uk  = (double *)malloc(D * R * sizeof(double));
    l->w_uv  = (double *)malloc(D * R * sizeof(double));
    l->w_kr  = (double *)malloc(r * D * sizeof(double));
    l->w_q   = (double *)malloc(D * D * sizeof(double));
    l->w_o   = (double *)malloc(D * D * sizeof(double));
    l->lb    = (double *)malloc(H * sizeof(double));
    l->d_dkv = (double *)calloc(R * D, sizeof(double));
    l->d_uk  = (double *)calloc(D * R, sizeof(double));
    l->d_uv  = (double *)calloc(D * R, sizeof(double));
    l->d_kr  = (double *)calloc(r * D, sizeof(double));
    l->d_q   = (double *)calloc(D * D, sizeof(double));
    l->d_o   = (double *)calloc(D * D, sizeof(double));
    l->d_lb  = (double *)calloc(H, sizeof(double));
    if (!l->w_dkv || !l->w_uk || !l->w_uv || !l->w_kr || !l->w_q || !l->w_o ||
        !l->lb || !l->d_dkv || !l->d_uk || !l->d_uv || !l->d_kr || !l->d_q ||
        !l->d_o || !l->d_lb) {
        return -1;
    }
    return 0;
}

static void mla_layer_free(MlaLayer *l)
{
    free(l->w_dkv); free(l->w_uk); free(l->w_uv); free(l->w_kr);
    free(l->w_q); free(l->w_o); free(l->lb);
    free(l->d_dkv); free(l->d_uk); free(l->d_uv); free(l->d_kr);
    free(l->d_q); free(l->d_o); free(l->d_lb);
    memset(l, 0, sizeof(*l));
}

static void mla_layer_zero_grads(MlaLayer *l, const WuBuMlaAttnCfg *cfg)
{
    const size_t D = cfg->d_model, R = cfg->mla_rank, r = cfg->rope_dim;
    const size_t H = cfg->n_heads;
    memset(l->d_dkv, 0, R * D * sizeof(double));
    memset(l->d_uk, 0, D * R * sizeof(double));
    memset(l->d_uv, 0, D * R * sizeof(double));
    memset(l->d_kr, 0, r * D * sizeof(double));
    memset(l->d_q, 0, D * D * sizeof(double));
    memset(l->d_o, 0, D * D * sizeof(double));
    memset(l->d_lb, 0, H * sizeof(double));
}

static void mla_layer_randomize(MlaLayer *l, const WuBuMlaAttnCfg *cfg)
{
    const size_t D = cfg->d_model, R = cfg->mla_rank, r = cfg->rope_dim;
    const size_t H = cfg->n_heads;
    for (size_t i = 0; i < R * D; i++) l->w_dkv[i] = rng_gauss() * 0.5;
    for (size_t i = 0; i < D * R; i++) {
        l->w_uk[i] = rng_gauss() * 0.5;
        l->w_uv[i] = rng_gauss() * 0.5;
    }
    for (size_t i = 0; i < r * D; i++) l->w_kr[i] = rng_gauss() * 0.5;
    for (size_t i = 0; i < D * D; i++) {
        l->w_q[i] = rng_gauss() * 0.5;
        l->w_o[i] = rng_gauss() * 0.5;
    }
    for (size_t i = 0; i < H; i++) l->lb[i] = rng_gauss() * 0.1;
}

static double mla_single_objective(const WuBuMlaAttnCfg *cfg, const double *x,
                                   MlaLayer *layer, const double *tgt, size_t T)
{
    const size_t D = cfg->d_model;
    double *out = (double *)malloc(T * D * sizeof(double));
    if (!out) return NAN;
    double s = 0.0;
    if (wubu_mla_attn_forward(cfg, x, layer->w_dkv, layer->w_uk, layer->w_uv,
                              layer->w_kr, layer->w_q, layer->w_o, layer->lb,
                              T, out, NULL) != 0) {
        free(out);
        return NAN;
    }
    for (size_t i = 0; i < T * D; i++) s += out[i] * tgt[i];
    free(out);
    return s;
}

static double mla_single_layer_fd_error(const WuBuMlaAttnCfg *cfg, double *x,
                                        MlaLayer *layer, const double *tgt,
                                        size_t T, double eps)
{
    const size_t D = cfg->d_model, R = cfg->mla_rank, r = cfg->rope_dim;
    const size_t H = cfg->n_heads;
    double *out = (double *)malloc(T * D * sizeof(double));
    double *dx = (double *)calloc(T * D, sizeof(double));
    WuBuBallAttnCache *cache = NULL;
    if (!out || !dx) { free(out); free(dx); return INFINITY; }
    int ok = (wubu_mla_attn_forward(cfg, x, layer->w_dkv, layer->w_uk,
                                    layer->w_uv, layer->w_kr, layer->w_q,
                                    layer->w_o, layer->lb, T, out,
                                    &cache) == 0 && cache != NULL);
    if (ok) {
        mla_layer_zero_grads(layer, cfg);
        wubu_mla_attn_backward(cfg, cache, layer->w_dkv, layer->w_uk,
                               layer->w_uv, layer->w_kr, layer->w_q,
                               layer->w_o, tgt, T, dx, layer->d_dkv,
                               layer->d_uk, layer->d_uv, layer->d_kr,
                               layer->d_q, layer->d_o, layer->d_lb);
    }
    double maxrel = 0.0;
    if (ok) {
#define MLA_SINGLE_FD_CHECK(arr, darr, n)                                      \
        do {                                                                   \
            for (size_t ii = 0; ii < (n); ii++) {                              \
                double orig = (arr)[ii];                                       \
                (arr)[ii] = orig + 2.0 * eps;                                  \
                double f2p = mla_single_objective(cfg, x, layer, tgt, T);      \
                (arr)[ii] = orig + eps;                                        \
                double fp = mla_single_objective(cfg, x, layer, tgt, T);       \
                (arr)[ii] = orig - eps;                                        \
                double fm = mla_single_objective(cfg, x, layer, tgt, T);       \
                (arr)[ii] = orig - 2.0 * eps;                                  \
                double f2m = mla_single_objective(cfg, x, layer, tgt, T);      \
                (arr)[ii] = orig;                                              \
                double fd = (-f2p + 8.0 * fp - 8.0 * fm + f2m) / (12.0 * eps); \
                double rel = fabs(fd - (darr)[ii]) /                           \
                             (fabs(fd) + fabs((darr)[ii]) + 1e-12);            \
                if (rel > maxrel) maxrel = rel;                                \
            }                                                                  \
        } while (0)
        MLA_SINGLE_FD_CHECK(layer->w_dkv, layer->d_dkv, R * D);
        MLA_SINGLE_FD_CHECK(layer->w_uk,  layer->d_uk,  D * R);
        MLA_SINGLE_FD_CHECK(layer->w_uv,  layer->d_uv,  D * R);
        MLA_SINGLE_FD_CHECK(layer->w_kr,  layer->d_kr,  r * D);
        MLA_SINGLE_FD_CHECK(layer->w_q,   layer->d_q,   D * D);
        MLA_SINGLE_FD_CHECK(layer->w_o,   layer->d_o,   D * D);
        MLA_SINGLE_FD_CHECK(layer->lb,    layer->d_lb,  H);
        MLA_SINGLE_FD_CHECK(x, dx, T * D);
#undef MLA_SINGLE_FD_CHECK
    }
    if (cache) wubu_ball_attn_cache_free(cache);
    free(out);
    free(dx);
    return ok ? maxrel : INFINITY;
}

static double mla_chain_objective(const WuBuMlaAttnCfg *cfg, const double *x,
                                  MlaLayer *layers, size_t n_layers,
                                  const double *tgt, size_t T)
{
    const size_t D = cfg->d_model;
    double *a = (double *)malloc(T * D * sizeof(double));
    double *b = (double *)malloc(T * D * sizeof(double));
    if (!a || !b) { free(a); free(b); return NAN; }
    const double *in = x;
    for (size_t l = 0; l < n_layers; l++) {
        double *out = (l & 1u) ? b : a;
        if (wubu_mla_attn_forward(cfg, in, layers[l].w_dkv, layers[l].w_uk,
                                  layers[l].w_uv, layers[l].w_kr,
                                  layers[l].w_q, layers[l].w_o, layers[l].lb,
                                  T, out, NULL) != 0) {
            free(a);
            free(b);
            return NAN;
        }
        in = out;
    }
    double s = 0.0;
    for (size_t i = 0; i < T * D; i++) s += in[i] * tgt[i];
    free(a);
    free(b);
    return s;
}

static int mla_chain_backward(const WuBuMlaAttnCfg *cfg, const double *x,
                              MlaLayer *layers, size_t n_layers,
                              const double *tgt, size_t T, double *dx_out)
{
    const size_t D = cfg->d_model;
    double *buf[2] = {(double *)malloc(T * D * sizeof(double)),
                      (double *)malloc(T * D * sizeof(double))};
    WuBuBallAttnCache **caches =
        (WuBuBallAttnCache **)calloc(n_layers, sizeof(WuBuBallAttnCache *));
    double *dcur = (double *)malloc(T * D * sizeof(double));
    if (!buf[0] || !buf[1] || !caches || !dcur) {
        free(buf[0]); free(buf[1]); free(caches); free(dcur);
        return -1;
    }
    int ok = 1;
    const double *in = x;
    for (size_t l = 0; l < n_layers && ok; l++) {
        double *out = buf[l & 1u];
        if (wubu_mla_attn_forward(cfg, in, layers[l].w_dkv, layers[l].w_uk,
                                  layers[l].w_uv, layers[l].w_kr,
                                  layers[l].w_q, layers[l].w_o, layers[l].lb,
                                  T, out, &caches[l]) != 0 || !caches[l]) {
            ok = 0;
        }
        in = out;
    }
    if (ok) {
        memcpy(dcur, tgt, T * D * sizeof(double));
        for (size_t l = n_layers; l-- > 0;) {
            double *dx_in = (double *)calloc(T * D, sizeof(double));
            if (!dx_in) { ok = 0; break; }
            wubu_mla_attn_backward(cfg, caches[l], layers[l].w_dkv,
                                   layers[l].w_uk, layers[l].w_uv,
                                   layers[l].w_kr, layers[l].w_q, layers[l].w_o,
                                   dcur, T, dx_in, layers[l].d_dkv,
                                   layers[l].d_uk, layers[l].d_uv,
                                   layers[l].d_kr, layers[l].d_q, layers[l].d_o,
                                   layers[l].d_lb);
            free(dcur);
            dcur = dx_in;
        }
    }
    if (ok) memcpy(dx_out, dcur, T * D * sizeof(double));
    for (size_t l = 0; l < n_layers; l++) {
        if (caches[l]) wubu_ball_attn_cache_free(caches[l]);
    }
    free(buf[0]); free(buf[1]); free(caches); free(dcur);
    return ok ? 0 : -1;
}

/* Fourth-order central-difference check over every MLA parameter and input. */
static double mla_chain_fd_error(const WuBuMlaAttnCfg *cfg, double *x,
                                 MlaLayer *layers, size_t n_layers,
                                 const double *tgt, size_t T, double eps)
{
    const size_t D = cfg->d_model, R = cfg->mla_rank, r = cfg->rope_dim;
    const size_t H = cfg->n_heads;
    double *dx = (double *)calloc(T * D, sizeof(double));
    if (!dx) return INFINITY;
    for (size_t l = 0; l < n_layers; l++) mla_layer_zero_grads(&layers[l], cfg);
    if (mla_chain_backward(cfg, x, layers, n_layers, tgt, T, dx) != 0) {
        free(dx);
        return INFINITY;
    }
    double maxrel = 0.0;
#define MLA_FD_CHECK(arr, darr, n)                                             \
    do {                                                                       \
        for (size_t ii = 0; ii < (n); ii++) {                                  \
            double orig = (arr)[ii];                                           \
            (arr)[ii] = orig + 2.0 * eps;                                      \
            double f2p = mla_chain_objective(cfg, x, layers, n_layers, tgt, T);\
            (arr)[ii] = orig + eps;                                            \
            double fp = mla_chain_objective(cfg, x, layers, n_layers, tgt, T); \
            (arr)[ii] = orig - eps;                                            \
            double fm = mla_chain_objective(cfg, x, layers, n_layers, tgt, T); \
            (arr)[ii] = orig - 2.0 * eps;                                      \
            double f2m = mla_chain_objective(cfg, x, layers, n_layers, tgt, T);\
            (arr)[ii] = orig;                                                  \
            double fd = (-f2p + 8.0 * fp - 8.0 * fm + f2m) / (12.0 * eps);     \
            double rel = fabs(fd - (darr)[ii]) /                               \
                         (fabs(fd) + fabs((darr)[ii]) + 1e-12);                \
            if (rel > maxrel) maxrel = rel;                                    \
        }                                                                      \
    } while (0)
    for (size_t l = 0; l < n_layers; l++) {
        MLA_FD_CHECK(layers[l].w_dkv, layers[l].d_dkv, R * D);
        MLA_FD_CHECK(layers[l].w_uk,  layers[l].d_uk,  D * R);
        MLA_FD_CHECK(layers[l].w_uv,  layers[l].d_uv,  D * R);
        MLA_FD_CHECK(layers[l].w_kr,  layers[l].d_kr,  r * D);
        MLA_FD_CHECK(layers[l].w_q,   layers[l].d_q,   D * D);
        MLA_FD_CHECK(layers[l].w_o,   layers[l].d_o,   D * D);
        MLA_FD_CHECK(layers[l].lb,    layers[l].d_lb,  H);
    }
    MLA_FD_CHECK(x, dx, T * D);
#undef MLA_FD_CHECK
    free(dx);
    return maxrel;
}

/* Deterministic direction for a directional-derivative check that averages
 * out per-element FD cancellation noise. */
static double mla_dir_value(size_t idx)
{
    return sin((double)(idx + 1u) * 1.6180339887498949) * 0.5;
}

static void mla_apply_direction(const WuBuMlaAttnCfg *cfg, MlaLayer *layers,
                                size_t n_layers, double *x, size_t T,
                                double scale)
{
    const size_t D = cfg->d_model, R = cfg->mla_rank, r = cfg->rope_dim;
    const size_t H = cfg->n_heads;
    for (size_t l = 0; l < n_layers; l++) {
        const size_t base = l * 100000u;
        for (size_t k = 0; k < R * D; k++) layers[l].w_dkv[k] += scale * mla_dir_value(base + k);
        for (size_t k = 0; k < D * R; k++) layers[l].w_uk[k] += scale * mla_dir_value(base + 10000u + k);
        for (size_t k = 0; k < D * R; k++) layers[l].w_uv[k] += scale * mla_dir_value(base + 20000u + k);
        for (size_t k = 0; k < r * D; k++) layers[l].w_kr[k] += scale * mla_dir_value(base + 30000u + k);
        for (size_t k = 0; k < D * D; k++) layers[l].w_q[k] += scale * mla_dir_value(base + 40000u + k);
        for (size_t k = 0; k < D * D; k++) layers[l].w_o[k] += scale * mla_dir_value(base + 50000u + k);
        for (size_t k = 0; k < H; k++) layers[l].lb[k] += scale * mla_dir_value(base + 60000u + k);
    }
    for (size_t k = 0; k < T * D; k++) x[k] += scale * mla_dir_value(70000u + k);
}

static double mla_directional_fd_error(const WuBuMlaAttnCfg *cfg, double *x,
                                       MlaLayer *layers, size_t n_layers,
                                       const double *tgt, size_t T, double eps)
{
    const size_t D = cfg->d_model, R = cfg->mla_rank, r = cfg->rope_dim;
    const size_t H = cfg->n_heads;
    double *dx = (double *)calloc(T * D, sizeof(double));
    if (!dx) return INFINITY;
    for (size_t l = 0; l < n_layers; l++) mla_layer_zero_grads(&layers[l], cfg);
    if (mla_chain_backward(cfg, x, layers, n_layers, tgt, T, dx) != 0) {
        free(dx);
        return INFINITY;
    }
    double an = 0.0;
    for (size_t l = 0; l < n_layers; l++) {
        const size_t base = l * 100000u;
        for (size_t k = 0; k < R * D; k++) an += layers[l].d_dkv[k] * mla_dir_value(base + k);
        for (size_t k = 0; k < D * R; k++) an += layers[l].d_uk[k] * mla_dir_value(base + 10000u + k);
        for (size_t k = 0; k < D * R; k++) an += layers[l].d_uv[k] * mla_dir_value(base + 20000u + k);
        for (size_t k = 0; k < r * D; k++) an += layers[l].d_kr[k] * mla_dir_value(base + 30000u + k);
        for (size_t k = 0; k < D * D; k++) an += layers[l].d_q[k] * mla_dir_value(base + 40000u + k);
        for (size_t k = 0; k < D * D; k++) an += layers[l].d_o[k] * mla_dir_value(base + 50000u + k);
        for (size_t k = 0; k < H; k++) an += layers[l].d_lb[k] * mla_dir_value(base + 60000u + k);
    }
    for (size_t k = 0; k < T * D; k++) an += dx[k] * mla_dir_value(70000u + k);
    mla_apply_direction(cfg, layers, n_layers, x, T, 2.0 * eps);
    double f2p = mla_chain_objective(cfg, x, layers, n_layers, tgt, T);
    mla_apply_direction(cfg, layers, n_layers, x, T, -eps);
    double fp = mla_chain_objective(cfg, x, layers, n_layers, tgt, T);
    mla_apply_direction(cfg, layers, n_layers, x, T, -2.0 * eps);
    double fm = mla_chain_objective(cfg, x, layers, n_layers, tgt, T);
    mla_apply_direction(cfg, layers, n_layers, x, T, -eps);
    double f2m = mla_chain_objective(cfg, x, layers, n_layers, tgt, T);
    mla_apply_direction(cfg, layers, n_layers, x, T, 2.0 * eps);
    double fd = (-f2p + 8.0 * fp - 8.0 * fm + f2m) / (12.0 * eps);
    free(dx);
    return fabs(fd - an) / (fabs(fd) + fabs(an) + 1e-12);
}

/* L2 norm of all analytic gradients for the chained MLA loss. */
static double mla_chain_grad_norm(const WuBuMlaAttnCfg *cfg, const double *x,
                                  MlaLayer *layers, size_t n_layers,
                                  const double *tgt, size_t T)
{
    const size_t D = cfg->d_model, R = cfg->mla_rank, r = cfg->rope_dim;
    const size_t H = cfg->n_heads;
    double *dx = (double *)calloc(T * D, sizeof(double));
    if (!dx) return NAN;
    for (size_t l = 0; l < n_layers; l++) mla_layer_zero_grads(&layers[l], cfg);
    if (mla_chain_backward(cfg, x, layers, n_layers, tgt, T, dx) != 0) {
        free(dx);
        return NAN;
    }
    double sum = 0.0;
    for (size_t l = 0; l < n_layers; l++) {
        for (size_t k = 0; k < R * D; k++) sum += layers[l].d_dkv[k] * layers[l].d_dkv[k];
        for (size_t k = 0; k < D * R; k++) sum += layers[l].d_uk[k] * layers[l].d_uk[k];
        for (size_t k = 0; k < D * R; k++) sum += layers[l].d_uv[k] * layers[l].d_uv[k];
        for (size_t k = 0; k < r * D; k++) sum += layers[l].d_kr[k] * layers[l].d_kr[k];
        for (size_t k = 0; k < D * D; k++) sum += layers[l].d_q[k] * layers[l].d_q[k];
        for (size_t k = 0; k < D * D; k++) sum += layers[l].d_o[k] * layers[l].d_o[k];
        for (size_t k = 0; k < H; k++) sum += layers[l].d_lb[k] * layers[l].d_lb[k];
    }
    for (size_t k = 0; k < T * D; k++) sum += dx[k] * dx[k];
    free(dx);
    return sqrt(sum);
}

static int check_mla_gradients(void)
{
    WuBuMlaAttnCfg cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.n_heads = 4u;
    cfg.d_head = 4u;
    cfg.d_model = 16u;
    cfg.mla_rank = 4u;
    cfg.rope_dim = 2u;
    cfg.causal = 1;
    cfg.tangent_beta = 0.5;   /* non-trivial ball curvature c != 0 */
    cfg.rope_base = 10000.0;

    const size_t T = 5u, D = cfg.d_model;
    const size_t n_layers = MLA_CHAIN_LAYERS;

    double *x = (double *)malloc(T * D * sizeof(double));
    double *tgt = (double *)malloc(T * D * sizeof(double));
    MlaLayer layers[MLA_CHAIN_LAYERS];
    memset(layers, 0, sizeof(layers));
    int alloc_ok = (x && tgt);
    for (size_t l = 0; l < n_layers && alloc_ok; l++) {
        if (mla_layer_alloc(&layers[l], &cfg) != 0) alloc_ok = 0;
    }
    CHECK(alloc_ok, "MLA gradient check allocations");
    if (!alloc_ok) {
        free(x);
        free(tgt);
        for (size_t l = 0; l < n_layers; l++) mla_layer_free(&layers[l]);
        return -1;
    }

    for (size_t i = 0; i < T * D; i++) {
        x[i] = rng_gauss() * 0.5;
        tgt[i] = rng_gauss() * 0.5;
    }
    for (size_t l = 0; l < n_layers; l++) mla_layer_randomize(&layers[l], &cfg);

    const double eps = 1e-3;
    double single_maxrel =
        mla_single_layer_fd_error(&cfg, x, &layers[0], tgt, T, eps);
    double chain_maxrel =
        mla_chain_fd_error(&cfg, x, layers, n_layers, tgt, T, eps);
    printf("[mla_canvas] MLA single-layer FD max relative error = %.3e "
           "(gate < 1e-6)\n", single_maxrel);
    printf("[mla_canvas] MLA %zu-layer chained FD max relative error = %.3e "
           "(gate < 1e-6, tangent_beta=%.2f, mla_rank=%u)\n",
           n_layers, chain_maxrel, cfg.tangent_beta, cfg.mla_rank);
    CHECK(isfinite(single_maxrel) && single_maxrel < 1e-6,
          "MLA single-layer FD gradient relative error < 1e-6");
    CHECK(isfinite(chain_maxrel) && chain_maxrel < 1e-6,
          "MLA multi-layer chained FD gradient relative error < 1e-6");

    double ratio = wubu_mla_attn_kv_compression_ratio(&cfg);
    printf("[mla_canvas] MLA KV compression ratio at R=4/D=16: %.3fx\n", ratio);
    CHECK(ratio >= 4.0, "MLA KV compression ratio >= 4x");

    double dir_maxrel =
        mla_directional_fd_error(&cfg, x, layers, n_layers, tgt, T, 1e-4);
    printf("[mla_canvas] MLA %zu-layer chained directional FD relative error = "
           "%.3e (gate < 1e-6)\n", n_layers, dir_maxrel);
    CHECK(isfinite(dir_maxrel) && dir_maxrel < 1e-6,
          "MLA multi-layer chained directional FD relative error < 1e-6");

    double norm_curved = mla_chain_grad_norm(&cfg, x, layers, n_layers, tgt, T);
    WuBuMlaAttnCfg flat = cfg;
    flat.tangent_beta = 0.0;
    double norm_flat = mla_chain_grad_norm(&flat, x, layers, n_layers, tgt, T);
    double curv_rel = fabs(norm_curved - norm_flat) / (norm_flat + 1e-12);
    printf("[mla_canvas] MLA chain curvature sensitivity: |g(c=%.2f)|=%.6f "
           "|g(c=0)|=%.6f rel=%.3e\n", cfg.tangent_beta, norm_curved,
           norm_flat, curv_rel);
    CHECK(isfinite(norm_curved) && isfinite(norm_flat) && curv_rel > 1e-4,
          "MLA chain gradient depends on non-trivial ball curvature (c != 0)");

    for (size_t l = 0; l < n_layers; l++) mla_layer_free(&layers[l]);
    free(x);
    free(tgt);
    return 0;
}

/* ---------------- 2. Model-level MLA gates ---------------- */

static WuBuConfig make_mla_cfg(uint32_t mla_rank)
{
    WuBuConfig cfg = wubu_preset(WUBU_SCALE_TINY);
    cfg.mla_rank = mla_rank;
    cfg.mla_rope_dim = 0u;
    cfg.attn_window = 16u;
    cfg.ctx_len = 32u;
    cfg.n_layers = 2u;
    return cfg;
}

static int check_mla_kv_ratio_model(void)
{
    WuBuConfig cfg = make_mla_cfg(16u);
    WuBuModel m;
    if (wubu_init(&m, &cfg, 123ULL) != 0) {
        CHECK(0, "MLA model init for KV ratio");
        return -1;
    }
    double ratio = wubu_model_mla_kv_ratio(&m.cfg);
    size_t elems = wubu_model_mla_kv_elements(&m.cfg, 32u);
    size_t full  = (size_t)m.cfg.n_layers * 32u * 2u * (size_t)m.cfg.d_model;
    double full_over = (double)full / (double)(elems ? elems : 1u);
    printf("[mla_canvas] model MLA rank=%u rope=%u elems(T=32)=%zu ratio=%.3fx full/compressed=%.3fx\n",
           m.cfg.mla_rank, m.cfg.mla_rope_dim, elems, ratio, full_over);
    CHECK(ratio >= 4.0 && full_over >= 4.0, "model MLA KV ratio >= 4x at mla_rank = d_model/4");
    wubu_free(&m);
    return 0;
}

static int check_mla_checkpoint_parity(void)
{
    WuBuConfig cfg = make_mla_cfg(16u);
    WuBuModel m;
    if (wubu_init(&m, &cfg, 321ULL) != 0) {
        CHECK(0, "MLA model init for checkpoint parity");
        return -1;
    }
    uint8_t seq[16];
    for (size_t i = 0; i < sizeof(seq); i++) seq[i] = (uint8_t)('A' + (i % 7u));
    float la[256], lb[256];
    memset(la, 0, sizeof(la));
    memset(lb, 0, sizeof(lb));
    int ok_a = (wubu_seq_logits(&m, seq, sizeof(seq), 2u, la) == 0);
    const char *path = "/tmp/test_mla_canvas_ckpt.wubu";
    int save_ok = (wubu_save(&m, path, false) == 0);
    WuBuModel m2;
    memset(&m2, 0, sizeof(m2));
    int load_ok = (wubu_load(&m2, path) == 0);
    remove(path);
    CHECK(ok_a && save_ok && load_ok, "MLA checkpoint save/load roundtrip");
    double maxdiff = 1e30;
    if (save_ok && load_ok) {
        CHECK(m2.cfg.mla_rank == m.cfg.mla_rank &&
              m2.cfg.mla_rope_dim == m.cfg.mla_rope_dim,
              "MLA KV metadata persisted (rank/rope_dim)");
        int ok_b = (wubu_seq_logits(&m2, seq, sizeof(seq), 2u, lb) == 0);
        CHECK(ok_b, "MLA checkpoint logits call");
        maxdiff = 0.0;
        for (size_t i = 0; i < 256u; i++) {
            double d = fabs((double)la[i] - (double)lb[i]);
            if (d > maxdiff) maxdiff = d;
        }
        printf("[mla_canvas] MLA checkpoint logits max|diff| = %.3e (gate < 1e-6)\n", maxdiff);
        CHECK(maxdiff < 1e-6, "MLA checkpoint logits parity < 1e-6");
        wubu_free(&m2);
    }
    wubu_free(&m);
    return 0;
}

static int check_mla_training_bpc_drop(void)
{
    WuBuConfig cfg = make_mla_cfg(16u);
    WuBuModel m;
    if (wubu_init(&m, &cfg, 777ULL) != 0) {
        CHECK(0, "MLA model init for 100-step training");
        return -1;
    }
    static const char pattern[] = "wubu latent ball canvas diffusion cache.\n";
    const size_t plen = sizeof(pattern) - 1u;
    const size_t n = 2048u;
    uint8_t *corpus = (uint8_t *)malloc(n);
    CHECK(corpus != NULL, "MLA training corpus alloc");
    if (!corpus) { wubu_free(&m); return -1; }
    for (size_t i = 0; i < n; i++) corpus[i] = (uint8_t)pattern[i % plen];

    WuBuEvalStats before;
    memset(&before, 0, sizeof(before));
    int eb = wubu_eval_bytes(&m, corpus, 512u, 1, &before);
    CHECK(eb == 0 && isfinite(before.bpc), "MLA pre-training eval BPC finite");

    WuBuTrainConfig tc;
    memset(&tc, 0, sizeof(tc));
    tc.steps = 100;
    tc.batch_size = 2;
    tc.num_workers = 1;
    tc.lr_max = 5e-3;
    tc.lr_min = 5e-4;
    tc.warmup_steps = 5;
    tc.grad_clip = 1.0;
    tc.hclip_riem = 2.0;
    tc.eval_every = 1000;
    tc.eval_batches = 1;
    tc.seed = 42ULL;
    WuBuTrainStats ts;
    memset(&ts, 0, sizeof(ts));
    int tr = wubu_train(&m, corpus, n, corpus, 512u, &tc, &ts);
    CHECK(tr == 0 && ts.steps_done == 100u, "MLA 100-step training completed");

    WuBuEvalStats after;
    memset(&after, 0, sizeof(after));
    int ea = wubu_eval_bytes(&m, corpus, 512u, 1, &after);
    CHECK(ea == 0 && isfinite(after.bpc), "MLA post-training eval BPC finite");
    printf("[mla_canvas] MLA 100-step BPC: %.4f -> %.4f (drop %.4f)\n",
           before.bpc, after.bpc, before.bpc - after.bpc);
    CHECK(after.bpc < before.bpc, "MLA 100-step training BPC drop");

    free(corpus);
    wubu_free(&m);
    return 0;
}

/* ---------------- 3. Live 2D CanvasGPT masked diffusion ---------------- */

typedef struct {
    const WuBuModel *m;
    uint32_t rows;
    uint32_t cols;
    uint32_t loops;
    uint32_t vocab;
    uint32_t mask_token;
    int saw_nonfinite;
    int callbacks;
} CanvasLiveCtx;

static void canvas_live_logits_cb(const uint32_t *grid, uint32_t n_pos,
                                  uint32_t step, uint32_t steps, void *vctx,
                                  float *logits_out)
{
    (void)step; (void)steps;
    CanvasLiveCtx *cc = (CanvasLiveCtx *)vctx;
    if (!cc || !grid || !logits_out) return;
    cc->callbacks++;
    const uint32_t rows = cc->rows, cols = cc->cols;
    size_t cap = (size_t)rows * ((size_t)cols + 1u) + 2u;
    uint8_t *seq = (uint8_t *)malloc(cap);
    if (!seq) {
        cc->saw_nonfinite = 1;
        return;
    }
    for (uint32_t pos = 0; pos < n_pos; pos++) {
        uint32_t r = pos / cols, c = pos % cols;
        size_t n = 0u;
        for (uint32_t rr = 0; rr < r; rr++) {
            for (uint32_t cx = 0; cx < cols; cx++) {
                uint32_t tok = grid[rr * cols + cx];
                seq[n++] = (uint8_t)((tok == cc->mask_token) ? (uint32_t)'?' : tok);
            }
            seq[n++] = (uint8_t)'\n';
        }
        for (uint32_t cx = 0; cx < c; cx++) {
            uint32_t tok = grid[r * cols + cx];
            seq[n++] = (uint8_t)((tok == cc->mask_token) ? (uint32_t)'?' : tok);
        }
        if (n == 0u) seq[n++] = (uint8_t)'\n';
        float *row = logits_out + (size_t)pos * (size_t)cc->vocab;
        if (wubu_seq_logits(cc->m, seq, n, cc->loops, row) != 0) {
            cc->saw_nonfinite = 1;
            memset(row, 0, (size_t)cc->vocab * sizeof(float));
        }
        for (uint32_t v = 0; v < cc->vocab; v++) {
            if (!isfinite(row[v])) cc->saw_nonfinite = 1;
        }
    }
    free(seq);
}

static int check_canvas_diffusion(void)
{
    WuBuConfig cfg = make_mla_cfg(16u);
    WuBuModel m;
    if (wubu_init(&m, &cfg, 999ULL) != 0) {
        CHECK(0, "Canvas diffusion model init");
        return -1;
    }
    const uint32_t rows = 4u, cols = 4u, n_cells = rows * cols;
    const uint32_t vocab = m.cfg.vocab_size;
    const uint32_t mask_tok = vocab - 1u;
    uint32_t initial[16], out[16];
    for (uint32_t i = 0; i < n_cells; i++) initial[i] = mask_tok;

    WuBuDiffusionConfig dc;
    memset(&dc, 0, sizeof(dc));
    dc.vocab = vocab;
    dc.steps = 4u;
    dc.mask_token = mask_tok;
    dc.unmask_fraction = 1.0f / 4.0f;
    dc.min_unmask = 1u;
    dc.temperature = 1.0f;
    dc.confidence_mode = 0u;
    dc.rows = rows;
    dc.cols = cols;

    CanvasLiveCtx cc;
    memset(&cc, 0, sizeof(cc));
    cc.m = &m;
    cc.rows = rows;
    cc.cols = cols;
    cc.loops = 2u;
    cc.vocab = vocab;
    cc.mask_token = mask_tok;

    WuBuFlexRng rng;
    wubu_flex_rng_seed(&rng, 12345ULL);
    WuBuDiffusionStats st;
    memset(&st, 0, sizeof(st));
    int rc = wubu_canvas_diffusion_unmask(&dc, initial, canvas_live_logits_cb,
                                          &cc, &rng, out, &st);
    CHECK(rc == 0, "canvas diffusion unmask rc==0");
    CHECK(cc.callbacks == 4, "canvas diffusion called live model logits each step");
    CHECK(!cc.saw_nonfinite, "canvas diffusion logits finite");
    CHECK(st.initial_masked == n_cells, "canvas diffusion all cells initially masked");
    CHECK(st.remaining_masked == 0u, "canvas diffusion reached 100% unmasked");
    CHECK(st.unmasked_total == n_cells, "canvas diffusion unmasked total == page cells");
    CHECK(st.history_len == 4u, "canvas diffusion recorded 4 steps");

    int monotone = 1;
    uint32_t prev_rem = n_cells;
    for (uint32_t h = 0; h < st.history_len; h++) {
        if (st.step_unmasked[h] == 0u) monotone = 0;
        if (st.step_remaining[h] >= prev_rem) monotone = 0;
        if (st.step_masked[h] > prev_rem) monotone = 0;
        prev_rem = st.step_remaining[h];
    }
    CHECK(monotone, "canvas diffusion unmasked count monotone to 100%");

    int distinct = 0;
    int seen[256];
    memset(seen, 0, sizeof(seen));
    for (uint32_t i = 0; i < n_cells; i++) {
        CHECK(out[i] < vocab && out[i] != mask_tok, "canvas diffusion token valid & not mask");
        if (out[i] < 256u && !seen[out[i]]) { seen[out[i]] = 1; distinct++; }
    }
    CHECK(distinct >= 2, "canvas diffusion produced non-degenerate tokens");

    double mean_bn2 = wubu_canvas_page_mean_ball_norm2(rows, cols,
                                                       wubu_layer_curvature(&m, 0));
    printf("[mla_canvas] canvas diffusion steps=%u remaining=%u distinct=%d ball_norm2_mean=%.6f\n",
           st.steps_used, st.remaining_masked, distinct, mean_bn2);
    CHECK(mean_bn2 > 0.0 && mean_bn2 < 1.0, "canvas page nested inside the Poincare ball");

    wubu_free(&m);
    return 0;
}

int main(void)
{
    printf("=== test_mla_canvas ===\n");
    check_mla_gradients();
    check_mla_kv_ratio_model();
    check_mla_checkpoint_parity();
    check_mla_training_bpc_drop();
    check_canvas_diffusion();
    printf("[mla_canvas] %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
