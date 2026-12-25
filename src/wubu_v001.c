#include "wubu_v001.h"
#include "wubu_plato_key.h"
#include "wubu_tiling.h"
#include "wubu_hive.h"
#include "wubu_opt.h"
#include "wubu_space.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif

/* All manifold & loop hyperparameters live in WuBuV001Config (zero hardcoded manifold #defines). */

/* ---------------- Deterministic PRNG (xorshift64*) ---------------- */
static uint64_t rng_next(uint64_t *s)
{
    uint64_t x = *s;
    if (x == 0) x = 0x9E3779B97F4A7C15ULL;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *s = x;
    return x * 0x2545F4914F6CDD1DULL;
}

static double rng_uniform(uint64_t *s)
{
    return (double)(rng_next(s) >> 11) * (1.0 / 9007199254740992.0);
}

static double rng_normal(uint64_t *s)
{
    double u1 = rng_uniform(s);
    double u2 = rng_uniform(s);
    if (u1 < 1e-12) u1 = 1e-12;
    return sqrt(-2.0 * log(u1)) * cos(WUBU_2PI * u2);
}

static double now_sec(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static uint64_t fnv1a_update(uint64_t h, const void *data, size_t len)
{
    const uint8_t *p = (const uint8_t *)data;
    for (size_t i = 0; i < len; i++) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static inline double softplus_d(double x)
{
    if (x > 25.0) return x;
    if (x < -25.0) return exp(x);
    return log1p(exp(x));
}

static inline double sigmoid_d(double x)
{
    if (x >= 0.0) {
        double e = exp(-x);
        return 1.0 / (1.0 + e);
    } else {
        double e = exp(x);
        return e / (1.0 + e);
    }
}

static inline double effective_c_min_base(const WuBuV001Config *cfg)
{
    return (cfg && cfg->c_min_base > 0.0f) ? (double)cfg->c_min_base : 0.05;
}

static inline double effective_c_min_ratio(const WuBuV001Config *cfg)
{
    return (cfg && cfg->c_min_ratio > 0.0f) ? (double)cfg->c_min_ratio : WUBU_PHI;
}

static inline double layer_curvature_floor(const WuBuV001Config *cfg, uint32_t layer)
{
    return effective_c_min_base(cfg) * pow(effective_c_min_ratio(cfg), (double)layer);
}

static inline double curvature_from_alpha_layer(const WuBuV001Config *cfg, double alpha, uint32_t layer)
{
    return softplus_d(alpha) + layer_curvature_floor(cfg, layer);
}

static inline double alpha_from_curvature_layer(const WuBuV001Config *cfg, double c, uint32_t layer)
{
    double y = c - layer_curvature_floor(cfg, layer);
    if (y < 1e-6) y = 1e-6;
    if (y > 25.0) return y;
    return log(expm1(y));
}

/* ---------------- Looped Atomic Schedule (parameter-free) ---------------- */
static inline uint32_t effective_loops(const WuBuV001Config *cfg)
{
    uint32_t k = cfg->n_loops;
    if (k == 0u) k = 1u;
    if (k > WUBU_V001_MAX_LOOPS) k = WUBU_V001_MAX_LOOPS;
    return k;
}

static uint32_t sample_active_loops(const WuBuV001Model *m, bool stoch, uint64_t step_seed)
{
    uint32_t max_k = effective_loops(&m->cfg);
    if (!stoch || max_k <= 1u) return max_k;
    uint64_t s = step_seed;
    return 1u + (uint32_t)(rng_next(&s) % (uint64_t)max_k);
}

static size_t build_loop_schedule(uint32_t L, uint32_t K,
                                  uint32_t *phys_layer, uint8_t *do_inject,
                                  size_t *prelude_slot, size_t *mid_step)
{
    if (L < 1u) L = 1u;
    if (L > WUBU_V001_MAX_LAYERS) L = WUBU_V001_MAX_LAYERS;
    if (K < 1u) K = 1u;
    if (K > WUBU_V001_MAX_LOOPS) K = WUBU_V001_MAX_LOOPS;

    if (K <= 1u) {
        size_t S = L;
        for (uint32_t s = 0; s < L; s++) {
            phys_layer[s] = s;
            do_inject[s]  = 0u;
        }
        *prelude_slot = 0u;
        *mid_step     = (size_t)(L - 1u);
        return S;
    }

    if (L >= 3u) {
        /* Prelude layer 0, K passes over core layers 1..L-2, coda layer L-1. */
        size_t S = (size_t)K * (size_t)(L - 2u) + 2u;
        phys_layer[0] = 0u;
        do_inject[0]  = 0u;
        size_t pos = 1u;
        for (uint32_t k = 0; k < K; k++) {
            for (uint32_t l = 1u; l <= L - 2u; l++) {
                phys_layer[pos] = l;
                do_inject[pos]  = (k >= 1u && l == 1u) ? 1u : 0u;
                pos++;
            }
        }
        phys_layer[pos] = L - 1u;
        do_inject[pos]  = 0u;
        *prelude_slot   = 1u;
        *mid_step       = 1u + (size_t)(K / 2u) * (size_t)(L - 2u) - 1u;
        return S;
    }

    /* L <= 2: K passes over all layers 0..L-1. */
    size_t S = (size_t)K * (size_t)L;
    for (uint32_t k = 0; k < K; k++) {
        for (uint32_t l = 0; l < L; l++) {
            size_t pos = (size_t)k * (size_t)L + (size_t)l;
            phys_layer[pos] = l;
            do_inject[pos]  = (k >= 1u && l == 0u) ? 1u : 0u;
        }
    }
    *prelude_slot = 0u;
    *mid_step     = (size_t)(K / 2u) * (size_t)L - 1u;
    return S;
}

/* Parameter-free unit RMSNorm (no learnable scale) used for loop injection. */
static void rmsnorm_unit_fwd(const float *x, float *y, float *rrms_out,
                             size_t T, size_t D)
{
    const float eps = 1e-5f;
    for (size_t t = 0; t < T; t++) {
        const float *xt = x + t * D;
        float *yt = y + t * D;
        double ss = 0.0;
        for (size_t j = 0; j < D; j++) ss += (double)xt[j] * (double)xt[j];
        float r = (float)(1.0 / sqrt(ss / (double)D + (double)eps));
        if (rrms_out) rrms_out[t] = r;
        for (size_t j = 0; j < D; j++) yt[j] = xt[j] * r;
    }
}

static void rmsnorm_unit_bwd(const float *z, const float *rrms,
                             const float *dy, float *dz, size_t T, size_t D)
{
    for (size_t t = 0; t < T; t++) {
        const float *zt  = z  + t * D;
        const float *dyt = dy + t * D;
        float *dzt       = dz + t * D;
        double r = (double)rrms[t];
        double dot = 0.0;
        for (size_t j = 0; j < D; j++) dot += (double)dyt[j] * (double)zt[j];
        double scale = (r * r * dot) / (double)D;
        for (size_t j = 0; j < D; j++) {
            dzt[j] = (float)(r * ((double)dyt[j] - (double)zt[j] * scale));
        }
    }
}

WuBuV001Config wubu_v001_preset(WuBuScalePreset preset)
{
    WuBuV001Config c;
    memset(&c, 0, sizeof(c));
    c.vocab_size = WUBU_V001_VOCAB;
    c.euclidean_mode = 0u;
    c.n_loops = 1u;
    c.loop_alpha = 0.25f;
    c.contrastive_gamma = 0.0f;
    c.lambda_conf = 0.005f;
    c.tangent_beta = 0.55f;
    c.c_min_base = 0.05f;
    c.c_min_ratio = (float)WUBU_PHI;
    switch (preset) {
        case WUBU_SCALE_TINY:
            c.n_layers = 2; c.d_model = 64;  c.n_heads = 8;  c.d_ff = 128; c.ctx_len = 64;
            break;
        case WUBU_SCALE_CLUSTER:
            c.n_layers = 8; c.d_model = 256; c.n_heads = 32; c.d_ff = 512; c.ctx_len = 256;
            break;
        case WUBU_SCALE_BASE:
        default:
            c.n_layers = 4; c.d_model = 128; c.n_heads = 16; c.d_ff = 256; c.ctx_len = 128;
            break;
    }
    return c;
}

static void compute_layout(WuBuV001Model *m)
{
    const size_t V = m->cfg.vocab_size;
    const size_t D = m->cfg.d_model;
    const size_t F = m->cfg.d_ff;
    const size_t L = m->cfg.n_layers;

    size_t lo = 0;
    m->lo_ln1     = lo; lo += D;
    m->lo_conv_w  = lo; lo += D * WUBU_V001_CONV_K;
    m->lo_conv_b  = lo; lo += D;
    m->lo_w_in    = lo; lo += D * D;
    m->lo_w_decay = lo; lo += D * D;
    m->lo_b_decay = lo; lo += D;
    m->lo_w_out   = lo; lo += D * D;
    m->lo_alpha_c = lo; lo += 1;
    m->lo_ln2     = lo; lo += D;
    m->lo_w_gate  = lo; lo += F * D;
    m->lo_w_up    = lo; lo += F * D;
    m->lo_w_down  = lo; lo += D * F;
    m->layer_stride = lo;

    size_t off = 0;
    m->off_emb    = off; off += V * D;
    m->off_layers = off; off += L * m->layer_stride;
    m->off_ln_f   = off; off += D;
    m->off_lm_w   = off; off += V * D;
    m->off_lm_b   = off; off += V;
    m->n_params   = off;
}

size_t wubu_v001_count_params(const WuBuV001Config *cfg)
{
    WuBuV001Model tmp;
    memset(&tmp, 0, sizeof(tmp));
    tmp.cfg = *cfg;
    compute_layout(&tmp);
    return tmp.n_params;
}

int wubu_v001_init(WuBuV001Model *m, const WuBuV001Config *cfg, uint64_t seed)
{
    if (!m || !cfg || cfg->n_layers == 0 || cfg->n_layers > WUBU_V001_MAX_LAYERS ||
        cfg->d_model == 0 || cfg->n_heads == 0 || (cfg->d_model % cfg->n_heads) != 0 ||
        cfg->vocab_size != WUBU_V001_VOCAB) {
        return -1;
    }
    memset(m, 0, sizeof(*m));
    m->cfg = *cfg;
    if (m->cfg.c_min_base  <= 0.0f) m->cfg.c_min_base  = 0.05f;
    if (m->cfg.c_min_ratio <= 0.0f) m->cfg.c_min_ratio = (float)WUBU_PHI;
    if (m->cfg.lambda_conf <  0.0f) m->cfg.lambda_conf = 0.0f;
    if (m->cfg.tangent_beta < 0.0f) m->cfg.tangent_beta = 0.0f;
    compute_layout(m);
    m->best_val_bpc = 1e9;
    m->last_train_loss = 0.0;

    m->params = (float *)calloc(m->n_params, sizeof(float));
    if (!m->params) return -1;

    uint64_t rng = seed ? seed : 0x5755425530303031ULL;
    const size_t V = cfg->vocab_size;
    const size_t D = cfg->d_model;
    const size_t F = cfg->d_ff;
    const double s_d   = 1.0 / sqrt((double)D);
    const double s_f   = 1.0 / sqrt((double)F);
    const double s_res = 1.0 / sqrt(2.0 * (double)cfg->n_layers * (double)D);

    float *emb = m->params + m->off_emb;
    for (size_t i = 0; i < V * D; i++) emb[i] = (float)(rng_normal(&rng) * 0.04);

    for (uint32_t l = 0; l < cfg->n_layers; l++) {
        float *lp = m->params + m->off_layers + (size_t)l * m->layer_stride;
        float *ln1     = lp + m->lo_ln1;
        float *conv_w  = lp + m->lo_conv_w;
        float *conv_b  = lp + m->lo_conv_b;
        float *w_in    = lp + m->lo_w_in;
        float *w_decay = lp + m->lo_w_decay;
        float *b_decay = lp + m->lo_b_decay;
        float *w_out   = lp + m->lo_w_out;
        float *alpha_c = lp + m->lo_alpha_c;
        float *ln2     = lp + m->lo_ln2;
        float *w_gate  = lp + m->lo_w_gate;
        float *w_up    = lp + m->lo_w_up;
        float *w_down  = lp + m->lo_w_down;

        for (size_t i = 0; i < D; i++) {
            ln1[i] = 1.0f;
            ln2[i] = 1.0f;
            conv_b[i] = 0.0f;
            for (size_t k = 0; k < WUBU_V001_CONV_K; k++) {
                conv_w[i * WUBU_V001_CONV_K + k] = (float)(rng_normal(&rng) * 0.04);
            }
            double frac = (double)i / (double)(D > 1 ? D - 1 : 1);
            b_decay[i] = (float)(-0.5 + 3.0 * frac);
        }
        for (size_t i = 0; i < D * D; i++) {
            w_in[i]    = (float)(rng_normal(&rng) * s_d * 0.7);
            w_decay[i] = (float)(rng_normal(&rng) * s_d * 0.35);
            w_out[i]   = (float)(rng_normal(&rng) * s_res);
        }
        double c_init = 2.0 * layer_curvature_floor(&m->cfg, l);
        alpha_c[0] = (float)alpha_from_curvature_layer(&m->cfg, c_init, l);

        for (size_t i = 0; i < F * D; i++) {
            w_gate[i] = (float)(rng_normal(&rng) * s_d * 0.7);
            w_up[i]   = (float)(rng_normal(&rng) * s_d * 0.7);
        }
        for (size_t i = 0; i < D * F; i++) {
            w_down[i] = (float)(rng_normal(&rng) * s_f * 0.5 / sqrt((double)cfg->n_layers));
        }
    }

    float *ln_f = m->params + m->off_ln_f;
    float *lm_w = m->params + m->off_lm_w;
    for (size_t i = 0; i < D; i++) ln_f[i] = 1.0f;
    for (size_t i = 0; i < V * D; i++) lm_w[i] = (float)(rng_normal(&rng) * s_d * 0.5);
    return 0;
}

void wubu_v001_free(WuBuV001Model *m)
{
    if (!m) return;
    free(m->params);
    free(m->opt_m);
    free(m->opt_v);
    memset(m, 0, sizeof(*m));
}

double wubu_v001_layer_curvature(const WuBuV001Model *m, uint32_t layer)
{
    if (!m || !m->params || layer >= m->cfg.n_layers) return 1.0;
    const float *lp = m->params + m->off_layers + (size_t)layer * m->layer_stride;
    return curvature_from_alpha_layer(&m->cfg, (double)lp[m->lo_alpha_c], layer);
}

static void rmsnorm_fwd(const float *x, const float *w, float *y, float *rrms_out,
                        size_t T, size_t D)
{
    const float eps = 1e-5f;
    for (size_t t = 0; t < T; t++) {
        const float *xt = x + t * D;
        float *yt = y + t * D;
        double ss = 0.0;
        for (size_t j = 0; j < D; j++) ss += (double)xt[j] * (double)xt[j];
        float r = (float)(1.0 / sqrt(ss / (double)D + (double)eps));
        if (rrms_out) rrms_out[t] = r;
        for (size_t j = 0; j < D; j++) yt[j] = xt[j] * r * w[j];
    }
}

static void rmsnorm_bwd(const float *x, const float *w, const float *rrms,
                        const float *dy, float *dx, double *dw,
                        size_t T, size_t D)
{
    for (size_t t = 0; t < T; t++) {
        const float *xt  = x + t * D;
        const float *dyt = dy + t * D;
        float *dxt       = dx + t * D;
        double r         = (double)rrms[t];
        double dot       = 0.0;
        for (size_t j = 0; j < D; j++) {
            double g = (double)dyt[j];
            dw[j] += g * (double)xt[j] * r;
            dot   += g * (double)w[j] * (double)xt[j];
        }
        double scale = (r * r * dot) / (double)D;
        for (size_t j = 0; j < D; j++) {
            dxt[j] += (float)(r * ((double)dyt[j] * (double)w[j] - (double)xt[j] * scale));
        }
    }
}

static inline void accum_f32_to_f64(double *dst, const float *src, size_t n)
{
    for (size_t i = 0; i < n; i++) dst[i] += (double)src[i];
}

/* ---------------- Forward + Analytical Backward (1 sequence) ---------------- */
static double seq_forward_backward_impl(const WuBuV001Model *m,
                                        const uint8_t *tokens,
                                        size_t seq_len,
                                        uint32_t active_loops,
                                        double *grad_accum,
                                        double lambda_conf,
                                        double *out_max_ball_norm2,
                                        float *out_last_logits)
{
    const uint32_t L32 = m->cfg.n_layers;
    const uint32_t K   = (active_loops < 1u) ? 1u
                       : (active_loops > WUBU_V001_MAX_LOOPS ? WUBU_V001_MAX_LOOPS
                                                             : active_loops);
    const size_t D  = m->cfg.d_model;
    const size_t H  = m->cfg.n_heads;
    const size_t DH = D / H;
    const size_t F  = m->cfg.d_ff;
    const size_t V  = m->cfg.vocab_size;
    const size_t T  = seq_len;
    const bool   euc = (m->cfg.euclidean_mode != 0u);

    uint32_t phys_layer[WUBU_V001_MAX_LAYERS * WUBU_V001_MAX_LOOPS];
    uint8_t  do_inject[WUBU_V001_MAX_LAYERS * WUBU_V001_MAX_LOOPS];
    size_t   prelude_slot = 0u, mid_step = 0u;
    const size_t S = build_loop_schedule(L32, K, phys_layer, do_inject,
                                         &prelude_slot, &mid_step);
    (void)mid_step;

    size_t inj_idx[WUBU_V001_MAX_LAYERS * WUBU_V001_MAX_LOOPS];
    size_t n_inj = 0u;
    for (size_t s = 0; s < S; s++) {
        inj_idx[s] = SIZE_MAX;
        if (do_inject[s]) inj_idx[s] = n_inj++;
    }

    WuBuTileConfig tcfg;
    memset(&tcfg, 0, sizeof(tcfg));
    tcfg.max_scratch_bytes = 64u * 1024u;
    tcfg.order = WUBU_TILE_Z_ORDER;
    tcfg.use_register_f16 = false;

    const size_t TD = T * D;
    const size_t TF = T * F;
    const size_t TV = T * V;
    const size_t max_w_elems = (F * D > V * D) ? (F * D > D * D ? F * D : D * D)
                                               : (V * D > D * D ? V * D : D * D);

    size_t act_floats =
        (S + 1) * TD + S * TD + S * T + S * TD + S * TD + S * TD + S * TD + S * TD + S * TD +
        S * TD + S * T + S * TF + S * TF + S * TF + TD + T + TV +
        4 * TD + 2 * TF + max_w_elems + n_inj * TD + n_inj * T + TD;

    float *buf = (float *)malloc(act_floats * sizeof(float));
    if (!buf) return 0.0;

    size_t pos = 0;
    float *x_in   = buf + pos; pos += (S + 1) * TD;
    float *xn1    = buf + pos; pos += S * TD;
    float *rrms1  = buf + pos; pos += S * T;
    float *cz_all = buf + pos; pos += S * TD;
    float *xc_all = buf + pos; pos += S * TD;
    float *u_all  = buf + pos; pos += S * TD;
    float *a_all  = buf + pos; pos += S * TD;
    float *h_all  = buf + pos; pos += S * TD;
    float *x1_all = buf + pos; pos += S * TD;
    float *xn2    = buf + pos; pos += S * TD;
    float *rrms2  = buf + pos; pos += S * T;
    float *g_all  = buf + pos; pos += S * TF;
    float *up_all = buf + pos; pos += S * TF;
    float *m_all  = buf + pos; pos += S * TF;
    float *xf     = buf + pos; pos += TD;
    float *rrmsf  = buf + pos; pos += T;
    float *logits = buf + pos; pos += TV;
    float *dx     = buf + pos; pos += TD;
    float *dt1    = buf + pos; pos += TD;
    float *dt2    = buf + pos; pos += TD;
    float *dt3    = buf + pos; pos += TD;
    float *df1    = buf + pos; pos += TF;
    float *df2    = buf + pos; pos += TF;
    float *dw_tmp = buf + pos; pos += max_w_elems;
    float *inj_z   = buf + pos; pos += n_inj * TD;
    float *inj_rr  = buf + pos; pos += n_inj * T;
    float *dx_prelude = buf + pos; pos += TD;
    (void)pos;

    const float *emb = m->params + m->off_emb;
    for (size_t t = 0; t < T; t++) {
        memcpy(x_in + t * D, emb + (size_t)tokens[t] * D, D * sizeof(float));
    }

    double max_bn2 = 0.0;
    double conf_reg_loss = 0.0;
    const double w_conf = (!euc && lambda_conf > 0.0) ? (lambda_conf / (double)(S * T * H)) : 0.0;

    for (size_t s = 0; s < S; s++) {
        const size_t l = (size_t)phys_layer[s];
        const float *lp = m->params + m->off_layers + l * m->layer_stride;
        const float *ln1     = lp + m->lo_ln1;
        const float *conv_w  = lp + m->lo_conv_w;
        const float *conv_b  = lp + m->lo_conv_b;
        const float *w_in    = lp + m->lo_w_in;
        const float *w_decay = lp + m->lo_w_decay;
        const float *b_decay = lp + m->lo_b_decay;
        const float *w_out   = lp + m->lo_w_out;
        const double c       = curvature_from_alpha_layer(&m->cfg, (double)lp[m->lo_alpha_c], (uint32_t)l);
        const double sqrt_c  = sqrt(c);
        const float *ln2     = lp + m->lo_ln2;
        const float *w_gate  = lp + m->lo_w_gate;
        const float *w_up    = lp + m->lo_w_up;
        const float *w_down  = lp + m->lo_w_down;

        float *xl      = x_in   + s * TD;
        float *xn1_l   = xn1    + s * TD;
        float *rrms1_l = rrms1  + s * T;
        float *cz_l    = cz_all + s * TD;
        float *xc_l    = xc_all + s * TD;
        float *u_l     = u_all  + s * TD;
        float *a_l     = a_all  + s * TD;
        float *h_l     = h_all  + s * TD;
        float *x1_l    = x1_all + s * TD;
        float *xn2_l   = xn2    + s * TD;
        float *rrms2_l = rrms2  + s * T;
        float *g_l     = g_all  + s * TF;
        float *up_l    = up_all + s * TF;
        float *m_l     = m_all  + s * TF;
        float *x_next  = x_in   + (s + 1) * TD;

        if (do_inject[s]) {
            const float *x_prelude = x_in + prelude_slot * TD;
            const size_t ii = inj_idx[s];
            float *z  = inj_z  + ii * TD;
            float *rr = inj_rr + ii * T;
            for (size_t i = 0; i < TD; i++) {
                z[i] = xl[i] + m->cfg.loop_alpha * x_prelude[i];
            }
            rmsnorm_unit_fwd(z, xl, rr, T, D);
        }

        rmsnorm_fwd(xl, ln1, xn1_l, rrms1_l, T, D);
        /* Depthwise causal Conv1d (K=4) + residual SiLU for local byte n-gram mixing */
        for (size_t t = 0; t < T; t++) {
            const float *xnt = xn1_l + t * D;
            float *czt = cz_l + t * D;
            float *xct = xc_l + t * D;
            for (size_t j = 0; j < D; j++) {
                const float *wj = conv_w + j * WUBU_V001_CONV_K;
                double z = (double)conv_b[j];
                for (size_t k = 0; k < WUBU_V001_CONV_K && k <= t; k++) {
                    z += (double)wj[k] * (double)xn1_l[(t - k) * D + j];
                }
                czt[j] = (float)z;
                xct[j] = (float)((double)xnt[j] + z * sigmoid_d(z));
            }
        }
        wubu_tiled_gemm(T, D, D, xc_l, false, w_in,    true, u_l, false, &tcfg, NULL);
        wubu_tiled_gemm(T, D, D, xc_l, false, w_decay, true, a_l, false, &tcfg, NULL);
        for (size_t t = 0; t < T; t++) {
            float *at = a_l + t * D;
            for (size_t j = 0; j < D; j++) {
                at[j] = (float)sigmoid_d((double)at[j] + (double)b_decay[j]);
            }
        }

        for (size_t t = 0; t < T; t++) {
            const float *prev_t = (t > 0) ? (h_l + (t - 1) * D) : NULL;
            const float *ut     = u_l + t * D;
            const float *at     = a_l + t * D;
            float *ht           = h_l + t * D;

            if (euc) {
                for (size_t j = 0; j < D; j++) {
                    double pv = prev_t ? (double)prev_t[j] : 0.0;
                    double aj = (double)at[j];
                    double zj = aj * pv + (1.0 - aj) * (double)ut[j];
                    ht[j] = (float)tanh(zj);
                }
            } else {
                const double inv_dh = 1.0 / (double)DH;
                for (size_t h = 0; h < H; h++) {
                    const size_t base = h * DH;
                    double p_vec[32], w_vec[32], q_vec[32], h_vec[32];
                    double r_sum = 0.0, pn2 = 0.0, u_n2 = 0.0;
                    for (size_t j = 0; j < DH; j++) {
                        double aj = (double)at[base + j];
                        double uj = (double)ut[base + j];
                        r_sum += aj;
                        u_n2  += uj * uj;
                        if (prev_t) {
                            double pv = (double)prev_t[base + j];
                            pn2 += pv * pv;
                        }
                    }
                    double r = r_sum * inv_dh;
                    if (prev_t && pn2 > 0.0) {
                        double s = sqrt_c * sqrt(pn2);
                        if (s > 1.0 - 1e-7) s = 1.0 - 1e-7;
                        double lam = (s >= 1e-6) ? (tanh(r * atanh(s)) / s)
                                                 : (r + (r * (1.0 - r * r) / 3.0) * (s * s));
                        for (size_t j = 0; j < DH; j++) p_vec[j] = lam * (double)prev_t[base + j];
                    } else {
                        for (size_t j = 0; j < DH; j++) p_vec[j] = 0.0;
                    }
                    const double tangent_beta = (double)m->cfg.tangent_beta;
                    double inv_us = 1.0 / sqrt(1.0 + c * tangent_beta * u_n2);
                    double one_m_r = 1.0 - r;
                    for (size_t j = 0; j < DH; j++) {
                        w_vec[j] = one_m_r * ((double)ut[base + j] * inv_us);
                    }
                    wubu_exp_map_zero(c, w_vec, q_vec, DH);
                    wubu_mobius_add(c, p_vec, q_vec, h_vec, DH);
                    double hn2 = 0.0;
                    for (size_t j = 0; j < DH; j++) {
                        ht[base + j] = (float)h_vec[j];
                        hn2 += h_vec[j] * h_vec[j];
                    }
                    double bn2 = c * hn2;
                    if (bn2 > max_bn2) max_bn2 = bn2;
                    if (w_conf > 0.0) {
                        double denom = (1.0 - bn2 > 1e-6) ? (1.0 - bn2) : 1e-6;
                        conf_reg_loss -= w_conf * log(denom);
                    }
                }
            }
        }

        if (euc) {
            wubu_tiled_gemm(T, D, D, h_l, false, w_out, true, x1_l, false, &tcfg, NULL);
        } else {
            /* Conformal radial readout: y_t = (1 + c * ||h_t||^2) * h_t (hierarchical depth boost in [1, 2)) */
            for (size_t t = 0; t < T; t++) {
                const float *ht = h_l + t * D;
                float *yt = dt1 + t * D;
                for (size_t h = 0; h < H; h++) {
                    const size_t base = h * DH;
                    double hn2 = 0.0;
                    for (size_t j = 0; j < DH; j++) hn2 += (double)ht[base + j] * (double)ht[base + j];
                    double f = 1.0 + c * hn2;
                    for (size_t j = 0; j < DH; j++) yt[base + j] = (float)(f * (double)ht[base + j]);
                }
            }
            wubu_tiled_gemm(T, D, D, dt1, false, w_out, true, x1_l, false, &tcfg, NULL);
        }
        for (size_t i = 0; i < TD; i++) x1_l[i] += xl[i];

        rmsnorm_fwd(x1_l, ln2, xn2_l, rrms2_l, T, D);
        wubu_tiled_gemm(T, F, D, xn2_l, false, w_gate, true, g_l,  false, &tcfg, NULL);
        wubu_tiled_gemm(T, F, D, xn2_l, false, w_up,   true, up_l, false, &tcfg, NULL);
        for (size_t i = 0; i < TF; i++) {
            double gv = (double)g_l[i];
            double sg = sigmoid_d(gv);
            m_l[i] = (float)(gv * sg * (double)up_l[i]);
        }
        wubu_tiled_gemm(T, D, F, m_l, false, w_down, true, x_next, false, &tcfg, NULL);
        for (size_t i = 0; i < TD; i++) x_next[i] += x1_l[i];
    }

    const float *ln_f = m->params + m->off_ln_f;
    const float *lm_w = m->params + m->off_lm_w;
    const float *lm_b = m->params + m->off_lm_b;

    rmsnorm_fwd(x_in + S * TD, ln_f, xf, rrmsf, T, D);
    wubu_tiled_gemm(T, V, D, xf, false, lm_w, true, logits, false, &tcfg, NULL);

    if (out_last_logits) {
        const float *lt_last = logits + (T - 1) * V;
        for (size_t v = 0; v < V; v++) {
            out_last_logits[v] = (float)((double)lt_last[v] + (double)lm_b[v]);
        }
        if (!grad_accum) {
            if (out_max_ball_norm2) *out_max_ball_norm2 = max_bn2;
            free(buf);
            return 0.0;
        }
    }

    double total_loss = 0.0;
    const double inv_T = 1.0 / (double)T;
    for (size_t t = 0; t < T; t++) {
        float *lt = logits + t * V;
        double mx = -1e30;
        for (size_t v = 0; v < V; v++) {
            double val = (double)lt[v] + (double)lm_b[v];
            lt[v] = (float)val;
            if (val > mx) mx = val;
        }
        double sum_e = 0.0;
        for (size_t v = 0; v < V; v++) {
            double e = exp((double)lt[v] - mx);
            lt[v] = (float)e;
            sum_e += e;
        }
        uint8_t tgt = tokens[t + 1];
        double inv_s = 1.0 / sum_e;
        double pt = (double)lt[tgt] * inv_s;
        total_loss -= log(pt > 1e-30 ? pt : 1e-30);
        if (grad_accum) {
            for (size_t v = 0; v < V; v++) {
                double p = (double)lt[v] * inv_s;
                double g = (p - ((v == (size_t)tgt) ? 1.0 : 0.0)) * inv_T;
                lt[v] = (float)g;
                grad_accum[m->off_lm_b + v] += g;
            }
        }
    }

    if (out_max_ball_norm2) *out_max_ball_norm2 = max_bn2;
    if (!grad_accum) {
        free(buf);
        return total_loss * inv_T + conf_reg_loss;
    }

    wubu_tiled_gemm(V, D, T, logits, true, xf, false, dw_tmp, false, &tcfg, NULL);
    accum_f32_to_f64(grad_accum + m->off_lm_w, dw_tmp, V * D);
    wubu_tiled_gemm(T, D, V, logits, false, lm_w, false, dt1, false, &tcfg, NULL);
    memset(dx, 0, TD * sizeof(float));
    rmsnorm_bwd(x_in + S * TD, ln_f, rrmsf, dt1, dx, grad_accum + m->off_ln_f, T, D);

    memset(dx_prelude, 0, TD * sizeof(float));

    for (size_t ss = S; ss-- > 0; ) {
        const size_t s = ss;
        const size_t l = (size_t)phys_layer[s];
        const float *lp = m->params + m->off_layers + l * m->layer_stride;
        double *glp     = grad_accum + m->off_layers + l * m->layer_stride;

        const float *ln1     = lp + m->lo_ln1;
        const float *conv_w  = lp + m->lo_conv_w;
        const float *w_in    = lp + m->lo_w_in;
        const float *w_decay = lp + m->lo_w_decay;
        const float *w_out   = lp + m->lo_w_out;
        const double alpha   = (double)lp[m->lo_alpha_c];
        const double c       = curvature_from_alpha_layer(&m->cfg, alpha, (uint32_t)l);
        const double sqrt_c  = sqrt(c);
        const float *ln2     = lp + m->lo_ln2;
        const float *w_gate  = lp + m->lo_w_gate;
        const float *w_up    = lp + m->lo_w_up;
        const float *w_down  = lp + m->lo_w_down;

        const float *xl      = x_in   + s * TD;
        const float *xn1_l   = xn1    + s * TD;
        const float *rrms1_l = rrms1  + s * T;
        const float *cz_l    = cz_all + s * TD;
        const float *xc_l    = xc_all + s * TD;
        const float *u_l     = u_all  + s * TD;
        const float *a_l     = a_all  + s * TD;
        const float *h_l     = h_all  + s * TD;
        const float *x1_l    = x1_all + s * TD;
        const float *xn2_l   = xn2    + s * TD;
        const float *rrms2_l = rrms2  + s * T;
        const float *g_l     = g_all  + s * TF;
        const float *up_l    = up_all + s * TF;
        const float *m_l     = m_all  + s * TF;

        wubu_tiled_gemm(D, F, T, dx, true, m_l, false, dw_tmp, false, &tcfg, NULL);
        accum_f32_to_f64(glp + m->lo_w_down, dw_tmp, D * F);
        wubu_tiled_gemm(T, F, D, dx, false, w_down, false, df1, false, &tcfg, NULL);

        for (size_t i = 0; i < TF; i++) {
            double dm  = (double)df1[i];
            double gv  = (double)g_l[i];
            double uv  = (double)up_l[i];
            double sg  = sigmoid_d(gv);
            double sl  = gv * sg;
            double dsl = sg + gv * sg * (1.0 - sg);
            df2[i] = (float)(dm * sl);
            df1[i] = (float)(dm * uv * dsl);
        }

        wubu_tiled_gemm(F, D, T, df1, true, xn2_l, false, dw_tmp, false, &tcfg, NULL);
        accum_f32_to_f64(glp + m->lo_w_gate, dw_tmp, F * D);
        wubu_tiled_gemm(F, D, T, df2, true, xn2_l, false, dw_tmp, false, &tcfg, NULL);
        accum_f32_to_f64(glp + m->lo_w_up, dw_tmp, F * D);

        wubu_tiled_gemm(T, D, F, df1, false, w_gate, false, dt1, false, &tcfg, NULL);
        wubu_tiled_gemm(T, D, F, df2, false, w_up,   false, dt1, true,  &tcfg, NULL);
        rmsnorm_bwd(x1_l, ln2, rrms2_l, dt1, dx, glp + m->lo_ln2, T, D);

        double d_c = 0.0;
        if (euc) {
            wubu_tiled_gemm(D, D, T, dx, true, h_l, false, dw_tmp, false, &tcfg, NULL);
            accum_f32_to_f64(glp + m->lo_w_out, dw_tmp, D * D);
            wubu_tiled_gemm(T, D, D, dx, false, w_out, false, dt1, false, &tcfg, NULL);
        } else {
            /* Recompute y_l in dt2 for dW_out = dx^T * y_l, then backprop dy -> dh_out in dt1 */
            for (size_t t = 0; t < T; t++) {
                const float *ht = h_l + t * D;
                float *yt = dt2 + t * D;
                for (size_t h = 0; h < H; h++) {
                    const size_t base = h * DH;
                    double hn2 = 0.0;
                    for (size_t j = 0; j < DH; j++) hn2 += (double)ht[base + j] * (double)ht[base + j];
                    double f = 1.0 + c * hn2;
                    for (size_t j = 0; j < DH; j++) yt[base + j] = (float)(f * (double)ht[base + j]);
                }
            }
            wubu_tiled_gemm(D, D, T, dx, true, dt2, false, dw_tmp, false, &tcfg, NULL);
            accum_f32_to_f64(glp + m->lo_w_out, dw_tmp, D * D);
            wubu_tiled_gemm(T, D, D, dx, false, w_out, false, dt1, false, &tcfg, NULL);
            for (size_t t = 0; t < T; t++) {
                const float *ht = h_l + t * D;
                float *dyt = dt1 + t * D;
                for (size_t h = 0; h < H; h++) {
                    const size_t base = h * DH;
                    double hn2 = 0.0, dot_hy = 0.0;
                    for (size_t j = 0; j < DH; j++) {
                        double hj = (double)ht[base + j];
                        hn2    += hj * hj;
                        dot_hy += (double)dyt[base + j] * hj;
                    }
                    double f = 1.0 + c * hn2;
                    d_c += hn2 * dot_hy;
                    double reg_h_coeff = 0.0;
                    if (w_conf > 0.0) {
                        double bn2 = c * hn2;
                        double denom = (1.0 - bn2 > 1e-6) ? (1.0 - bn2) : 1e-6;
                        d_c += w_conf * hn2 / denom;
                        reg_h_coeff = 2.0 * w_conf * c / denom;
                    }
                    for (size_t j = 0; j < DH; j++) {
                        dyt[base + j] = (float)(f * (double)dyt[base + j] + (2.0 * c * dot_hy + reg_h_coeff) * (double)ht[base + j]);
                    }
                }
            }
        }

        double dh_next[512];
        memset(dh_next, 0, D * sizeof(double));

        for (size_t tt = T; tt-- > 0; ) {
            const size_t t = tt;
            const float *prev_t = (t > 0) ? (h_l + (t - 1) * D) : NULL;
            const float *ut     = u_l + t * D;
            const float *at     = a_l + t * D;
            const float *ht     = h_l + t * D;
            const float *dhot   = dt1 + t * D;
            float *dut          = dt2 + t * D;
            float *dgt          = dt3 + t * D;

            if (euc) {
                for (size_t j = 0; j < D; j++) {
                    double pv  = prev_t ? (double)prev_t[j] : 0.0;
                    double aj  = (double)at[j];
                    double uj  = (double)ut[j];
                    double hj  = (double)ht[j];
                    double dht = (double)dhot[j] + dh_next[j];
                    double dzj = dht * (1.0 - hj * hj);
                    dh_next[j] = dzj * aj;
                    dut[j]     = (float)(dzj * (1.0 - aj));
                    double da  = dzj * (pv - uj);
                    double dg  = da * aj * (1.0 - aj);
                    dgt[j]     = (float)dg;
                    glp[m->lo_b_decay + j] += dg;
                }
            } else {
                const double inv_dh = 1.0 / (double)DH;
                for (size_t h = 0; h < H; h++) {
                    const size_t base = h * DH;
                    double p_vec[32], w_vec[32], q_vec[32], dht[32];
                    double dp_vec[32], dq_vec[32], dw_vec[32];
                    double r_sum = 0.0, pn2 = 0.0, u_n2 = 0.0;
                    for (size_t j = 0; j < DH; j++) {
                        double aj = (double)at[base + j];
                        double uj = (double)ut[base + j];
                        r_sum += aj;
                        u_n2  += uj * uj;
                        dht[j] = (double)dhot[base + j] + dh_next[base + j];
                        if (prev_t) {
                            double pv = (double)prev_t[base + j];
                            pn2 += pv * pv;
                        }
                    }
                    double r = r_sum * inv_dh;
                    double s = 0.0, lam = 0.0, rho = 0.0, th = 0.0;
                    if (prev_t && pn2 > 0.0) {
                        s = sqrt_c * sqrt(pn2);
                        if (s > 1.0 - 1e-7) s = 1.0 - 1e-7;
                        if (s >= 1e-6) {
                            rho = atanh(s);
                            th  = tanh(r * rho);
                            lam = th / s;
                        } else {
                            lam = r + (r * (1.0 - r * r) / 3.0) * (s * s);
                        }
                        for (size_t j = 0; j < DH; j++) p_vec[j] = lam * (double)prev_t[base + j];
                    } else {
                        for (size_t j = 0; j < DH; j++) p_vec[j] = 0.0;
                    }
                    const double tangent_beta = (double)m->cfg.tangent_beta;
                    double inv_us = 1.0 / sqrt(1.0 + c * tangent_beta * u_n2);
                    double one_m_r = 1.0 - r;
                    for (size_t j = 0; j < DH; j++) {
                        w_vec[j] = one_m_r * ((double)ut[base + j] * inv_us);
                    }
                    wubu_exp_map_zero(c, w_vec, q_vec, DH);
                    double dc_mob = 0.0, dc_exp = 0.0;
                    wubu_mobius_add_bwd(c, p_vec, q_vec, dht, dp_vec, dq_vec, &dc_mob, DH);
                    wubu_exp_map_zero_bwd(c, w_vec, dq_vec, dw_vec, &dc_exp, DH);
                    d_c += dc_mob + dc_exp;

                    /* Backward through Mobius scalar multiplication p = r (*)c prev_t */
                    double dr = 0.0;
                    if (prev_t && pn2 > 0.0) {
                        double dot_dpx = 0.0;
                        for (size_t j = 0; j < DH; j++) dot_dpx += dp_vec[j] * (double)prev_t[base + j];
                        double x_coeff = 0.0;
                        if (s >= 1e-6) {
                            double sech2   = 1.0 - th * th;
                            double dlam_dr = sech2 * rho / s;
                            double num_ds  = r * sech2 / (1.0 - s * s) - lam;
                            dr   += dot_dpx * dlam_dr;
                            d_c  += dot_dpx * num_ds / (2.0 * c);
                            x_coeff = dot_dpx * num_ds * (c / (s * s));
                        } else {
                            double s2 = s * s;
                            dr   += dot_dpx * (1.0 + ((1.0 - 3.0 * r * r) / 3.0) * s2);
                            d_c  += dot_dpx * (r * (1.0 - r * r) / 3.0) * pn2;
                            x_coeff = dot_dpx * (2.0 * r * (1.0 - r * r) / 3.0) * c;
                        }
                        for (size_t j = 0; j < DH; j++) {
                            dh_next[base + j] = lam * dp_vec[j] + x_coeff * (double)prev_t[base + j];
                        }
                    } else {
                        for (size_t j = 0; j < DH; j++) dh_next[base + j] = 0.0;
                    }

                    /* Backward through w_j = (1 - r) * u_j * inv_us */
                    double du_eff[32];
                    double dot_ue = 0.0;
                    for (size_t j = 0; j < DH; j++) {
                        double uj  = (double)ut[base + j];
                        double uej = uj * inv_us;
                        dr -= dw_vec[j] * uej;
                        du_eff[j] = one_m_r * dw_vec[j];
                        dot_ue   += du_eff[j] * uj;
                    }
                    double inv_us3 = inv_us * inv_us * inv_us;
                    d_c -= 0.5 * tangent_beta * u_n2 * inv_us3 * dot_ue;
                    double dr_per_j = dr * inv_dh;
                    for (size_t j = 0; j < DH; j++) {
                        double aj = (double)at[base + j];
                        double uj = (double)ut[base + j];
                        dut[base + j] = (float)(inv_us * du_eff[j] - c * tangent_beta * inv_us3 * dot_ue * uj);
                        double dg     = dr_per_j * aj * (1.0 - aj);
                        dgt[base + j] = (float)dg;
                        glp[m->lo_b_decay + base + j] += dg;
                    }
                }
            }
        }
        if (!euc) glp[m->lo_alpha_c] += d_c * sigmoid_d(alpha);

        wubu_tiled_gemm(D, D, T, dt2, true, xc_l, false, dw_tmp, false, &tcfg, NULL);
        accum_f32_to_f64(glp + m->lo_w_in, dw_tmp, D * D);
        wubu_tiled_gemm(D, D, T, dt3, true, xc_l, false, dw_tmp, false, &tcfg, NULL);
        accum_f32_to_f64(glp + m->lo_w_decay, dw_tmp, D * D);

        wubu_tiled_gemm(T, D, D, dt2, false, w_in,    false, dt1, false, &tcfg, NULL);
        wubu_tiled_gemm(T, D, D, dt3, false, w_decay, false, dt1, true,  &tcfg, NULL);

        /* Backward through depthwise causal Conv1d (K=4) + residual SiLU: dt1 (dxc) -> dt2 (dxn1) */
        memset(dt2, 0, TD * sizeof(float));
        for (size_t t = 0; t < T; t++) {
            const float *dxct = dt1 + t * D;
            const float *czt  = cz_l + t * D;
            float *dxn_t      = dt2 + t * D;
            for (size_t j = 0; j < D; j++) {
                double dxc = (double)dxct[j];
                dxn_t[j] += (float)dxc;
                double z   = (double)czt[j];
                double sg  = sigmoid_d(z);
                double dsl = sg + z * sg * (1.0 - sg);
                double dz  = dxc * dsl;
                glp[m->lo_conv_b + j] += dz;
                const float *wj = conv_w + j * WUBU_V001_CONV_K;
                double *gwj = glp + m->lo_conv_w + j * WUBU_V001_CONV_K;
                for (size_t k = 0; k < WUBU_V001_CONV_K && k <= t; k++) {
                    size_t tk = t - k;
                    gwj[k] += dz * (double)xn1_l[tk * D + j];
                    dt2[tk * D + j] += (float)(dz * (double)wj[k]);
                }
            }
        }
        rmsnorm_bwd(xl, ln1, rrms1_l, dt2, dx, glp + m->lo_ln1, T, D);

        /* Injection backward (through z -> unit RMSNorm) then prelude accumulation. */
        if (s == prelude_slot) {
            for (size_t i = 0; i < TD; i++) dx[i] += dx_prelude[i];
        }
        if (do_inject[s]) {
            const size_t ii = inj_idx[s];
            const float *z  = inj_z  + ii * TD;
            const float *rr = inj_rr + ii * T;
            rmsnorm_unit_bwd(z, rr, dx, dt1, T, D);
            for (size_t i = 0; i < TD; i++) {
                dx_prelude[i] += (float)((double)m->cfg.loop_alpha * (double)dt1[i]);
                dx[i] = dt1[i];
            }
        }
    }

    for (size_t t = 0; t < T; t++) {
        double *ge = grad_accum + m->off_emb + (size_t)tokens[t] * D;
        const float *dxt = dx + t * D;
        for (size_t j = 0; j < D; j++) ge[j] += (double)dxt[j];
    }

    free(buf);
    return total_loss * inv_T + conf_reg_loss;
}

double wubu_v001_seq_forward_backward(const WuBuV001Model *m,
                                      const uint8_t *tokens,
                                      size_t seq_len,
                                      double *grad_accum,
                                      double *out_max_ball_norm2)
{
    return seq_forward_backward_impl(m, tokens, seq_len,
                                     effective_loops(&m->cfg),
                                     grad_accum, (double)m->cfg.lambda_conf,
                                     out_max_ball_norm2, NULL);
}

double wubu_v001_seq_forward_backward_loops(const WuBuV001Model *m,
                                            const uint8_t *tokens,
                                            size_t seq_len,
                                            uint32_t active_loops,
                                            double *grad_accum,
                                            double *out_max_ball_norm2)
{
    const uint32_t k = (active_loops < 1u) ? 1u
                     : (active_loops > WUBU_V001_MAX_LOOPS ? WUBU_V001_MAX_LOOPS
                                                           : active_loops);
    return seq_forward_backward_impl(m, tokens, seq_len, k,
                                     grad_accum, (double)m->cfg.lambda_conf,
                                     out_max_ball_norm2, NULL);
}

int wubu_v001_seq_logits(const WuBuV001Model *m,
                         const uint8_t *tokens,
                         size_t seq_len,
                         uint32_t active_loops,
                         float *out_logits_256)
{
    if (!m || !tokens || !out_logits_256 || seq_len == 0u) return -1;
    const uint32_t k = (active_loops < 1u) ? 1u
                     : (active_loops > WUBU_V001_MAX_LOOPS ? WUBU_V001_MAX_LOOPS
                                                           : active_loops);
    (void)seq_forward_backward_impl(m, tokens, seq_len, k,
                                    NULL, 0.0, NULL, out_logits_256);
    return 0;
}

/* ---------------- Evaluation ---------------- */
int wubu_v001_eval_bytes(const WuBuV001Model *m,
                         const uint8_t *data,
                         size_t data_len,
                         int max_seqs,
                         WuBuV001EvalStats *out)
{
    if (!m || !data || !out || data_len < 3u) return -1;
    size_t T = m->cfg.ctx_len;
    if (data_len <= T + 1u) T = data_len - 1u;
    size_t n_avail = (data_len - 1u) / T;
    if (n_avail == 0) n_avail = 1;
    size_t n_seqs = (max_seqs > 0 && (size_t)max_seqs < n_avail) ? (size_t)max_seqs : n_avail;
    size_t stride = (n_seqs < n_avail && data_len > T + 1u) ? ((data_len - 1u - T) / n_seqs) : T;
    if (stride < 1) stride = 1;

    double t0 = now_sec();
    double loss_sum = 0.0;
    double max_bn2 = 0.0;
    for (size_t i = 0; i < n_seqs; i++) {
        size_t off = i * stride;
        if (off + T >= data_len) off = data_len - T - 1u;
        double bn2 = 0.0;
        loss_sum += seq_forward_backward_impl(m, data + off, T,
                                              effective_loops(&m->cfg),
                                              NULL, 0.0, &bn2, NULL);
        if (bn2 > max_bn2) max_bn2 = bn2;
    }
    double dt = now_sec() - t0;
    double avg_loss = loss_sum / (double)n_seqs;
    out->loss = avg_loss;
    out->bpc  = avg_loss / log(2.0);
    out->ppl  = exp(avg_loss < 40.0 ? avg_loss : 40.0);
    out->tokens_evaluated = n_seqs * T;
    out->eval_tok_per_sec = (dt > 1e-9) ? ((double)out->tokens_evaluated / dt) : 0.0;
    out->max_ball_norm2   = max_bn2;
    return 0;
}

/* ---------------- Shared WuBuHive Optimizer Step ---------------- */
typedef struct {
    const WuBuV001Model *model;
    const uint8_t       *train_data;
    size_t               train_len;
    int                  batch_size;
    uint64_t             step_seed;
    uint32_t             active_loops;
    double               max_bn2_per_worker[64];
} HiveTrainCtx;

static void hive_v001_worker(int worker_rank,
                             int active_workers,
                             void *shared_ctx,
                             double *local_grad,
                             size_t n_params,
                             double *local_loss_out,
                             size_t *local_samples_out)
{
    (void)n_params;
    HiveTrainCtx *ctx = (HiveTrainCtx *)shared_ctx;
    const size_t T = ctx->model->cfg.ctx_len;
    const size_t max_off = ctx->train_len - T - 1u;

    double loss_sum = 0.0;
    double max_bn2 = 0.0;
    size_t count = 0;

    for (int b = worker_rank; b < ctx->batch_size; b += active_workers) {
        uint64_t s = ctx->step_seed ^ ((uint64_t)(b + 1) * 0x9E3779B97F4A7C15ULL);
        size_t off = (max_off > 0) ? (size_t)(rng_next(&s) % max_off) : 0;
        double bn2 = 0.0;
        loss_sum += wubu_v001_seq_forward_backward_loops(ctx->model,
                                                         ctx->train_data + off,
                                                         T, ctx->active_loops,
                                                         local_grad, &bn2);
        if (bn2 > max_bn2) max_bn2 = bn2;
        count++;
    }

    if (worker_rank >= 0 && worker_rank < 64) ctx->max_bn2_per_worker[worker_rank] = max_bn2;
    *local_loss_out    = loss_sum;
    *local_samples_out = count;
}

static bool param_has_weight_decay(const WuBuV001Model *m, size_t idx)
{
    if (idx < m->off_layers) return false;
    if (idx >= m->off_ln_f && idx < m->off_lm_w) return false;
    if (idx >= m->off_lm_b) return false;
    if (idx >= m->off_layers && idx < m->off_ln_f) {
        size_t rel = (idx - m->off_layers) % m->layer_stride;
        if (rel < m->lo_w_in) return false;
        if (rel >= m->lo_b_decay && rel < m->lo_w_out) return false;
        if (rel >= m->lo_alpha_c && rel < m->lo_w_gate) return false;
    }
    return true;
}

static void apply_adamw_update(WuBuV001Model *m, double *grad, WuBuHoloGrad *holo_c,
                               double lr, double weight_decay, double grad_clip,
                               double hclip_riem, uint64_t tokens_in_step, double step_loss)
{
    const double beta1 = 0.9;
    const double beta2 = 0.95;
    const double eps   = 1e-8;

    if (!m->cfg.euclidean_mode) {
        for (uint32_t l = 0; l < m->cfg.n_layers; l++) {
            size_t c_idx = m->off_layers + (size_t)l * m->layer_stride + m->lo_alpha_c;
            if (holo_c) wubu_holo_add(&holo_c[l], grad[c_idx]);
            if (hclip_riem > 0.0) {
                double c_val = wubu_v001_layer_curvature(m, l);
                double origin_pt[1] = { 0.0 };
                wubu_hclip_tangent(c_val, origin_pt, &grad[c_idx], 1, hclip_riem);
            }
        }
    }

    double gnorm2 = 0.0;
    for (size_t i = 0; i < m->n_params; i++) gnorm2 += grad[i] * grad[i];
    double gnorm = sqrt(gnorm2);
    double clip_scale = (grad_clip > 0.0 && gnorm > grad_clip) ? (grad_clip / gnorm) : 1.0;

    m->step++;
    m->tokens_seen += tokens_in_step;
    m->last_train_loss = step_loss;

    double bc1 = 1.0 - pow(beta1, (double)m->step);
    double bc2 = 1.0 - pow(beta2, (double)m->step);

    for (size_t i = 0; i < m->n_params; i++) {
        double g  = grad[i] * clip_scale;
        double mv = beta1 * (double)m->opt_m[i] + (1.0 - beta1) * g;
        double vv = beta2 * (double)m->opt_v[i] + (1.0 - beta2) * g * g;
        m->opt_m[i] = (float)mv;
        m->opt_v[i] = (float)vv;
        double mhat = mv / bc1;
        double vhat = vv / bc2;
        double p    = (double)m->params[i];
        if (weight_decay > 0.0 && param_has_weight_decay(m, i)) {
            p *= (1.0 - lr * weight_decay);
        }
        p -= lr * mhat / (sqrt(vhat) + eps);
        m->params[i] = (float)p;
    }

    if (!m->cfg.euclidean_mode) {
        for (uint32_t l = 0; l < m->cfg.n_layers; l++) {
            size_t c_idx = m->off_layers + (size_t)l * m->layer_stride + m->lo_alpha_c;
            if (m->params[c_idx] < -4.0f) m->params[c_idx] = -4.0f;
            if (m->params[c_idx] >  4.0f) m->params[c_idx] =  4.0f;
        }
    }
}

static void print_live_probe(const WuBuV001Model *m)
{
    char sample[160];
    if (wubu_v001_generate(m, "ROMEO: ", 64, 0.72, 0.90, 42ULL + m->step, sample, sizeof(sample), NULL) == 0) {
        for (size_t i = 0; sample[i]; i++) {
            if (sample[i] == '\n' || sample[i] == '\r' || (unsigned char)sample[i] < 32u) sample[i] = ' ';
        }
        printf("    [live probe] \"%s\"\n", sample);
        fflush(stdout);
    }
}

int wubu_v001_train(WuBuV001Model *m,
                    const uint8_t *train_data, size_t train_len,
                    const uint8_t *val_data,   size_t val_len,
                    const WuBuV001TrainConfig *tcfg,
                    WuBuV001TrainStats *out_stats)
{
    if (!m || !train_data || !tcfg || train_len <= (size_t)m->cfg.ctx_len + 1u) return -1;

    if (!m->opt_m) m->opt_m = (float *)calloc(m->n_params, sizeof(float));
    if (!m->opt_v) m->opt_v = (float *)calloc(m->n_params, sizeof(float));
    if (!m->opt_m || !m->opt_v) return -1;

    int workers = (tcfg->num_workers > 0) ? tcfg->num_workers : 4;
    if (workers > 64) workers = 64;
    int batch = (tcfg->batch_size > 0) ? tcfg->batch_size : (workers * 2);

    WuBuComputeHive hive;
    if (wubu_compute_hive_init(&hive, workers, m->n_params) != 0) return -1;

    WuBuHoloGrad holo_c[WUBU_V001_MAX_LAYERS];
    wubu_holo_zero(holo_c, WUBU_V001_MAX_LAYERS);

    const double t0 = now_sec();
    uint64_t rng = tcfg->seed ? tcfg->seed : 0x20261224ULL;

    double best_val_loss = 1e9;
    double best_val_bpc  = m->best_val_bpc;
    double final_val_loss = 0.0, final_val_bpc = 0.0, final_val_ppl = 0.0;
    double last_train_loss = 0.0;
    double global_max_bn2 = 0.0;
    uint64_t run_steps = 0;
    uint64_t run_tokens = 0;

    printf("[WuBu v0.01 %s] Training %zu params (%uL, d=%u, H=%u x %s%u, ff=%u, ctx=%u) | Hive W=%d, B=%d (%zu tok/step)\n",
           m->cfg.euclidean_mode ? "EUCLID-BASELINE" : "NESTED-POINCARE",
           m->n_params, m->cfg.n_layers, m->cfg.d_model, m->cfg.n_heads,
           m->cfg.euclidean_mode ? "R^" : "B_c^",
           m->cfg.d_model / m->cfg.n_heads, m->cfg.d_ff, m->cfg.ctx_len,
           workers, batch, (size_t)batch * (size_t)m->cfg.ctx_len);
    fflush(stdout);

    for (int s = 0; s < tcfg->steps; s++) {
        if (tcfg->max_seconds > 0.0 && (now_sec() - t0) >= tcfg->max_seconds) break;

        HiveTrainCtx hctx;
        memset(&hctx, 0, sizeof(hctx));
        hctx.model      = m;
        hctx.train_data = train_data;
        hctx.train_len  = train_len;
        hctx.batch_size = batch;
        hctx.step_seed  = rng_next(&rng) ^ (m->step + 1u);
        hctx.active_loops = sample_active_loops(m, tcfg->stoch_loops, hctx.step_seed);

        double step_loss = 0.0;
        if (wubu_compute_hive_step(&hive, hive_v001_worker, &hctx, &step_loss) != 0) {
            wubu_compute_hive_destroy(&hive);
            return -1;
        }
        for (int w = 0; w < workers; w++) {
            if (hctx.max_bn2_per_worker[w] > global_max_bn2) global_max_bn2 = hctx.max_bn2_per_worker[w];
        }

        double lr = wubu_lr_warmup_cosine(s, tcfg->warmup_steps, tcfg->steps, tcfg->lr_max, tcfg->lr_min);
        uint64_t step_toks = (uint64_t)batch * (uint64_t)m->cfg.ctx_len;
        apply_adamw_update(m, hive.agg_grad, holo_c, lr, tcfg->weight_decay,
                           tcfg->grad_clip, tcfg->hclip_riem, step_toks, step_loss);
        run_steps++;
        run_tokens += step_toks;
        last_train_loss = step_loss;

        bool is_eval = (tcfg->eval_every > 0) &&
                       (((s + 1) % tcfg->eval_every == 0) || (s == 0) || (s + 1 == tcfg->steps));
        if (is_eval && val_data && val_len > (size_t)m->cfg.ctx_len + 1u) {
            WuBuV001EvalStats ev;
            if (wubu_v001_eval_bytes(m, val_data, val_len, tcfg->eval_batches > 0 ? tcfg->eval_batches : 48, &ev) == 0) {
                double el = now_sec() - t0;
                double tps = (el > 1e-6) ? ((double)run_tokens / el) : 0.0;
                final_val_loss = ev.loss;
                final_val_bpc  = ev.bpc;
                final_val_ppl  = ev.ppl;
                if (ev.bpc < best_val_bpc) {
                    best_val_bpc  = ev.bpc;
                    best_val_loss = ev.loss;
                    m->best_val_bpc = best_val_bpc;
                    if (tcfg->save_path) {
                        wubu_v001_save(m, tcfg->save_path, tcfg->save_opt_state);
                    }
                }
                printf("  step %5llu | tok %8llu | lr %.2e | tr %.4f | val %.4f (%.4f BPC, PPL %.2f) | %.0f tok/s | c=[",
                       (unsigned long long)m->step, (unsigned long long)m->tokens_seen,
                       lr, step_loss, ev.loss, ev.bpc, ev.ppl, tps);
                for (uint32_t l = 0; l < m->cfg.n_layers; l++) {
                    printf("%s%.3f", l ? "," : "", wubu_v001_layer_curvature(m, l));
                }
                printf("] | bn2=%.4f\n", ev.max_ball_norm2);
                fflush(stdout);
                if (tcfg->live_probes && s > 0) print_live_probe(m);
            }
        }
    }

    if (val_data && val_len > (size_t)m->cfg.ctx_len + 1u) {
        WuBuV001EvalStats ev;
        if (wubu_v001_eval_bytes(m, val_data, val_len, tcfg->eval_batches > 0 ? tcfg->eval_batches * 2 : 96, &ev) == 0) {
            final_val_loss = ev.loss;
            final_val_bpc  = ev.bpc;
            final_val_ppl  = ev.ppl;
            if (ev.bpc < best_val_bpc) {
                best_val_bpc  = ev.bpc;
                best_val_loss = ev.loss;
                m->best_val_bpc = best_val_bpc;
            }
        }
    }
    if (tcfg->save_path) {
        wubu_v001_save(m, tcfg->save_path, tcfg->save_opt_state);
    }

    double elapsed = now_sec() - t0;
    if (out_stats) {
        memset(out_stats, 0, sizeof(*out_stats));
        out_stats->steps_done       = run_steps;
        out_stats->total_tokens     = run_tokens;
        out_stats->elapsed_sec      = elapsed;
        out_stats->tok_per_sec      = (elapsed > 1e-6) ? ((double)run_tokens / elapsed) : 0.0;
        out_stats->final_train_loss = last_train_loss;
        out_stats->best_val_loss    = (best_val_loss < 1e8) ? best_val_loss : final_val_loss;
        out_stats->best_val_bpc     = (best_val_bpc  < 1e8) ? best_val_bpc  : final_val_bpc;
        out_stats->best_val_ppl     = exp(out_stats->best_val_loss < 40.0 ? out_stats->best_val_loss : 40.0);
        out_stats->final_val_loss   = final_val_loss;
        out_stats->final_val_bpc    = final_val_bpc;
        out_stats->final_val_ppl    = final_val_ppl;
        out_stats->max_ball_norm2   = global_max_bn2;
        for (uint32_t l = 0; l < m->cfg.n_layers; l++) {
            out_stats->curvatures[l] = wubu_v001_layer_curvature(m, l);
        }
    }

    wubu_compute_hive_destroy(&hive);
    return 0;
}

/* ---------------- Zero-Download Bounded-RAM Streaming Pretraining ---------------- */
int wubu_v001_train_stream(WuBuV001Model *m,
                           FILE *stream_in,
                           size_t ring_bytes,
                           const uint8_t *val_data, size_t val_len,
                           const WuBuV001TrainConfig *tcfg,
                           WuBuV001TrainStats *out_stats)
{
    if (!m || !stream_in || !tcfg) return -1;
    const size_t min_ring = (size_t)m->cfg.ctx_len * 4u + 1024u;
    if (ring_bytes < min_ring) ring_bytes = 256u * 1024u;

    WuBuBudgetSet bs;
    wubu_budget_init(&bs);
    WuBuNamedBudget *rb = wubu_budget_declare(&bs, "stream_ring", ring_bytes);
    uint8_t *ring = (uint8_t *)malloc(ring_bytes);
    if (!ring) return -1;
    wubu_budget_charge(rb, ring_bytes);
    if (wubu_budget_any_over(&bs)) {
        free(ring);
        return -1;
    }

    if (!m->opt_m) m->opt_m = (float *)calloc(m->n_params, sizeof(float));
    if (!m->opt_v) m->opt_v = (float *)calloc(m->n_params, sizeof(float));
    if (!m->opt_m || !m->opt_v) { free(ring); return -1; }

    int workers = (tcfg->num_workers > 0) ? tcfg->num_workers : 4;
    if (workers > 64) workers = 64;
    int batch = (tcfg->batch_size > 0) ? tcfg->batch_size : (workers * 2);

    size_t fill = fread(ring, 1, ring_bytes, stream_in);
    uint64_t total_stream_bytes = (uint64_t)fill;
    if (fill <= (size_t)m->cfg.ctx_len + 1u) {
        free(ring);
        return -1;
    }

    WuBuComputeHive hive;
    if (wubu_compute_hive_init(&hive, workers, m->n_params) != 0) {
        free(ring);
        return -1;
    }

    WuBuHoloGrad holo_c[WUBU_V001_MAX_LAYERS];
    wubu_holo_zero(holo_c, WUBU_V001_MAX_LAYERS);

    const double t0 = now_sec();
    uint64_t rng = tcfg->seed ? tcfg->seed : 0x20261224ULL;
    size_t write_pos = fill % ring_bytes;
    bool eof_hit = feof(stream_in) != 0;

    double best_val_loss = 1e9;
    double best_val_bpc  = m->best_val_bpc;
    double final_val_loss = 0.0, final_val_bpc = 0.0, final_val_ppl = 0.0;
    double last_train_loss = 0.0;
    double global_max_bn2 = 0.0;
    uint64_t run_steps = 0;
    uint64_t run_tokens = 0;

    printf("[WuBu v0.01 STREAM] Zero-download bounded ring=%zu KB (budget=%zu/%zu B) | Hive W=%d, B=%d\n",
           ring_bytes / 1024u, rb->used, rb->limit, workers, batch);
    fflush(stdout);

    const size_t pull_per_step = (size_t)batch * (size_t)m->cfg.ctx_len;

    for (int s = 0; s < tcfg->steps; s++) {
        if (tcfg->max_seconds > 0.0 && (now_sec() - t0) >= tcfg->max_seconds) break;

        if (s > 0 && !eof_hit) {
            size_t want = pull_per_step;
            if (want > ring_bytes) want = ring_bytes;
            size_t got_total = 0;
            while (got_total < want) {
                size_t chunk = ring_bytes - write_pos;
                if (chunk > want - got_total) chunk = want - got_total;
                size_t n = fread(ring + write_pos, 1, chunk, stream_in);
                if (n == 0) { eof_hit = true; break; }
                write_pos = (write_pos + n) % ring_bytes;
                if (fill < ring_bytes) {
                    fill += n;
                    if (fill > ring_bytes) fill = ring_bytes;
                }
                got_total += n;
                total_stream_bytes += (uint64_t)n;
            }
        }

        HiveTrainCtx hctx;
        memset(&hctx, 0, sizeof(hctx));
        hctx.model      = m;
        hctx.train_data = ring;
        hctx.train_len  = fill;
        hctx.batch_size = batch;
        hctx.step_seed  = rng_next(&rng) ^ (m->step + 1u);
        hctx.active_loops = sample_active_loops(m, tcfg->stoch_loops, hctx.step_seed);

        double step_loss = 0.0;
        if (wubu_compute_hive_step(&hive, hive_v001_worker, &hctx, &step_loss) != 0) {
            wubu_compute_hive_destroy(&hive);
            free(ring);
            return -1;
        }
        for (int w = 0; w < workers; w++) {
            if (hctx.max_bn2_per_worker[w] > global_max_bn2) global_max_bn2 = hctx.max_bn2_per_worker[w];
        }

        double lr = wubu_lr_warmup_cosine(s, tcfg->warmup_steps, tcfg->steps, tcfg->lr_max, tcfg->lr_min);
        uint64_t step_toks = (uint64_t)batch * (uint64_t)m->cfg.ctx_len;
        apply_adamw_update(m, hive.agg_grad, holo_c, lr, tcfg->weight_decay,
                           tcfg->grad_clip, tcfg->hclip_riem, step_toks, step_loss);
        run_steps++;
        run_tokens += step_toks;
        last_train_loss = step_loss;

        bool is_eval = (tcfg->eval_every > 0) &&
                       (((s + 1) % tcfg->eval_every == 0) || (s == 0) || (s + 1 == tcfg->steps));
        if (is_eval) {
            double el = now_sec() - t0;
            double tps = (el > 1e-6) ? ((double)run_tokens / el) : 0.0;
            if (val_data && val_len > (size_t)m->cfg.ctx_len + 1u) {
                WuBuV001EvalStats ev;
                if (wubu_v001_eval_bytes(m, val_data, val_len, tcfg->eval_batches > 0 ? tcfg->eval_batches : 48, &ev) == 0) {
                    final_val_loss = ev.loss;
                    final_val_bpc  = ev.bpc;
                    final_val_ppl  = ev.ppl;
                    if (ev.bpc < best_val_bpc) {
                        best_val_bpc  = ev.bpc;
                        best_val_loss = ev.loss;
                        m->best_val_bpc = best_val_bpc;
                        if (tcfg->save_path) wubu_v001_save(m, tcfg->save_path, tcfg->save_opt_state);
                    }
                    printf("  [stream] step %5llu | tok %8llu | streamed %7.1f KB | lr %.2e | tr %.4f | val %.4f (%.4f BPC) | %.0f tok/s | bn2=%.4f\n",
                           (unsigned long long)m->step, (unsigned long long)m->tokens_seen,
                           (double)total_stream_bytes / 1024.0, lr, step_loss, ev.loss, ev.bpc, tps, global_max_bn2);
                    fflush(stdout);
                    if (tcfg->live_probes && s > 0) print_live_probe(m);
                }
            } else {
                printf("  [stream] step %5llu | tok %8llu | streamed %7.1f KB | lr %.2e | tr %.4f | %.0f tok/s | bn2=%.4f\n",
                       (unsigned long long)m->step, (unsigned long long)m->tokens_seen,
                       (double)total_stream_bytes / 1024.0, lr, step_loss, tps, global_max_bn2);
                fflush(stdout);
                if (tcfg->live_probes && s > 0) print_live_probe(m);
            }
        }
    }

    if (tcfg->save_path) wubu_v001_save(m, tcfg->save_path, tcfg->save_opt_state);

    double elapsed = now_sec() - t0;
    if (out_stats) {
        memset(out_stats, 0, sizeof(*out_stats));
        out_stats->steps_done        = run_steps;
        out_stats->total_tokens      = run_tokens;
        out_stats->stream_bytes_read = total_stream_bytes;
        out_stats->ring_budget_bytes = ring_bytes;
        out_stats->elapsed_sec       = elapsed;
        out_stats->tok_per_sec       = (elapsed > 1e-6) ? ((double)run_tokens / elapsed) : 0.0;
        out_stats->final_train_loss  = last_train_loss;
        out_stats->best_val_loss     = (best_val_loss < 1e8) ? best_val_loss : final_val_loss;
        out_stats->best_val_bpc      = (best_val_bpc  < 1e8) ? best_val_bpc  : final_val_bpc;
        out_stats->best_val_ppl      = exp(out_stats->best_val_loss < 40.0 ? out_stats->best_val_loss : 40.0);
        out_stats->final_val_loss    = final_val_loss;
        out_stats->final_val_bpc     = final_val_bpc;
        out_stats->final_val_ppl     = final_val_ppl;
        out_stats->max_ball_norm2    = global_max_bn2;
        for (uint32_t l = 0; l < m->cfg.n_layers; l++) {
            out_stats->curvatures[l] = wubu_v001_layer_curvature(m, l);
        }
    }

    wubu_budget_release(rb, ring_bytes);
    wubu_compute_hive_destroy(&hive);
    free(ring);
    return 0;
}

/* ---------------- Live Online Adaptation (--live) ---------------- */
int wubu_v001_adapt_online(WuBuV001Model *m,
                           const uint8_t *text,
                           size_t text_len,
                           int adapt_steps,
                           double lr,
                           double *out_bpc_before,
                           double *out_bpc_after,
                           double *out_max_ball_norm2)
{
    if (!m || !text || text_len < 3u || adapt_steps <= 0) return -1;
    if (!m->opt_m) m->opt_m = (float *)calloc(m->n_params, sizeof(float));
    if (!m->opt_v) m->opt_v = (float *)calloc(m->n_params, sizeof(float));
    double *grad = (double *)calloc(m->n_params, sizeof(double));
    if (!m->opt_m || !m->opt_v || !grad) { free(grad); return -1; }

    size_t T = m->cfg.ctx_len;
    if (text_len <= T + 1u) T = text_len - 1u;

    double bn2 = 0.0, max_bn2 = 0.0;
    double loss_before = seq_forward_backward_impl(m, text, T,
                                                   effective_loops(&m->cfg),
                                                   NULL, 0.0, &bn2, NULL);
    if (bn2 > max_bn2) max_bn2 = bn2;
    if (out_bpc_before) *out_bpc_before = loss_before / log(2.0);

    for (int s = 0; s < adapt_steps; s++) {
        memset(grad, 0, m->n_params * sizeof(double));
        double step_loss = wubu_v001_seq_forward_backward(m, text, T, grad, &bn2);
        if (bn2 > max_bn2) max_bn2 = bn2;
        apply_adamw_update(m, grad, NULL, lr, 0.0, 1.0, 2.0, (uint64_t)T, step_loss);
    }

    double loss_after = seq_forward_backward_impl(m, text, T,
                                                  effective_loops(&m->cfg),
                                                  NULL, 0.0, &bn2, NULL);
    if (bn2 > max_bn2) max_bn2 = bn2;
    if (out_bpc_after) *out_bpc_after = loss_after / log(2.0);
    if (out_max_ball_norm2) *out_max_ball_norm2 = max_bn2;

    free(grad);
    return 0;
}

/* ---------------- Stateful O(1)-per-token Recurrent Inference ---------------- */
int wubu_v001_state_init(WuBuV001State *st, const WuBuV001Config *cfg)
{
    if (!st || !cfg) return -1;
    memset(st, 0, sizeof(*st));
    st->cfg = *cfg;
    size_t D = cfg->d_model;
    size_t F = cfg->d_ff;
    uint32_t phys[WUBU_V001_MAX_LAYERS * WUBU_V001_MAX_LOOPS];
    uint8_t  inj[WUBU_V001_MAX_LAYERS * WUBU_V001_MAX_LOOPS];
    size_t prelude_slot = 0u, mid_step = 0u;
    size_t S = build_loop_schedule(cfg->n_layers, effective_loops(cfg),
                                   phys, inj, &prelude_slot, &mid_step);
    (void)prelude_slot;
    (void)mid_step;

    st->n_state_slots = S;
    st->h_state    = (float *)calloc(S * D, sizeof(float));
    st->conv_state = (float *)calloc(S * (WUBU_V001_CONV_K - 1u) * D, sizeof(float));
    st->scratch    = (float *)calloc(7u * D + 2u * F, sizeof(float));
    if (!st->h_state || !st->conv_state || !st->scratch) {
        wubu_v001_state_free(st);
        return -1;
    }
    return 0;
}

void wubu_v001_state_reset(WuBuV001State *st)
{
    if (!st) return;
    size_t slots = st->n_state_slots ? st->n_state_slots : (size_t)st->cfg.n_layers;
    if (st->h_state) {
        memset(st->h_state, 0, slots * (size_t)st->cfg.d_model * sizeof(float));
    }
    if (st->conv_state) {
        memset(st->conv_state, 0, slots * (WUBU_V001_CONV_K - 1u) * (size_t)st->cfg.d_model * sizeof(float));
    }
}

void wubu_v001_state_free(WuBuV001State *st)
{
    if (!st) return;
    free(st->h_state);
    free(st->conv_state);
    free(st->scratch);
    memset(st, 0, sizeof(*st));
}

#if defined(__AVX2__) && defined(__FMA__)
static inline float hsum256_ps(__m256 v)
{
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s  = _mm_add_ps(lo, hi);
    __m128 sh = _mm_movehdup_ps(s);
    s = _mm_add_ps(s, sh);
    sh = _mm_movehl_ps(sh, s);
    s = _mm_add_ss(s, sh);
    return _mm_cvtss_f32(s);
}
#endif

static void matvec_f32(const float *W, const float *x, float *y, size_t rows, size_t cols)
{
#if defined(__AVX2__) && defined(__FMA__)
    size_t r = 0;
    for (; r + 3u < rows; r += 4u) {
        const float *w0 = W + (r + 0u) * cols;
        const float *w1 = W + (r + 1u) * cols;
        const float *w2 = W + (r + 2u) * cols;
        const float *w3 = W + (r + 3u) * cols;
        __m256 a0 = _mm256_setzero_ps();
        __m256 a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps();
        __m256 a3 = _mm256_setzero_ps();
        size_t c = 0;
        for (; c + 7u < cols; c += 8u) {
            __m256 xv = _mm256_loadu_ps(x + c);
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(w0 + c), xv, a0);
            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(w1 + c), xv, a1);
            a2 = _mm256_fmadd_ps(_mm256_loadu_ps(w2 + c), xv, a2);
            a3 = _mm256_fmadd_ps(_mm256_loadu_ps(w3 + c), xv, a3);
        }
        float s0 = hsum256_ps(a0), s1 = hsum256_ps(a1), s2 = hsum256_ps(a2), s3 = hsum256_ps(a3);
        for (; c < cols; c++) {
            float xv = x[c];
            s0 += w0[c] * xv; s1 += w1[c] * xv; s2 += w2[c] * xv; s3 += w3[c] * xv;
        }
        y[r + 0u] = s0; y[r + 1u] = s1; y[r + 2u] = s2; y[r + 3u] = s3;
    }
    for (; r < rows; r++) {
        const float *wr = W + r * cols;
        __m256 a0 = _mm256_setzero_ps();
        size_t c = 0;
        for (; c + 7u < cols; c += 8u) a0 = _mm256_fmadd_ps(_mm256_loadu_ps(wr + c), _mm256_loadu_ps(x + c), a0);
        float acc = hsum256_ps(a0);
        for (; c < cols; c++) acc += wr[c] * x[c];
        y[r] = acc;
    }
#else
    for (size_t r = 0; r < rows; r++) {
        const float *wr = W + r * cols;
        float acc = 0.0f;
        for (size_t c = 0; c < cols; c++) acc += wr[c] * x[c];
        y[r] = acc;
    }
#endif
}

void wubu_v001_step_token(const WuBuV001Model *m, WuBuV001State *st,
                          uint8_t tok, float *out_logits_256)
{
    const size_t L  = m->cfg.n_layers;
    const size_t D  = m->cfg.d_model;
    const size_t H  = m->cfg.n_heads;
    const size_t DH = D / H;
    const size_t F  = m->cfg.d_ff;
    const size_t V  = m->cfg.vocab_size;
    const bool   euc = (m->cfg.euclidean_mode != 0u);

    uint32_t phys_layer[WUBU_V001_MAX_LAYERS * WUBU_V001_MAX_LOOPS];
    uint8_t  do_inject[WUBU_V001_MAX_LAYERS * WUBU_V001_MAX_LOOPS];
    size_t prelude_slot = 0u, mid_step = 0u;
    uint32_t K = effective_loops(&m->cfg);
    size_t S = build_loop_schedule((uint32_t)L, K, phys_layer, do_inject,
                                   &prelude_slot, &mid_step);
    while (S > st->n_state_slots && K > 1u) {
        K--;
        S = build_loop_schedule((uint32_t)L, K, phys_layer, do_inject,
                                &prelude_slot, &mid_step);
    }

    float *x         = st->scratch;
    float *xn        = x  + D;
    float *xc        = xn + D;
    float *u         = xc + D;
    float *a         = u  + D;
    float *gate      = a  + D;
    float *up        = gate + F;
    float *x_prelude = up + F;
    float *x_mid     = x_prelude + D;

    memcpy(x, m->params + m->off_emb + (size_t)tok * D, D * sizeof(float));
    if (prelude_slot == 0u) memcpy(x_prelude, x, D * sizeof(float));

    for (size_t s = 0; s < S; s++) {
        const size_t l = (size_t)phys_layer[s];
        const float *lp = m->params + m->off_layers + l * m->layer_stride;
        const float *ln1     = lp + m->lo_ln1;
        const float *conv_w  = lp + m->lo_conv_w;
        const float *conv_b  = lp + m->lo_conv_b;
        const float *w_in    = lp + m->lo_w_in;
        const float *w_decay = lp + m->lo_w_decay;
        const float *b_decay = lp + m->lo_b_decay;
        const float *w_out   = lp + m->lo_w_out;
        const double c       = curvature_from_alpha_layer(&m->cfg, (double)lp[m->lo_alpha_c], (uint32_t)l);
        const double sqrt_c  = sqrt(c);
        const float *ln2     = lp + m->lo_ln2;
        const float *w_gate  = lp + m->lo_w_gate;
        const float *w_up    = lp + m->lo_w_up;
        const float *w_down  = lp + m->lo_w_down;
        float *hl            = st->h_state + s * D;
        float *cs            = st->conv_state + s * (WUBU_V001_CONV_K - 1u) * D;

        if (do_inject[s]) {
            for (size_t j = 0; j < D; j++) {
                xn[j] = x[j] + m->cfg.loop_alpha * x_prelude[j];
            }
            rmsnorm_unit_fwd(xn, x, NULL, 1u, D);
        }

        rmsnorm_fwd(x, ln1, xn, NULL, 1, D);
        for (size_t j = 0; j < D; j++) {
            const float *wj = conv_w + j * WUBU_V001_CONV_K;
            double z = (double)conv_b[j]
                     + (double)wj[0] * (double)xn[j]
                     + (double)wj[1] * (double)cs[0 * D + j]
                     + (double)wj[2] * (double)cs[1 * D + j]
                     + (double)wj[3] * (double)cs[2 * D + j];
            xc[j] = (float)((double)xn[j] + z * sigmoid_d(z));
            cs[2 * D + j] = cs[1 * D + j];
            cs[1 * D + j] = cs[0 * D + j];
            cs[0 * D + j] = xn[j];
        }
        matvec_f32(w_in,    xc, u, D, D);
        matvec_f32(w_decay, xc, a, D, D);

        if (euc) {
            for (size_t j = 0; j < D; j++) {
                double aj = sigmoid_d((double)a[j] + (double)b_decay[j]);
                double zj = aj * (double)hl[j] + (1.0 - aj) * (double)u[j];
                hl[j] = (float)tanh(zj);
            }
        } else {
            const double inv_dh = 1.0 / (double)DH;
            for (size_t h = 0; h < H; h++) {
                const size_t base = h * DH;
                double p_vec[32], w_vec[32], q_vec[32], h_vec[32];
                double r_sum = 0.0, pn2 = 0.0, u_n2 = 0.0;
                for (size_t j = 0; j < DH; j++) {
                    double aj = sigmoid_d((double)a[base + j] + (double)b_decay[base + j]);
                    double uj = (double)u[base + j];
                    r_sum += aj;
                    u_n2  += uj * uj;
                    double pv = (double)hl[base + j];
                    pn2 += pv * pv;
                }
                double r = r_sum * inv_dh;
                if (pn2 > 0.0) {
                    double s = sqrt_c * sqrt(pn2);
                    if (s > 1.0 - 1e-7) s = 1.0 - 1e-7;
                    double lam = (s >= 1e-6) ? (tanh(r * atanh(s)) / s)
                                             : (r + (r * (1.0 - r * r) / 3.0) * (s * s));
                    for (size_t j = 0; j < DH; j++) p_vec[j] = lam * (double)hl[base + j];
                } else {
                    for (size_t j = 0; j < DH; j++) p_vec[j] = 0.0;
                }
                const double tangent_beta = (double)m->cfg.tangent_beta;
                double inv_us = 1.0 / sqrt(1.0 + c * tangent_beta * u_n2);
                double one_m_r = 1.0 - r;
                for (size_t j = 0; j < DH; j++) {
                    w_vec[j] = one_m_r * ((double)u[base + j] * inv_us);
                }
                wubu_exp_map_zero(c, w_vec, q_vec, DH);
                wubu_mobius_add(c, p_vec, q_vec, h_vec, DH);
                for (size_t j = 0; j < DH; j++) hl[base + j] = (float)h_vec[j];
            }
        }

        if (euc) {
            matvec_f32(w_out, hl, u, D, D);
        } else {
            for (size_t h = 0; h < H; h++) {
                const size_t base = h * DH;
                double hn2 = 0.0;
                for (size_t j = 0; j < DH; j++) hn2 += (double)hl[base + j] * (double)hl[base + j];
                double f = 1.0 + c * hn2;
                for (size_t j = 0; j < DH; j++) a[base + j] = (float)(f * (double)hl[base + j]);
            }
            matvec_f32(w_out, a, u, D, D);
        }
        for (size_t j = 0; j < D; j++) x[j] += u[j];

        rmsnorm_fwd(x, ln2, xn, NULL, 1, D);
        matvec_f32(w_gate, xn, gate, F, D);
        matvec_f32(w_up,   xn, up,   F, D);
        for (size_t j = 0; j < F; j++) {
            double gv = (double)gate[j];
            gate[j] = (float)(gv * sigmoid_d(gv) * (double)up[j]);
        }
        matvec_f32(w_down, gate, u, D, F);
        for (size_t j = 0; j < D; j++) x[j] += u[j];

        if (s + 1u == prelude_slot) memcpy(x_prelude, x, D * sizeof(float));
        if (s == mid_step) memcpy(x_mid, x, D * sizeof(float));
    }

    const float *ln_f = m->params + m->off_ln_f;
    const float *lm_w = m->params + m->off_lm_w;
    const float *lm_b = m->params + m->off_lm_b;

    rmsnorm_fwd(x, ln_f, xn, NULL, 1, D);
    matvec_f32(lm_w, xn, out_logits_256, V, D);
    for (size_t v = 0; v < V; v++) out_logits_256[v] += lm_b[v];

    if (K >= 2u && m->cfg.contrastive_gamma > 0.0f) {
        float mid_logits[WUBU_V001_VOCAB];
        rmsnorm_fwd(x_mid, ln_f, xn, NULL, 1, D);
        matvec_f32(lm_w, xn, mid_logits, V, D);
        for (size_t v = 0; v < V; v++) mid_logits[v] += lm_b[v];
        const float gamma = m->cfg.contrastive_gamma;
        for (size_t v = 0; v < V; v++) {
            out_logits_256[v] = (1.0f + gamma) * out_logits_256[v] - gamma * mid_logits[v];
        }
    }
}

typedef struct { int idx; double p; } ProbPair;
static int cmp_prob_desc(const void *a, const void *b)
{
    double pa = ((const ProbPair *)a)->p;
    double pb = ((const ProbPair *)b)->p;
    return (pb > pa) - (pb < pa);
}

static uint8_t sample_logits(const float *logits, double temp, double top_p, uint64_t *rng)
{
    if (temp <= 1e-6) {
        int best = 0;
        for (int i = 1; i < 256; i++) if (logits[i] > logits[best]) best = i;
        return (uint8_t)best;
    }
    double mx = -1e30;
    for (int i = 0; i < 256; i++) {
        double v = (double)logits[i] / temp;
        if (v > mx) mx = v;
    }
    ProbPair pairs[256];
    double sum = 0.0;
    for (int i = 0; i < 256; i++) {
        double e = exp((double)logits[i] / temp - mx);
        pairs[i].idx = i;
        pairs[i].p   = e;
        sum += e;
    }
    for (int i = 0; i < 256; i++) pairs[i].p /= sum;
    if (top_p > 0.0 && top_p < 1.0) {
        qsort(pairs, 256, sizeof(ProbPair), cmp_prob_desc);
        double cum = 0.0;
        int keep = 0;
        for (int i = 0; i < 256; i++) {
            cum += pairs[i].p;
            keep = i + 1;
            if (cum >= top_p) break;
        }
        double r = rng_uniform(rng) * cum;
        double acc = 0.0;
        for (int i = 0; i < keep; i++) {
            acc += pairs[i].p;
            if (r <= acc) return (uint8_t)pairs[i].idx;
        }
        return (uint8_t)pairs[keep - 1].idx;
    }
    double r = rng_uniform(rng);
    double acc = 0.0;
    for (int i = 0; i < 256; i++) {
        acc += pairs[i].p;
        if (r <= acc) return (uint8_t)pairs[i].idx;
    }
    return (uint8_t)pairs[255].idx;
}

int wubu_v001_generate(const WuBuV001Model *m,
                       const char *prompt,
                       int max_new_tokens,
                       double temperature,
                       double top_p,
                       uint64_t seed,
                       char *out_buf,
                       size_t out_buf_cap,
                       double *out_tok_per_sec)
{
    if (!m || !prompt || !out_buf || out_buf_cap == 0) return -1;
    WuBuV001State st;
    if (wubu_v001_state_init(&st, &m->cfg) != 0) return -1;

    float logits[256];
    size_t plen = strlen(prompt);
    size_t out_len = 0;
    uint64_t rng = seed ? seed : 42ULL;

    double t0 = now_sec();
    size_t total_steps = 0;

    if (plen == 0) {
        wubu_v001_step_token(m, &st, (uint8_t)'\n', logits);
        total_steps++;
    } else {
        for (size_t i = 0; i < plen; i++) {
            wubu_v001_step_token(m, &st, (uint8_t)prompt[i], logits);
            total_steps++;
            if (out_len + 1 < out_buf_cap) out_buf[out_len++] = prompt[i];
        }
    }

    for (int i = 0; i < max_new_tokens; i++) {
        uint8_t next_tok = sample_logits(logits, temperature, top_p, &rng);
        if (out_len + 1 < out_buf_cap) out_buf[out_len++] = (char)next_tok;
        wubu_v001_step_token(m, &st, next_tok, logits);
        total_steps++;
    }
    out_buf[out_len] = '\0';
    double dt = now_sec() - t0;
    if (out_tok_per_sec) *out_tok_per_sec = (dt > 1e-9) ? ((double)total_steps / dt) : 0.0;

    wubu_v001_state_free(&st);
    return 0;
}

/* ---------------- Atomic .wubu Binary Checkpoint Format (WUBU0001 + FNV-1a) ---------------- */
/* ---------------- Self-Describing .wubu Format (KV Metadata + Named Tensors + Warm-Start) ---------------- */
typedef enum {
    WUBU_KV_U32 = 1u,
    WUBU_KV_F32 = 2u,
    WUBU_KV_F64 = 3u,
    WUBU_KV_STR = 4u
} WuBuKvType;

typedef struct {
    char     magic[8];        /* "WUBU0001" */
    uint32_t n_kv;
    uint32_t n_tensors;
    uint64_t step;
    uint64_t tokens_seen;
    double   best_val_bpc;
    double   last_train_loss;
    uint64_t fnv1a_checksum;  /* FNV-1a over header (with checksum=0) + KV section + Named Tensor section */
} WuBuSelfDescHeader;

typedef struct {
    char    name[64];
    float  *ptr;
    size_t  n_elems;
    bool    is_opt;
    bool    loaded;
} WuBuTensorRef;

typedef struct {
    uint8_t *data;
    size_t   len;
    size_t   cap;
} WuBuByteBuf;

static int bb_append(WuBuByteBuf *b, const void *src, size_t n)
{
    if (n == 0u) return 0;
    if (b->len + n > b->cap) {
        size_t new_cap = b->cap ? b->cap * 2u : 4096u;
        while (new_cap < b->len + n) new_cap *= 2u;
        uint8_t *p = (uint8_t *)realloc(b->data, new_cap);
        if (!p) return -1;
        b->data = p;
        b->cap  = new_cap;
    }
    memcpy(b->data + b->len, src, n);
    b->len += n;
    return 0;
}

static int bb_append_kv(WuBuByteBuf *b, const char *key, WuBuKvType type,
                        const void *val, uint32_t val_len, uint32_t *kv_count)
{
    uint32_t klen = (uint32_t)strlen(key);
    uint32_t t    = (uint32_t)type;
    if (bb_append(b, &klen, sizeof(klen)) != 0) return -1;
    if (bb_append(b, key, klen) != 0) return -1;
    if (bb_append(b, &t, sizeof(t)) != 0) return -1;
    if (bb_append(b, &val_len, sizeof(val_len)) != 0) return -1;
    if (bb_append(b, val, val_len) != 0) return -1;
    (*kv_count)++;
    return 0;
}

static size_t collect_model_tensors(WuBuV001Model *m, bool include_opt,
                                    WuBuTensorRef *out, size_t cap)
{
    const size_t V = m->cfg.vocab_size;
    const size_t D = m->cfg.d_model;
    const size_t F = m->cfg.d_ff;
    const size_t L = m->cfg.n_layers;
    size_t n = 0u;

    #define ADD_TENSOR(tname, offset, nelems) do { \
        if (n < cap) { \
            snprintf(out[n].name, sizeof(out[n].name), "%s", (tname)); \
            out[n].ptr     = m->params + (offset); \
            out[n].n_elems = (nelems); \
            out[n].is_opt  = false; \
            out[n].loaded  = false; \
            n++; \
        } \
    } while (0)

    ADD_TENSOR("tok_emb", m->off_emb,  V * D);
    ADD_TENSOR("ln_f",    m->off_ln_f, D);
    ADD_TENSOR("lm_head", m->off_lm_w, V * D);
    ADD_TENSOR("lm_bias", m->off_lm_b, V);

    for (size_t l = 0; l < L; l++) {
        size_t base = m->off_layers + l * m->layer_stride;
        char nm[64];
        snprintf(nm, sizeof(nm), "L%zu.ln1",     l); ADD_TENSOR(nm, base + m->lo_ln1,     D);
        snprintf(nm, sizeof(nm), "L%zu.conv_w",  l); ADD_TENSOR(nm, base + m->lo_conv_w,  D * WUBU_V001_CONV_K);
        snprintf(nm, sizeof(nm), "L%zu.conv_b",  l); ADD_TENSOR(nm, base + m->lo_conv_b,  D);
        snprintf(nm, sizeof(nm), "L%zu.w_in",    l); ADD_TENSOR(nm, base + m->lo_w_in,    D * D);
        snprintf(nm, sizeof(nm), "L%zu.w_decay", l); ADD_TENSOR(nm, base + m->lo_w_decay, D * D);
        snprintf(nm, sizeof(nm), "L%zu.b_decay", l); ADD_TENSOR(nm, base + m->lo_b_decay, D);
        snprintf(nm, sizeof(nm), "L%zu.w_out",   l); ADD_TENSOR(nm, base + m->lo_w_out,   D * D);
        snprintf(nm, sizeof(nm), "L%zu.c_raw",   l); ADD_TENSOR(nm, base + m->lo_alpha_c, 1u);
        snprintf(nm, sizeof(nm), "L%zu.ln2",     l); ADD_TENSOR(nm, base + m->lo_ln2,     D);
        snprintf(nm, sizeof(nm), "L%zu.w_gate",  l); ADD_TENSOR(nm, base + m->lo_w_gate,  F * D);
        snprintf(nm, sizeof(nm), "L%zu.w_up",    l); ADD_TENSOR(nm, base + m->lo_w_up,    F * D);
        snprintf(nm, sizeof(nm), "L%zu.w_down",  l); ADD_TENSOR(nm, base + m->lo_w_down,  D * F);
    }
    #undef ADD_TENSOR

    const size_t n_weights = n;
    if (include_opt && m->opt_m && m->opt_v) {
        for (size_t i = 0; i < n_weights && n + 2u <= cap; i++) {
            size_t off = (size_t)(out[i].ptr - m->params);
            snprintf(out[n].name, sizeof(out[n].name), "opt.m.%s", out[i].name);
            out[n].ptr     = m->opt_m + off;
            out[n].n_elems = out[i].n_elems;
            out[n].is_opt  = true;
            out[n].loaded  = false;
            n++;

            snprintf(out[n].name, sizeof(out[n].name), "opt.v.%s", out[i].name);
            out[n].ptr     = m->opt_v + off;
            out[n].n_elems = out[i].n_elems;
            out[n].is_opt  = true;
            out[n].loaded  = false;
            n++;
        }
    }
    return n;
}

int wubu_v001_save(const WuBuV001Model *m, const char *path, bool include_opt_state)
{
    if (!m || !m->params || !path) return -1;

    const bool has_opt = include_opt_state && (m->opt_m != NULL) && (m->opt_v != NULL);
    const size_t max_tensors = 3u * (4u + 12u * (size_t)m->cfg.n_layers);
    WuBuTensorRef *refs = (WuBuTensorRef *)calloc(max_tensors, sizeof(WuBuTensorRef));
    if (!refs) return -1;

    /* collect_model_tensors only reads ptrs when saving */
    size_t n_tensors = collect_model_tensors((WuBuV001Model *)m, has_opt, refs, max_tensors);

    WuBuByteBuf payload;
    memset(&payload, 0, sizeof(payload));
    uint32_t n_kv = 0u;
    uint32_t opt_flag = has_opt ? 1u : 0u;
    const char *fmt_str = "wubu_v0.01_selfdesc";

    int err = 0;
    err |= bb_append_kv(&payload, "format",            WUBU_KV_STR, fmt_str,                 (uint32_t)strlen(fmt_str), &n_kv);
    err |= bb_append_kv(&payload, "n_layers",          WUBU_KV_U32, &m->cfg.n_layers,        4u, &n_kv);
    err |= bb_append_kv(&payload, "d_model",           WUBU_KV_U32, &m->cfg.d_model,         4u, &n_kv);
    err |= bb_append_kv(&payload, "n_heads",           WUBU_KV_U32, &m->cfg.n_heads,         4u, &n_kv);
    err |= bb_append_kv(&payload, "d_ff",              WUBU_KV_U32, &m->cfg.d_ff,            4u, &n_kv);
    err |= bb_append_kv(&payload, "vocab_size",        WUBU_KV_U32, &m->cfg.vocab_size,      4u, &n_kv);
    err |= bb_append_kv(&payload, "ctx_len",           WUBU_KV_U32, &m->cfg.ctx_len,         4u, &n_kv);
    err |= bb_append_kv(&payload, "euclidean_mode",    WUBU_KV_U32, &m->cfg.euclidean_mode,  4u, &n_kv);
    err |= bb_append_kv(&payload, "n_loops",           WUBU_KV_U32, &m->cfg.n_loops,         4u, &n_kv);
    err |= bb_append_kv(&payload, "loop_alpha",        WUBU_KV_F32, &m->cfg.loop_alpha,      4u, &n_kv);
    err |= bb_append_kv(&payload, "contrastive_gamma", WUBU_KV_F32, &m->cfg.contrastive_gamma, 4u, &n_kv);
    err |= bb_append_kv(&payload, "lambda_conf",       WUBU_KV_F32, &m->cfg.lambda_conf,     4u, &n_kv);
    err |= bb_append_kv(&payload, "tangent_beta",      WUBU_KV_F32, &m->cfg.tangent_beta,    4u, &n_kv);
    err |= bb_append_kv(&payload, "c_min_base",        WUBU_KV_F32, &m->cfg.c_min_base,      4u, &n_kv);
    err |= bb_append_kv(&payload, "c_min_ratio",       WUBU_KV_F32, &m->cfg.c_min_ratio,     4u, &n_kv);
    err |= bb_append_kv(&payload, "has_opt_state",     WUBU_KV_U32, &opt_flag,               4u, &n_kv);

    for (size_t i = 0; i < n_tensors && err == 0; i++) {
        uint32_t nlen = (uint32_t)strlen(refs[i].name);
        uint64_t nel  = (uint64_t)refs[i].n_elems;
        err |= bb_append(&payload, &nlen, sizeof(nlen));
        err |= bb_append(&payload, refs[i].name, nlen);
        err |= bb_append(&payload, &nel, sizeof(nel));
        err |= bb_append(&payload, refs[i].ptr, refs[i].n_elems * sizeof(float));
    }
    free(refs);
    if (err != 0) {
        free(payload.data);
        return -1;
    }

    WuBuSelfDescHeader hdr;
    memset(&hdr, 0, sizeof(hdr));
    memcpy(hdr.magic, WUBU_V001_MAGIC, 8);
    hdr.n_kv            = n_kv;
    hdr.n_tensors       = (uint32_t)n_tensors;
    hdr.step            = m->step;
    hdr.tokens_seen     = m->tokens_seen;
    hdr.best_val_bpc    = m->best_val_bpc;
    hdr.last_train_loss = m->last_train_loss;
    hdr.fnv1a_checksum  = 0ULL;

    uint64_t h = 14695981039346656037ULL;
    h = fnv1a_update(h, &hdr, sizeof(hdr));
    h = fnv1a_update(h, payload.data, payload.len);
    hdr.fnv1a_checksum = h;

    size_t plen = strlen(path);
    char *tmp_path = (char *)malloc(plen + 8u);
    if (!tmp_path) { free(payload.data); return -1; }
    snprintf(tmp_path, plen + 8u, "%s.tmp", path);

    FILE *fp = fopen(tmp_path, "wb");
    if (!fp) { free(tmp_path); free(payload.data); return -1; }

    bool ok = (fwrite(&hdr, sizeof(hdr), 1, fp) == 1) &&
              (fwrite(payload.data, 1, payload.len, fp) == payload.len);
    if (fflush(fp) != 0) ok = false;
    if (fclose(fp) != 0) ok = false;
    free(payload.data);

    if (ok) {
        if (rename(tmp_path, path) != 0) ok = false;
    } else {
        remove(tmp_path);
    }
    free(tmp_path);
    return ok ? 0 : -1;
}

int wubu_v001_load(WuBuV001Model *m, const char *path)
{
    if (!m || !path) return -1;
    FILE *fp = fopen(path, "rb");
    if (!fp) return -1;
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return -1; }
    long fsz = ftell(fp);
    if (fsz < (long)sizeof(WuBuSelfDescHeader)) { fclose(fp); return -1; }
    rewind(fp);

    WuBuSelfDescHeader hdr;
    if (fread(&hdr, sizeof(hdr), 1, fp) != 1) { fclose(fp); return -1; }
    if (memcmp(hdr.magic, WUBU_V001_MAGIC, 8) != 0) { fclose(fp); return -1; }

    size_t payload_len = (size_t)fsz - sizeof(hdr);
    uint8_t *payload = (uint8_t *)malloc(payload_len > 0u ? payload_len : 1u);
    if (!payload) { fclose(fp); return -1; }
    if (payload_len > 0u && fread(payload, 1, payload_len, fp) != payload_len) {
        free(payload);
        fclose(fp);
        return -1;
    }
    fclose(fp);

    WuBuSelfDescHeader hdr_zero = hdr;
    hdr_zero.fnv1a_checksum = 0ULL;
    uint64_t expected = 14695981039346656037ULL;
    expected = fnv1a_update(expected, &hdr_zero, sizeof(hdr_zero));
    expected = fnv1a_update(expected, payload, payload_len);
    if (expected != hdr.fnv1a_checksum) {
        free(payload);
        return -2;
    }

    /* Parse KV metadata section (missing KVs keep preset defaults; unknown KVs safely skipped) */
    WuBuV001Config cfg = wubu_v001_preset(WUBU_SCALE_BASE);
    uint32_t has_opt_state = 0u;
    size_t pos = 0u;
    for (uint32_t i = 0; i < hdr.n_kv; i++) {
        if (pos + 4u > payload_len) { free(payload); return -1; }
        uint32_t klen = 0u;
        memcpy(&klen, payload + pos, 4u); pos += 4u;
        if (pos + (size_t)klen + 8u > payload_len) { free(payload); return -1; }
        const char *key = (const char *)(payload + pos);
        pos += (size_t)klen;
        uint32_t vtype = 0u, vlen = 0u;
        memcpy(&vtype, payload + pos, 4u); pos += 4u;
        memcpy(&vlen,  payload + pos, 4u); pos += 4u;
        if (pos + (size_t)vlen > payload_len) { free(payload); return -1; }
        const uint8_t *vptr = payload + pos;
        pos += (size_t)vlen;

        #define MATCH_KEY(s) (klen == (uint32_t)strlen(s) && memcmp(key, (s), klen) == 0)
        if (vtype == WUBU_KV_U32 && vlen == 4u) {
            uint32_t u = 0u;
            memcpy(&u, vptr, 4u);
            if      (MATCH_KEY("n_layers"))       cfg.n_layers       = u;
            else if (MATCH_KEY("d_model"))        cfg.d_model        = u;
            else if (MATCH_KEY("n_heads"))        cfg.n_heads        = u;
            else if (MATCH_KEY("d_ff"))           cfg.d_ff           = u;
            else if (MATCH_KEY("vocab_size"))     cfg.vocab_size     = u;
            else if (MATCH_KEY("ctx_len"))        cfg.ctx_len        = u;
            else if (MATCH_KEY("euclidean_mode")) cfg.euclidean_mode = u;
            else if (MATCH_KEY("n_loops"))        cfg.n_loops        = u;
            else if (MATCH_KEY("has_opt_state"))  has_opt_state      = u;
        } else if (vtype == WUBU_KV_F32 && vlen == 4u) {
            float f = 0.0f;
            memcpy(&f, vptr, 4u);
            if      (MATCH_KEY("loop_alpha"))        cfg.loop_alpha        = f;
            else if (MATCH_KEY("contrastive_gamma")) cfg.contrastive_gamma = f;
            else if (MATCH_KEY("lambda_conf"))       cfg.lambda_conf       = f;
            else if (MATCH_KEY("tangent_beta"))      cfg.tangent_beta      = f;
            else if (MATCH_KEY("c_min_base"))        cfg.c_min_base        = f;
            else if (MATCH_KEY("c_min_ratio"))       cfg.c_min_ratio       = f;
        }
        #undef MATCH_KEY
    }

    if (wubu_v001_init(m, &cfg, 1ULL) != 0) {
        free(payload);
        return -1;
    }

    if (has_opt_state) {
        m->opt_m = (float *)calloc(m->n_params, sizeof(float));
        m->opt_v = (float *)calloc(m->n_params, sizeof(float));
        if (!m->opt_m || !m->opt_v) {
            wubu_v001_free(m);
            free(payload);
            return -1;
        }
    }

    const size_t max_tensors = 3u * (4u + 12u * (size_t)m->cfg.n_layers);
    WuBuTensorRef *refs = (WuBuTensorRef *)calloc(max_tensors, sizeof(WuBuTensorRef));
    if (!refs) {
        wubu_v001_free(m);
        free(payload);
        return -1;
    }
    size_t n_model_refs = collect_model_tensors(m, has_opt_state != 0u, refs, max_tensors);
    size_t n_weight_refs = 0u;
    for (size_t i = 0; i < n_model_refs; i++) {
        if (!refs[i].is_opt) n_weight_refs++;
    }

    /* Warm-start partial loading: match by name & element count, skip unknowns, keep new tensors cleanly initialized */
    size_t loaded_weights = 0u;
    size_t skipped_extra  = 0u;
    for (uint32_t i = 0; i < hdr.n_tensors; i++) {
        if (pos + 4u > payload_len) { free(refs); wubu_v001_free(m); free(payload); return -1; }
        uint32_t nlen = 0u;
        memcpy(&nlen, payload + pos, 4u); pos += 4u;
        if (pos + (size_t)nlen + 8u > payload_len) { free(refs); wubu_v001_free(m); free(payload); return -1; }
        const char *tname = (const char *)(payload + pos);
        pos += (size_t)nlen;
        uint64_t nel = 0ULL;
        memcpy(&nel, payload + pos, 8u); pos += 8u;
        size_t nbytes = (size_t)nel * sizeof(float);
        if (nel > (uint64_t)(payload_len - pos) / sizeof(float)) {
            free(refs); wubu_v001_free(m); free(payload); return -1;
        }
        const float *tdata = (const float *)(payload + pos);
        pos += nbytes;

        bool matched = false;
        for (size_t r = 0; r < n_model_refs; r++) {
            if (strlen(refs[r].name) == (size_t)nlen &&
                memcmp(refs[r].name, tname, (size_t)nlen) == 0 &&
                refs[r].n_elems == (size_t)nel) {
                memcpy(refs[r].ptr, tdata, nbytes);
                if (!refs[r].loaded && !refs[r].is_opt) loaded_weights++;
                refs[r].loaded = true;
                matched = true;
                break;
            }
        }
        if (!matched) skipped_extra++;
    }

    size_t newly_init = (n_weight_refs >= loaded_weights) ? (n_weight_refs - loaded_weights) : 0u;
    if (skipped_extra > 0u) {
        printf("[wubu_v001_load] %s: loaded %zu/%zu tensors, %zu newly initialized, %zu skipped\n",
               path, loaded_weights, n_weight_refs, newly_init, skipped_extra);
    } else {
        printf("[wubu_v001_load] %s: loaded %zu/%zu tensors, %zu newly initialized\n",
               path, loaded_weights, n_weight_refs, newly_init);
    }

    free(refs);
    free(payload);

    m->step            = hdr.step;
    m->tokens_seen     = hdr.tokens_seen;
    m->best_val_bpc    = hdr.best_val_bpc;
    m->last_train_loss = hdr.last_train_loss;
    return 0;
}
