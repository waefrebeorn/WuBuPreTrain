#include "wubu_pretrain.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* ---------------- Embedded Public-Domain Shakespeare Corpus (Space A) ---------------- */

static const char *SHAKESPEARE_CORPUS =
    "shall i compare thee to a summers day? "
    "thou art more lovely and more temperate: "
    "rough winds do shake the darling buds of may, "
    "and summers lease hath all too short a date. "
    "to be, or not to be, that is the question: "
    "whether tis nobler in the mind to suffer "
    "the slings and arrows of outrageous fortune, "
    "or to take arms against a sea of troubles. "
    "we are such stuff as dreams are made on, "
    "and our little life is rounded with a sleep. "
    "let me not to the marriage of true minds "
    "admit impediments. love is not love "
    "which alters when it alteration finds, "
    "or bends with the remover to remove. "
    "o no! it is an ever-fixed mark "
    "that looks on tempests and is never shaken.";

#define VOCAB_SIZE 36
static const char VOCAB_CHARS[VOCAB_SIZE + 1] = "abcdefghijklmnopqrstuvwxyz .,?:!-';0";

static int char_to_id(char ch)
{
    if (ch >= 'A' && ch <= 'Z') ch = (char)(ch - 'A' + 'a');
    for (int i = 0; i < VOCAB_SIZE; i++) {
        if (VOCAB_CHARS[i] == ch) return i;
    }
    return 26; /* space fallback */
}

/* ---------------- Deterministic PRNG (xorshift32) ---------------- */

static uint32_t rng_next(uint32_t *state)
{
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

static float rng_uniform(uint32_t *state, float lo, float hi)
{
    float u = (float)(rng_next(state) & 0xFFFFFFu) / (float)0x1000000u;
    return lo + u * (hi - lo);
}

/* ---------------- Procedural 2D Visual Dataset ("Goku" Encoder-Decoder Homage, Space B) ---------------- */

static void generate_goku_sprite(int pattern_id, float out_16x16[256])
{
    float phase = (float)(pattern_id % 4) * 0.35f;
    int kind = pattern_id % 8;
    for (int y = 0; y < 16; y++) {
        float ny = ((float)y - 7.5f) / 7.5f;
        for (int x = 0; x < 16; x++) {
            float nx = ((float)x - 7.5f) / 7.5f;
            float r = sqrtf(nx * nx + ny * ny);
            float ang = atan2f(ny, nx);
            float val = 0.0f;

            switch (kind) {
                case 0: { /* Spiky Saiyan crown + core aura */
                    float spikes = 0.55f + 0.28f * cosf(7.0f * ang + phase);
                    val = (r < spikes) ? (1.0f - 0.55f * r) : (0.15f * expf(-3.0f * (r - spikes)));
                    break;
                }
                case 1: { /* Kamehameha energy beam (horizontal Gaussian + core) */
                    float core = expf(-6.0f * ((nx + 0.5f) * (nx + 0.5f) + ny * ny));
                    float beam = (nx > -0.5f) ? expf(-10.0f * ny * ny) * (0.85f - 0.2f * nx) : 0.0f;
                    val = core + 0.75f * beam;
                    break;
                }
                case 2: { /* Concentric Poincare-like aura rings */
                    val = 0.5f + 0.45f * cosf(9.0f * r - phase) * expf(-0.7f * r * r);
                    break;
                }
                case 3: { /* Twin energy orbs */
                    float d1 = (nx + 0.42f) * (nx + 0.42f) + (ny - 0.1f) * (ny - 0.1f);
                    float d2 = (nx - 0.42f) * (nx - 0.42f) + (ny + 0.1f) * (ny + 0.1f);
                    val = expf(-7.0f * d1) + expf(-7.0f * d2);
                    break;
                }
                case 4: { /* Diamond power crest */
                    float d = fabsf(nx) + fabsf(ny);
                    val = (d < 0.85f) ? (1.0f - 0.9f * d) : 0.08f;
                    break;
                }
                case 5: { /* Vertical aura pillar */
                    val = expf(-8.0f * nx * nx) * (0.65f + 0.35f * sinf(4.0f * ny + phase));
                    break;
                }
                case 6: { /* Diagonal slash wave */
                    float d = (nx - ny) * 0.7071f;
                    val = expf(-12.0f * d * d) * (0.85f - 0.3f * r);
                    break;
                }
                default: { /* Starburst charge */
                    float star = 0.5f + 0.5f * cosf(5.0f * ang - phase);
                    val = expf(-2.5f * r * r) * (0.4f + 0.6f * star);
                    break;
                }
            }
            if (val < 0.0f) val = 0.0f;
            if (val > 1.0f) val = 1.0f;
            out_16x16[y * 16 + x] = val;
        }
    }
}

static void downsample_16_to_8(const float in16[256], float out8[64])
{
    for (int y = 0; y < 8; y++) {
        for (int x = 0; x < 8; x++) {
            float s = in16[(2 * y) * 16 + (2 * x)]
                    + in16[(2 * y) * 16 + (2 * x + 1)]
                    + in16[(2 * y + 1) * 16 + (2 * x)]
                    + in16[(2 * y + 1) * 16 + (2 * x + 1)];
            out8[y * 8 + x] = 0.25f * s;
        }
    }
}

/* ---------------- Unified Nested Hyperbolic Model ---------------- */

typedef struct {
    size_t D_in;
    size_t H0;       /* Shell 0 dimension */
    size_t H1;       /* Shell 1 dimension */
    size_t D_out;
    float  c0, s0;   /* Shell 0 curvature & scale (c0 * s0^2 = 1) */
    float  c1, s1;   /* Shell 1 curvature & scale (c1 * s1^2 = 1) */

    /* Flat parameter vector layout:
     *   W_in   [H0 * D_in]
     *   b_in   [H0]
     *   m_bias [H1]           (hyperbolic manifold parameter in B_{c1}^{H1})
     *   W_nest [H1 * H1]
     *   b_nest [H1]
     *   W_out  [D_out * H1]
     *   b_out  [D_out]
     */
    size_t off_W_in, off_b_in, off_m_bias, off_W_nest, off_b_nest, off_W_out, off_b_out;
    size_t n_params;
    float *params;
    float *vel;      /* Momentum velocity buffer */
} WuBuNestedModel;

static int model_init(WuBuNestedModel *m, size_t D_in, size_t H0, size_t H1, size_t D_out, uint32_t seed)
{
    memset(m, 0, sizeof(*m));
    m->D_in  = D_in;
    m->H0    = H0;
    m->H1    = H1;
    m->D_out = D_out;
    m->c0    = (float)wubu_golden_curvature(1); /* phi^-1 */
    m->s0    = (float)wubu_golden_scale(1);
    m->c1    = (float)wubu_golden_curvature(2); /* 1.0 */
    m->s1    = (float)wubu_golden_scale(2);

    size_t off = 0;
    m->off_W_in   = off; off += H0 * D_in;
    m->off_b_in   = off; off += H0;
    m->off_m_bias = off; off += H1;
    m->off_W_nest = off; off += H1 * H1;
    m->off_b_nest = off; off += H1;
    m->off_W_out  = off; off += D_out * H1;
    m->off_b_out  = off; off += D_out;
    m->n_params   = off;

    m->params = (float *)calloc(m->n_params, sizeof(float));
    m->vel    = (float *)calloc(m->n_params, sizeof(float));
    if (!m->params || !m->vel) {
        free(m->params); free(m->vel);
        return -1;
    }

    uint32_t rng = seed ? seed : 0x57554255u;
    float sc_in   = sqrtf(2.0f / (float)(D_in + H0));
    float sc_nest = sqrtf(2.0f / (float)(H1 + H1));
    float sc_out  = sqrtf(2.0f / (float)(H1 + D_out));

    for (size_t i = 0; i < H0 * D_in; i++)   m->params[m->off_W_in + i]   = rng_uniform(&rng, -sc_in, sc_in);
    for (size_t i = 0; i < H1; i++)          m->params[m->off_m_bias + i] = rng_uniform(&rng, -0.02f, 0.02f);
    for (size_t i = 0; i < H1 * H1; i++)     m->params[m->off_W_nest + i] = rng_uniform(&rng, -sc_nest, sc_nest);
    for (size_t i = 0; i < D_out * H1; i++)  m->params[m->off_W_out + i]  = rng_uniform(&rng, -sc_out, sc_out);
    wubu_f32_ball_project(m->c1, &m->params[m->off_m_bias], H1);
    return 0;
}

static void model_destroy(WuBuNestedModel *m)
{
    free(m->params);
    free(m->vel);
    memset(m, 0, sizeof(*m));
}

/* Exact radial Jacobian backward through exp_0^c(v) = (tanh(sc*r)/(sc*r)) * v */
static void exp_map_zero_backward(float c, const float *v, const float *dp, float *dv, size_t d)
{
    float sc = sqrtf(c);
    float nsq = 0.0f, dot = 0.0f;
    for (size_t i = 0; i < d; i++) {
        nsq += v[i] * v[i];
        dot += dp[i] * v[i];
    }
    float r = sqrtf(nsq);
    if (r < 1e-4f) {
        memcpy(dv, dp, d * sizeof(float));
        return;
    }
    float u = sc * r;
    float th = tanhf(u);
    float g = th / u;
    float sech2 = 1.0f - th * th;
    float gp = (u * sech2 - th) / (u * u);
    float coef = (gp * sc / r) * dot;
    for (size_t i = 0; i < d; i++) {
        dv[i] = g * dp[i] + coef * v[i];
    }
}

/* Exact radial Jacobian backward through log_0^c(y) = (atanh(sc*r)/(sc*r)) * y */
static void log_map_zero_backward(float c, const float *y, const float *du, float *dy, size_t d)
{
    float sc = sqrtf(c);
    float nsq = 0.0f, dot = 0.0f;
    for (size_t i = 0; i < d; i++) {
        nsq += y[i] * y[i];
        dot += du[i] * y[i];
    }
    float r = sqrtf(nsq);
    if (r < 1e-4f) {
        memcpy(dy, du, d * sizeof(float));
        return;
    }
    float u = sc * r;
    if (u > 0.995f) u = 0.995f;
    float ath = atanhf(u);
    float h = ath / u;
    float hp = (u / (1.0f - u * u) - ath) / (u * u);
    float coef = (hp * sc / r) * dot;
    for (size_t i = 0; i < d; i++) {
        dy[i] = h * du[i] + coef * y[i];
    }
}

/* ---------------- Dataset Container & Hive Worker Context ---------------- */

typedef struct {
    WuBuSpaceKind space;
    size_t        N;
    size_t        D_in;
    size_t        D_out;
    float        *X;          /* [N x D_in] */
    float        *Y_target;   /* [N x D_out] (for Goku & Joint visual target) */
    int          *cls_target; /* [N] (for Shakespeare & Joint text target) */
} WuBuDataset;

static int dataset_build(WuBuDataset *ds, WuBuSpaceKind space)
{
    memset(ds, 0, sizeof(*ds));
    ds->space = space;

    size_t corpus_len = strlen(SHAKESPEARE_CORPUS);

    if (space == WUBU_SPACE_SHAKESPEARE) {
        size_t ctx = 4;
        ds->N     = 240;
        ds->D_in  = ctx * VOCAB_SIZE;
        ds->D_out = VOCAB_SIZE;
        ds->X          = (float *)calloc(ds->N * ds->D_in, sizeof(float));
        ds->cls_target = (int *)calloc(ds->N, sizeof(int));
        if (!ds->X || !ds->cls_target) return -1;

        for (size_t n = 0; n < ds->N; n++) {
            for (size_t c = 0; c < ctx; c++) {
                int cid = char_to_id(SHAKESPEARE_CORPUS[(n + c) % corpus_len]);
                ds->X[n * ds->D_in + c * VOCAB_SIZE + (size_t)cid] = 1.0f;
            }
            ds->cls_target[n] = char_to_id(SHAKESPEARE_CORPUS[(n + ctx) % corpus_len]);
        }
    } else if (space == WUBU_SPACE_GOKU_2D) {
        ds->N     = 16;
        ds->D_in  = 256;
        ds->D_out = 256;
        ds->X        = (float *)calloc(ds->N * ds->D_in, sizeof(float));
        ds->Y_target = (float *)calloc(ds->N * ds->D_out, sizeof(float));
        if (!ds->X || !ds->Y_target) return -1;

        for (size_t n = 0; n < ds->N; n++) {
            generate_goku_sprite((int)n, &ds->X[n * 256]);
            memcpy(&ds->Y_target[n * 256], &ds->X[n * 256], 256 * sizeof(float));
        }
    } else { /* WUBU_SPACE_JOINT: 2-char seq (72) + 8x8 visual patch (64) = 136 in; 36 text + 64 vis = 100 out */
        size_t ctx = 2;
        ds->N     = 96;
        ds->D_in  = ctx * VOCAB_SIZE + 64;
        ds->D_out = VOCAB_SIZE + 64;
        ds->X          = (float *)calloc(ds->N * ds->D_in, sizeof(float));
        ds->Y_target   = (float *)calloc(ds->N * ds->D_out, sizeof(float));
        ds->cls_target = (int *)calloc(ds->N, sizeof(int));
        if (!ds->X || !ds->Y_target || !ds->cls_target) return -1;

        float sprite16[256];
        float patch8[64];
        for (size_t n = 0; n < ds->N; n++) {
            for (size_t c = 0; c < ctx; c++) {
                int cid = char_to_id(SHAKESPEARE_CORPUS[(n + c) % corpus_len]);
                ds->X[n * ds->D_in + c * VOCAB_SIZE + (size_t)cid] = 1.0f;
            }
            ds->cls_target[n] = char_to_id(SHAKESPEARE_CORPUS[(n + ctx) % corpus_len]);
            generate_goku_sprite((int)(n % 16), sprite16);
            downsample_16_to_8(sprite16, patch8);
            memcpy(&ds->X[n * ds->D_in + ctx * VOCAB_SIZE], patch8, 64 * sizeof(float));
            memcpy(&ds->Y_target[n * ds->D_out + VOCAB_SIZE], patch8, 64 * sizeof(float));
        }
    }
    return 0;
}

static void dataset_destroy(WuBuDataset *ds)
{
    free(ds->X);
    free(ds->Y_target);
    free(ds->cls_target);
    memset(ds, 0, sizeof(*ds));
}

typedef struct {
    const WuBuNestedModel *model;
    const WuBuDataset     *ds;
    WuBuTileConfig         tile_cfg;
    size_t                 peak_scratch_per_worker[16];
    size_t                 untiled_bytes_per_worker[16];
    double                 max_ball_r2_per_worker[16];
} PretrainWorkerShared;

static void pretrain_worker_fn(int worker_id,
                               int num_workers,
                               void *shared_ctx,
                               float *local_grad,
                               size_t n_params,
                               double *local_loss_out,
                               size_t *local_samples_out)
{
    (void)n_params;
    PretrainWorkerShared *sh = (PretrainWorkerShared *)shared_ctx;
    const WuBuNestedModel *m = sh->model;
    const WuBuDataset *ds    = sh->ds;

    size_t start = (ds->N * (size_t)worker_id) / (size_t)num_workers;
    size_t end   = (ds->N * (size_t)(worker_id + 1)) / (size_t)num_workers;
    if (end <= start) {
        *local_loss_out = 0.0;
        *local_samples_out = 0;
        return;
    }
    size_t B = end - start;

    const float *X_sh  = &ds->X[start * m->D_in];
    const float *W_in   = &m->params[m->off_W_in];
    const float *b_in   = &m->params[m->off_b_in];
    const float *m_bias = &m->params[m->off_m_bias];
    const float *W_nest = &m->params[m->off_W_nest];
    const float *b_nest = &m->params[m->off_b_nest];
    const float *W_out  = &m->params[m->off_W_out];
    const float *b_out  = &m->params[m->off_b_out];

    float *Z0    = (float *)calloc(B * m->H0, sizeof(float));
    float *P0    = (float *)calloc(B * m->H0, sizeof(float));
    float *P1_in = (float *)calloc(B * m->H1, sizeof(float));
    float *P1    = (float *)calloc(B * m->H1, sizeof(float));
    float *U1    = (float *)calloc(B * m->H1, sizeof(float));
    float *PreT  = (float *)calloc(B * m->H1, sizeof(float));
    float *H_out = (float *)calloc(B * m->H1, sizeof(float));
    float *Y     = (float *)calloc(B * m->D_out, sizeof(float));

    float *dY    = (float *)calloc(B * m->D_out, sizeof(float));
    float *dH    = (float *)calloc(B * m->H1, sizeof(float));
    float *dPreT = (float *)calloc(B * m->H1, sizeof(float));
    float *dU1   = (float *)calloc(B * m->H1, sizeof(float));
    float *dP1   = (float *)calloc(B * m->H1, sizeof(float));
    float *dP0   = (float *)calloc(B * m->H0, sizeof(float));
    float *dZ0   = (float *)calloc(B * m->H0, sizeof(float));

    size_t peak_scratch = 0;
    size_t max_untiled  = 0;
    double max_r2       = 0.0;
    WuBuTileStats st;

    /* 1. Forward input projection: Z0 [B x H0] = X_sh [B x D_in] * W_in^T [D_in x H0] */
    wubu_tiled_gemm(B, m->H0, m->D_in, X_sh, false, W_in, true, Z0, false, &sh->tile_cfg, &st);
    if (st.scratch_bytes_used > peak_scratch) peak_scratch = st.scratch_bytes_used;
    if (st.untiled_working_bytes > max_untiled) max_untiled = st.untiled_working_bytes;

    for (size_t b = 0; b < B; b++) {
        for (size_t j = 0; j < m->H0; j++) Z0[b * m->H0 + j] += b_in[j];
    }

    /* 2. Shell 0 Poincare embedding + Shell 0->1 isometric transition + Mobius bias + log_0 */
    float s_ratio = m->s1 / m->s0;
    size_t copy_h = (m->H0 < m->H1) ? m->H0 : m->H1;
    for (size_t b = 0; b < B; b++) {
        wubu_f32_exp_map_zero(m->c0, &Z0[b * m->H0], &P0[b * m->H0], m->H0);
        float r2_0 = wubu_f32_max_ball_radius_sq(m->c0, &P0[b * m->H0], m->H0);
        if ((double)r2_0 > max_r2) max_r2 = (double)r2_0;

        for (size_t j = 0; j < copy_h; j++) P1_in[b * m->H1 + j] = s_ratio * P0[b * m->H0 + j];
        for (size_t j = copy_h; j < m->H1; j++) P1_in[b * m->H1 + j] = 0.0f;
        wubu_f32_ball_project(m->c1, &P1_in[b * m->H1], m->H1);

        wubu_f32_mobius_add(m->c1, &P1_in[b * m->H1], m_bias, &P1[b * m->H1], m->H1);
        float r2_1 = wubu_f32_max_ball_radius_sq(m->c1, &P1[b * m->H1], m->H1);
        if ((double)r2_1 > max_r2) max_r2 = (double)r2_1;

        wubu_f32_log_map_zero(m->c1, &P1[b * m->H1], &U1[b * m->H1], m->H1);
    }

    /* 3. Nested tangent residual: PreT = U1 * W_nest^T + b_nest, H_out = tanh(PreT) + 0.5*U1 */
    wubu_tiled_gemm(B, m->H1, m->H1, U1, false, W_nest, true, PreT, false, &sh->tile_cfg, &st);
    if (st.scratch_bytes_used > peak_scratch) peak_scratch = st.scratch_bytes_used;
    if (st.untiled_working_bytes > max_untiled) max_untiled = st.untiled_working_bytes;

    for (size_t b = 0; b < B; b++) {
        for (size_t j = 0; j < m->H1; j++) {
            float pt = PreT[b * m->H1 + j] + b_nest[j];
            PreT[b * m->H1 + j] = pt;
            H_out[b * m->H1 + j] = tanhf(pt) + 0.5f * U1[b * m->H1 + j];
        }
    }

    /* 4. Output projection: Y [B x D_out] = H_out [B x H1] * W_out^T [H1 x D_out] */
    wubu_tiled_gemm(B, m->D_out, m->H1, H_out, false, W_out, true, Y, false, &sh->tile_cfg, &st);
    if (st.scratch_bytes_used > peak_scratch) peak_scratch = st.scratch_bytes_used;
    if (st.untiled_working_bytes > max_untiled) max_untiled = st.untiled_working_bytes;

    for (size_t b = 0; b < B; b++) {
        for (size_t j = 0; j < m->D_out; j++) Y[b * m->D_out + j] += b_out[j];
    }

    /* 5. Loss & dY */
    double loss_sum = 0.0;
    for (size_t b = 0; b < B; b++) {
        size_t idx = start + b;
        float *yb  = &Y[b * m->D_out];
        float *dyb = &dY[b * m->D_out];

        if (ds->space == WUBU_SPACE_SHAKESPEARE) {
            int tgt = ds->cls_target[idx];
            float mx = yb[0];
            for (size_t j = 1; j < m->D_out; j++) if (yb[j] > mx) mx = yb[j];
            float sum_e = 0.0f;
            for (size_t j = 0; j < m->D_out; j++) {
                dyb[j] = expf(yb[j] - mx);
                sum_e += dyb[j];
            }
            for (size_t j = 0; j < m->D_out; j++) dyb[j] /= sum_e;
            float p_tgt = dyb[tgt];
            if (p_tgt < 1e-7f) p_tgt = 1e-7f;
            loss_sum += -(double)logf(p_tgt);
            dyb[tgt] -= 1.0f;
        } else if (ds->space == WUBU_SPACE_GOKU_2D) {
            const float *tb = &ds->Y_target[idx * m->D_out];
            double mse = 0.0;
            float inv_d = 2.0f / (float)m->D_out;
            for (size_t j = 0; j < m->D_out; j++) {
                float pred = 1.0f / (1.0f + expf(-yb[j])); /* sigmoid into [0,1] pixel range */
                float diff = pred - tb[j];
                mse += (double)(diff * diff);
                dyb[j] = inv_d * diff * pred * (1.0f - pred);
            }
            loss_sum += mse / (double)m->D_out;
        } else { /* WUBU_SPACE_JOINT: CE on [0..VOCAB_SIZE) + 4.0*MSE on [VOCAB_SIZE..VOCAB_SIZE+64) */
            int tgt = ds->cls_target[idx];
            float mx = yb[0];
            for (size_t j = 1; j < VOCAB_SIZE; j++) if (yb[j] > mx) mx = yb[j];
            float sum_e = 0.0f;
            for (size_t j = 0; j < VOCAB_SIZE; j++) {
                dyb[j] = expf(yb[j] - mx);
                sum_e += dyb[j];
            }
            for (size_t j = 0; j < VOCAB_SIZE; j++) dyb[j] /= sum_e;
            float p_tgt = dyb[tgt];
            if (p_tgt < 1e-7f) p_tgt = 1e-7f;
            double ce = -(double)logf(p_tgt);
            dyb[tgt] -= 1.0f;

            const float *tb = &ds->Y_target[idx * m->D_out + VOCAB_SIZE];
            double mse = 0.0;
            float vis_w = 4.0f;
            float inv_v = 2.0f * vis_w / 64.0f;
            for (size_t j = 0; j < 64; j++) {
                float pred = 1.0f / (1.0f + expf(-yb[VOCAB_SIZE + j]));
                float diff = pred - tb[j];
                mse += (double)(diff * diff);
                dyb[VOCAB_SIZE + j] = inv_v * diff * pred * (1.0f - pred);
            }
            loss_sum += ce + vis_w * (mse / 64.0);
        }
    }

    /* 6. Backward through output layer via WuBuTiling */
    float *g_W_out  = &local_grad[m->off_W_out];
    float *g_b_out  = &local_grad[m->off_b_out];
    float *g_W_nest = &local_grad[m->off_W_nest];
    float *g_b_nest = &local_grad[m->off_b_nest];
    float *g_m_bias = &local_grad[m->off_m_bias];
    float *g_W_in   = &local_grad[m->off_W_in];
    float *g_b_in   = &local_grad[m->off_b_in];

    /* dW_out [D_out x H1] = dY^T [D_out x B] * H_out [B x H1] */
    wubu_tiled_gemm(m->D_out, m->H1, B, dY, true, H_out, false, g_W_out, true, &sh->tile_cfg, &st);
    if (st.scratch_bytes_used > peak_scratch) peak_scratch = st.scratch_bytes_used;
    for (size_t b = 0; b < B; b++) {
        for (size_t j = 0; j < m->D_out; j++) g_b_out[j] += dY[b * m->D_out + j];
    }

    /* dH_out [B x H1] = dY [B x D_out] * W_out [D_out x H1] */
    wubu_tiled_gemm(B, m->H1, m->D_out, dY, false, W_out, false, dH, false, &sh->tile_cfg, &st);
    if (st.scratch_bytes_used > peak_scratch) peak_scratch = st.scratch_bytes_used;

    /* 7. Backward through tanh residual */
    for (size_t b = 0; b < B; b++) {
        for (size_t j = 0; j < m->H1; j++) {
            float th = tanhf(PreT[b * m->H1 + j]);
            float dpt = dH[b * m->H1 + j] * (1.0f - th * th);
            dPreT[b * m->H1 + j] = dpt;
            g_b_nest[j] += dpt;
            dU1[b * m->H1 + j] = 0.5f * dH[b * m->H1 + j];
        }
    }

    /* dW_nest [H1 x H1] = dPreT^T * U1; dU1 += dPreT * W_nest */
    wubu_tiled_gemm(m->H1, m->H1, B, dPreT, true, U1, false, g_W_nest, true, &sh->tile_cfg, &st);
    if (st.scratch_bytes_used > peak_scratch) peak_scratch = st.scratch_bytes_used;
    wubu_tiled_gemm(B, m->H1, m->H1, dPreT, false, W_nest, false, dU1, true, &sh->tile_cfg, &st);
    if (st.scratch_bytes_used > peak_scratch) peak_scratch = st.scratch_bytes_used;

    /* 8. Backward through log_0^{c1}, Mobius bias, shell transition T_{0->1}, exp_0^{c0} */
    for (size_t b = 0; b < B; b++) {
        log_map_zero_backward(m->c1, &P1[b * m->H1], &dU1[b * m->H1], &dP1[b * m->H1], m->H1);
        /* Mobius bias gradient (conformal-scaled local tangent approximation) */
        for (size_t j = 0; j < m->H1; j++) g_m_bias[j] += dP1[b * m->H1 + j];

        memset(&dP0[b * m->H0], 0, m->H0 * sizeof(float));
        for (size_t j = 0; j < copy_h; j++) {
            dP0[b * m->H0 + j] = s_ratio * dP1[b * m->H1 + j];
        }
        exp_map_zero_backward(m->c0, &Z0[b * m->H0], &dP0[b * m->H0], &dZ0[b * m->H0], m->H0);
        for (size_t j = 0; j < m->H0; j++) g_b_in[j] += dZ0[b * m->H0 + j];
    }

    /* 9. Backward through input projection: dW_in [H0 x D_in] = dZ0^T * X_sh */
    wubu_tiled_gemm(m->H0, m->D_in, B, dZ0, true, X_sh, false, g_W_in, true, &sh->tile_cfg, &st);
    if (st.scratch_bytes_used > peak_scratch) peak_scratch = st.scratch_bytes_used;

    if (worker_id >= 0 && worker_id < 16) {
        sh->peak_scratch_per_worker[worker_id]  = peak_scratch;
        sh->untiled_bytes_per_worker[worker_id] = max_untiled;
        sh->max_ball_r2_per_worker[worker_id]   = max_r2;
    }

    *local_loss_out    = loss_sum;
    *local_samples_out = B;

    free(Z0); free(P0); free(P1_in); free(P1); free(U1); free(PreT); free(H_out); free(Y);
    free(dY); free(dH); free(dPreT); free(dU1); free(dP1); free(dP0); free(dZ0);
}

/* Greedy Shakespeare text generation for Space A proof-of-learning */
static void sample_shakespeare(const WuBuNestedModel *m, const WuBuTileConfig *tcfg, char out[96])
{
    size_t ctx = 4;
    int buf[4];
    for (size_t c = 0; c < ctx; c++) {
        buf[c] = char_to_id(SHAKESPEARE_CORPUS[c]);
        out[c] = VOCAB_CHARS[buf[c]];
    }

    float x[4 * VOCAB_SIZE];
    float z0[64], p0[64], p1_in[64], p1[64], u1[64], pret[64], hout[64], y[VOCAB_SIZE];
    const float *W_in   = &m->params[m->off_W_in];
    const float *b_in   = &m->params[m->off_b_in];
    const float *m_bias = &m->params[m->off_m_bias];
    const float *W_nest = &m->params[m->off_W_nest];
    const float *b_nest = &m->params[m->off_b_nest];
    const float *W_out  = &m->params[m->off_W_out];
    const float *b_out  = &m->params[m->off_b_out];
    float s_ratio = m->s1 / m->s0;

    for (size_t t = ctx; t < 56; t++) {
        memset(x, 0, sizeof(x));
        for (size_t c = 0; c < ctx; c++) x[c * VOCAB_SIZE + (size_t)buf[c]] = 1.0f;

        wubu_tiled_gemm(1, m->H0, m->D_in, x, false, W_in, true, z0, false, tcfg, NULL);
        for (size_t j = 0; j < m->H0; j++) z0[j] += b_in[j];
        wubu_f32_exp_map_zero(m->c0, z0, p0, m->H0);
        for (size_t j = 0; j < m->H1; j++) p1_in[j] = s_ratio * p0[j];
        wubu_f32_mobius_add(m->c1, p1_in, m_bias, p1, m->H1);
        wubu_f32_log_map_zero(m->c1, p1, u1, m->H1);
        wubu_tiled_gemm(1, m->H1, m->H1, u1, false, W_nest, true, pret, false, tcfg, NULL);
        for (size_t j = 0; j < m->H1; j++) hout[j] = tanhf(pret[j] + b_nest[j]) + 0.5f * u1[j];
        wubu_tiled_gemm(1, m->D_out, m->H1, hout, false, W_out, true, y, false, tcfg, NULL);
        for (size_t j = 0; j < m->D_out; j++) y[j] += b_out[j];

        int best = 0;
        for (int j = 1; j < VOCAB_SIZE; j++) if (y[j] > y[best]) best = j;
        out[t] = VOCAB_CHARS[best];
        for (size_t c = 0; c + 1 < ctx; c++) buf[c] = buf[c + 1];
        buf[ctx - 1] = best;
    }
    out[56] = '\0';
}

/* ---------------- Public API ---------------- */

WuBuPretrainConfig wubu_pretrain_preset(WuBuSpaceKind space, WuBuComputeTier tier)
{
    WuBuPretrainConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.space      = space;
    cfg.tile_order = WUBU_TILE_Z_ORDER;
    cfg.seed       = 20261224u;

    if (space == WUBU_SPACE_SHAKESPEARE) {
        cfg.steps         = 60;
        cfg.learning_rate = 0.22f;
    } else if (space == WUBU_SPACE_GOKU_2D) {
        cfg.steps         = 80;
        cfg.learning_rate = 1.6f;
    } else {
        cfg.steps         = 60;
        cfg.learning_rate = 0.25f;
    }

    switch (tier) {
        case WUBU_TIER_TINY:
            cfg.num_workers       = 1;
            cfg.tile_budget_bytes = 16u * 1024u;
            cfg.use_register_f16  = true;
            break;
        case WUBU_TIER_MID:
            cfg.num_workers       = 2;
            cfg.tile_budget_bytes = 64u * 1024u;
            cfg.use_register_f16  = false;
            break;
        case WUBU_TIER_HIVE:
        default:
            cfg.num_workers       = 4;
            cfg.tile_budget_bytes = 256u * 1024u;
            cfg.use_register_f16  = false;
            break;
    }
    return cfg;
}

static double now_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

int wubu_pretrain_run(const WuBuPretrainConfig *cfg, WuBuPretrainResult *res_out)
{
    if (!cfg || !res_out || cfg->num_workers <= 0 || cfg->steps <= 0) return -1;
    memset(res_out, 0, sizeof(*res_out));

    WuBuDataset ds;
    if (dataset_build(&ds, cfg->space) != 0) return -2;

    size_t H0 = 48;
    size_t H1 = (cfg->space == WUBU_SPACE_GOKU_2D) ? 32 : 48;
    WuBuNestedModel model;
    if (model_init(&model, ds.D_in, H0, H1, ds.D_out, cfg->seed) != 0) {
        dataset_destroy(&ds);
        return -3;
    }

    WuBuComputeHive hive;
    if (wubu_compute_hive_init(&hive, cfg->num_workers, model.n_params) != 0) {
        model_destroy(&model);
        dataset_destroy(&ds);
        return -4;
    }

    PretrainWorkerShared sh;
    memset(&sh, 0, sizeof(sh));
    sh.model                    = &model;
    sh.ds                       = &ds;
    sh.tile_cfg.max_scratch_bytes = cfg->tile_budget_bytes;
    sh.tile_cfg.order             = cfg->tile_order;
    sh.tile_cfg.use_register_f16  = cfg->use_register_f16;

    /* Wire Level-3 Plato's Key Hive NestLevel */
    WuBuHiveCtx hctx;
    hctx.hive       = &hive;
    hctx.worker_fn  = pretrain_worker_fn;
    hctx.shared_ctx = &sh;
    hctx.last_loss  = 0.0;
    WuBuNestLevel hive_lvl = wubu_hive_nest_level(&hctx);

    double t0 = now_ms();
    double init_loss = 0.0, final_loss = 0.0;
    double max_r2 = 0.0;
    size_t peak_scratch = 0, max_untiled = 0;

    float momentum = 0.85f;
    float grad_clip = 5.0f;

    for (int step = 0; step < cfg->steps; step++) {
        double inner_loss = 0.0, step_loss = 0.0;
        if (wubu_nest_execute(&hive_lvl, NULL, &inner_loss, sizeof(inner_loss), &step_loss) != 0) {
            wubu_compute_hive_destroy(&hive);
            model_destroy(&model);
            dataset_destroy(&ds);
            return -5;
        }
        if (step == 0) init_loss = step_loss;
        final_loss = step_loss;

        for (int w = 0; w < cfg->num_workers && w < 16; w++) {
            if (sh.peak_scratch_per_worker[w] > peak_scratch) peak_scratch = sh.peak_scratch_per_worker[w];
            if (sh.untiled_bytes_per_worker[w] > max_untiled) max_untiled = sh.untiled_bytes_per_worker[w];
            if (sh.max_ball_r2_per_worker[w] > max_r2)        max_r2 = sh.max_ball_r2_per_worker[w];
        }

        /* Global gradient norm clip */
        double gnorm_sq = 0.0;
        for (size_t i = 0; i < model.n_params; i++) {
            gnorm_sq += (double)hive.agg_grad[i] * (double)hive.agg_grad[i];
        }
        float gnorm = (float)sqrt(gnorm_sq);
        float clip_scale = (gnorm > grad_clip) ? (grad_clip / gnorm) : 1.0f;

        /* Update Euclidean parameters with SGD + momentum */
        for (size_t i = 0; i < model.n_params; i++) {
            if (i >= model.off_m_bias && i < model.off_m_bias + model.H1) continue;
            float g = hive.agg_grad[i] * clip_scale;
            model.vel[i] = momentum * model.vel[i] + g;
            model.params[i] -= cfg->learning_rate * model.vel[i];
        }

        /* Update hyperbolic m_bias via Riemannian retraction (strictly inside B_{c1}^{H1}) */
        float m_grad[64];
        for (size_t j = 0; j < model.H1; j++) {
            m_grad[j] = hive.agg_grad[model.off_m_bias + j] * clip_scale;
        }
        wubu_f32_riemannian_update(model.c1, &model.params[model.off_m_bias], m_grad, cfg->learning_rate, model.H1);
        float r2_m = wubu_f32_max_ball_radius_sq(model.c1, &model.params[model.off_m_bias], model.H1);
        if ((double)r2_m > max_r2) max_r2 = (double)r2_m;
    }

    /* Final evaluation pass after last update */
    double eval_inner = 0.0, eval_loss = 0.0;
    if (wubu_nest_execute(&hive_lvl, NULL, &eval_inner, sizeof(eval_inner), &eval_loss) == 0) {
        final_loss = eval_loss;
    }

    double t1 = now_ms();

    res_out->space                   = cfg->space;
    res_out->num_workers             = cfg->num_workers;
    res_out->tile_budget_bytes       = cfg->tile_budget_bytes;
    res_out->peak_tile_scratch_bytes = peak_scratch;
    res_out->untiled_working_bytes   = max_untiled;
    res_out->total_params            = model.n_params;
    res_out->initial_loss            = init_loss;
    res_out->final_loss              = final_loss;
    res_out->max_ball_c_norm_sq      = max_r2;
    res_out->elapsed_ms              = t1 - t0;

    if (cfg->space == WUBU_SPACE_SHAKESPEARE) {
        res_out->initial_metric = exp(init_loss);  /* Perplexity */
        res_out->final_metric   = exp(final_loss);
        sample_shakespeare(&model, &sh.tile_cfg, res_out->sample_text);
    } else if (cfg->space == WUBU_SPACE_GOKU_2D) {
        res_out->initial_metric = 10.0 * log10(1.0 / (init_loss  > 1e-12 ? init_loss  : 1e-12)); /* PSNR dB */
        res_out->final_metric   = 10.0 * log10(1.0 / (final_loss > 1e-12 ? final_loss : 1e-12));
    } else {
        /* Space C: report loss reduction factor (%) as metric */
        res_out->initial_metric = init_loss;
        res_out->final_metric   = 100.0 * (1.0 - (final_loss / (init_loss > 1e-12 ? init_loss : 1.0)));
    }

    wubu_compute_hive_destroy(&hive);
    model_destroy(&model);
    dataset_destroy(&ds);
    return 0;
}

const char *wubu_space_kind_name(WuBuSpaceKind s)
{
    switch (s) {
        case WUBU_SPACE_SHAKESPEARE: return "Space A: Shakespeare Sequence";
        case WUBU_SPACE_GOKU_2D:     return "Space B: Goku 2D Autoencoder";
        case WUBU_SPACE_JOINT:       return "Space C: Cross-Modal Joint";
        default:                     return "Unknown Space";
    }
}

const char *wubu_tier_name(WuBuComputeTier t)
{
    switch (t) {
        case WUBU_TIER_TINY: return "Tiny-Compute (1W, 16KB, f16-reg)";
        case WUBU_TIER_MID:  return "Mid-Compute  (2W, 64KB, Z-order)";
        case WUBU_TIER_HIVE: return "Hive-Compute (4W, 256KB, Swarm)";
        default:             return "Unknown Tier";
    }
}
