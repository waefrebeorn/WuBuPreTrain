#include "wubu_pretrain.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define VOCAB_SIZE 36
static const char VOCAB_CHARS[VOCAB_SIZE + 1] = "abcdefghijklmnopqrstuvwxyz .,?:!-';0";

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
    "that looks on tempests and is never shaken. "
    "all the worlds a stage, and all the men and women merely players: "
    "they have their exits and their entrances, "
    "and one man in his time plays many parts. "
    "the quality of mercy is not strained, "
    "it droppeth as the gentle rain from heaven "
    "upon the place beneath: it is twice blest.";

static int char_to_id(char ch)
{
    if (ch >= 'A' && ch <= 'Z') ch = (char)(ch - 'A' + 'a');
    for (int i = 0; i < VOCAB_SIZE; i++) {
        if (VOCAB_CHARS[i] == ch) return i;
    }
    return 26;
}

static uint32_t rng_next(uint32_t *state)
{
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

static double rng_uniform(uint32_t *state, double lo, double hi)
{
    double u = (double)(rng_next(state) & 0xFFFFFFu) / (double)0x1000000u;
    return lo + u * (hi - lo);
}

static void generate_goku_sprite(int pattern_id, float out_16x16[256])
{
    int kind = pattern_id % 8;
    int variant = pattern_id / 8; /* 0..2 train, 3 held-out val (interpolated phase) */
    float phase = (variant == 3) ? 0.175f : ((float)variant * 0.25f);
    float scale = (variant == 3) ? 0.96f  : (0.90f + 0.08f * (float)variant);

    for (int y = 0; y < 16; y++) {
        float ny = ((float)y - 7.5f) / (7.5f * scale);
        for (int x = 0; x < 16; x++) {
            float nx = ((float)x - 7.5f) / (7.5f * scale);
            float r = sqrtf(nx * nx + ny * ny);
            float ang = atan2f(ny, nx);
            float val = 0.0f;

            switch (kind) {
                case 0: {
                    float spikes = 0.55f + 0.25f * cosf(7.0f * ang + phase);
                    val = (r < spikes) ? (1.0f - 0.55f * r) : (0.15f * expf(-3.0f * (r - spikes)));
                    break;
                }
                case 1: {
                    float core = expf(-6.0f * ((nx + 0.5f) * (nx + 0.5f) + ny * ny));
                    float beam = (nx > -0.5f) ? expf(-10.0f * ny * ny) * (0.85f - 0.2f * nx) : 0.0f;
                    val = core + 0.75f * beam;
                    break;
                }
                case 2:
                    val = 0.5f + 0.45f * cosf(8.5f * r - phase) * expf(-0.7f * r * r);
                    break;
                case 3: {
                    float d1 = (nx + 0.42f) * (nx + 0.42f) + (ny - 0.1f) * (ny - 0.1f);
                    float d2 = (nx - 0.42f) * (nx - 0.42f) + (ny + 0.1f) * (ny + 0.1f);
                    val = expf(-7.0f * d1) + expf(-7.0f * d2);
                    break;
                }
                case 4: {
                    float d = fabsf(nx) + fabsf(ny);
                    val = (d < 0.85f) ? (1.0f - 0.9f * d) : 0.08f;
                    break;
                }
                case 5:
                    val = expf(-8.0f * nx * nx) * (0.65f + 0.35f * sinf(4.0f * ny + phase));
                    break;
                case 6: {
                    float d = (nx - ny) * 0.7071f;
                    val = expf(-12.0f * d * d) * (0.85f - 0.3f * r);
                    break;
                }
                default: {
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

/* ---------------- Dataset with Held-Out Train / Validation Split ---------------- */

typedef struct {
    WuBuSpaceKind space;
    size_t        N_train;
    size_t        N_val;
    size_t        D_in;
    size_t        D_out;
    float        *X_train;
    float        *Y_train;
    int          *cls_train;
    float        *X_val;
    float        *Y_val;
    int          *cls_val;
} WuBuDatasetV2;

static int dataset_build(WuBuDatasetV2 *ds, WuBuSpaceKind space)
{
    memset(ds, 0, sizeof(*ds));
    ds->space = space;
    size_t corpus_len = strlen(SHAKESPEARE_CORPUS);

    if (space == WUBU_SPACE_SHAKESPEARE) {
        size_t ctx = 4;
        ds->N_train = 240;
        ds->N_val   = 60;
        ds->D_in    = ctx * VOCAB_SIZE;
        ds->D_out   = VOCAB_SIZE;
        ds->X_train   = (float *)calloc(ds->N_train * ds->D_in, sizeof(float));
        ds->cls_train = (int *)calloc(ds->N_train, sizeof(int));
        ds->X_val     = (float *)calloc(ds->N_val * ds->D_in, sizeof(float));
        ds->cls_val   = (int *)calloc(ds->N_val, sizeof(int));
        if (!ds->X_train || !ds->cls_train || !ds->X_val || !ds->cls_val) return -1;

        for (size_t n = 0; n < ds->N_train; n++) {
            for (size_t c = 0; c < ctx; c++) {
                int cid = char_to_id(SHAKESPEARE_CORPUS[(n + c) % corpus_len]);
                ds->X_train[n * ds->D_in + c * VOCAB_SIZE + (size_t)cid] = 1.0f;
            }
            ds->cls_train[n] = char_to_id(SHAKESPEARE_CORPUS[(n + ctx) % corpus_len]);
        }
        size_t val_off = (corpus_len > ds->N_val + ctx + 10) ? (corpus_len - ds->N_val - ctx - 1) : ds->N_train;
        for (size_t n = 0; n < ds->N_val; n++) {
            for (size_t c = 0; c < ctx; c++) {
                int cid = char_to_id(SHAKESPEARE_CORPUS[(val_off + n + c) % corpus_len]);
                ds->X_val[n * ds->D_in + c * VOCAB_SIZE + (size_t)cid] = 1.0f;
            }
            ds->cls_val[n] = char_to_id(SHAKESPEARE_CORPUS[(val_off + n + ctx) % corpus_len]);
        }
    } else if (space == WUBU_SPACE_GOKU_2D) {
        ds->N_train = 24; /* variants 0, 1, 2 across 8 families */
        ds->N_val   = 8;  /* variant 3 (unseen interpolated phase/scale) across 8 families */
        ds->D_in    = 256;
        ds->D_out   = 256;
        ds->X_train = (float *)calloc(ds->N_train * 256, sizeof(float));
        ds->Y_train = (float *)calloc(ds->N_train * 256, sizeof(float));
        ds->X_val   = (float *)calloc(ds->N_val * 256, sizeof(float));
        ds->Y_val   = (float *)calloc(ds->N_val * 256, sizeof(float));
        if (!ds->X_train || !ds->Y_train || !ds->X_val || !ds->Y_val) return -1;

        for (size_t n = 0; n < ds->N_train; n++) {
            generate_goku_sprite((int)n, &ds->X_train[n * 256]);
            memcpy(&ds->Y_train[n * 256], &ds->X_train[n * 256], 256 * sizeof(float));
        }
        for (size_t n = 0; n < ds->N_val; n++) {
            generate_goku_sprite((int)(24 + n), &ds->X_val[n * 256]);
            memcpy(&ds->Y_val[n * 256], &ds->X_val[n * 256], 256 * sizeof(float));
        }
    } else {
        size_t ctx = 2;
        ds->N_train = 96;
        ds->N_val   = 24;
        ds->D_in    = ctx * VOCAB_SIZE + 64;
        ds->D_out   = VOCAB_SIZE + 64;
        ds->X_train   = (float *)calloc(ds->N_train * ds->D_in, sizeof(float));
        ds->Y_train   = (float *)calloc(ds->N_train * ds->D_out, sizeof(float));
        ds->cls_train = (int *)calloc(ds->N_train, sizeof(int));
        ds->X_val     = (float *)calloc(ds->N_val * ds->D_in, sizeof(float));
        ds->Y_val     = (float *)calloc(ds->N_val * ds->D_out, sizeof(float));
        ds->cls_val   = (int *)calloc(ds->N_val, sizeof(int));
        if (!ds->X_train || !ds->Y_train || !ds->cls_train || !ds->X_val || !ds->Y_val || !ds->cls_val) return -1;

        float sp[256], p8[64];
        for (size_t n = 0; n < ds->N_train; n++) {
            for (size_t c = 0; c < ctx; c++) {
                int cid = char_to_id(SHAKESPEARE_CORPUS[(n + c) % corpus_len]);
                ds->X_train[n * ds->D_in + c * VOCAB_SIZE + (size_t)cid] = 1.0f;
            }
            ds->cls_train[n] = char_to_id(SHAKESPEARE_CORPUS[(n + ctx) % corpus_len]);
            generate_goku_sprite((int)(n % 24), sp);
            downsample_16_to_8(sp, p8);
            memcpy(&ds->X_train[n * ds->D_in + ctx * VOCAB_SIZE], p8, 64 * sizeof(float));
            memcpy(&ds->Y_train[n * ds->D_out + VOCAB_SIZE], p8, 64 * sizeof(float));
        }
        size_t val_off = (corpus_len > ds->N_val + ctx + 10) ? (corpus_len - ds->N_val - ctx - 1) : ds->N_train;
        for (size_t n = 0; n < ds->N_val; n++) {
            for (size_t c = 0; c < ctx; c++) {
                int cid = char_to_id(SHAKESPEARE_CORPUS[(val_off + n + c) % corpus_len]);
                ds->X_val[n * ds->D_in + c * VOCAB_SIZE + (size_t)cid] = 1.0f;
            }
            ds->cls_val[n] = char_to_id(SHAKESPEARE_CORPUS[(val_off + n + ctx) % corpus_len]);
            generate_goku_sprite((int)(24 + (n % 8)), sp);
            downsample_16_to_8(sp, p8);
            memcpy(&ds->X_val[n * ds->D_in + ctx * VOCAB_SIZE], p8, 64 * sizeof(float));
            memcpy(&ds->Y_val[n * ds->D_out + VOCAB_SIZE], p8, 64 * sizeof(float));
        }
    }
    return 0;
}

static void dataset_destroy(WuBuDatasetV2 *ds)
{
    free(ds->X_train); free(ds->Y_train); free(ds->cls_train);
    free(ds->X_val);   free(ds->Y_val);   free(ds->cls_val);
    memset(ds, 0, sizeof(*ds));
}

/* ---------------- True WuBuMath Nested Hyperbolic Model v2 ---------------- */

typedef struct {
    size_t D_in;
    size_t H0;
    size_t H1;
    size_t D_out;

    /* Flat parameter vector layout (double precision for exact geometry + grad verification):
     *   W_in     [H0 * D_in]   (input tiled projection)
     *   b_in     [H0]
     *   P_cayley [H1 * H1]     (skew-symmetric Cayley generator for SO(H1) rotation R)
     *   M_hyp    [H1 * H1]     (Mobius matvec weight in B_{c1}^{H1})
     *   m_bias   [H1]          (hyperbolic bias in B_{c1}^{H1}, updated via Riemannian Adam!)
     *   W_out    [D_out * H1]  (output tiled projection)
     *   b_out    [D_out]
     *   alpha_c0 [1]           (learnable curvature raw param -> c0 = softplus(alpha_c0) + c_min)
     *   alpha_c1 [1]           (learnable curvature raw param -> c1 = softplus(alpha_c1) + c_min)
     */
    size_t off_W_in, off_b_in, off_P_cayley, off_M_hyp, off_m_bias, off_W_out, off_b_out;
    size_t off_alpha_c0, off_alpha_c1;
    size_t n_params;

    double *params;
    double *adam_m;
    double *adam_v;
    int     adam_t;

    /* Cached float32 copies of W_in and W_out for WuBuTiling / WuBuRegister */
    float  *W_in_f32;
    float  *W_out_f32;
    /* Cached SO(H1) orthogonal rotation R = (I-A)(I+A)^{-1} */
    double *R_so;

    double  c_min;                 /* configurable manifold curvature floor */
    WuBuRAdamState radam_mbias;
} WuBuModelV2;

static void model_sync_caches(WuBuModelV2 *m)
{
    for (size_t i = 0; i < m->H0 * m->D_in; i++)  m->W_in_f32[i]  = (float)m->params[m->off_W_in + i];
    for (size_t i = 0; i < m->D_out * m->H1; i++) m->W_out_f32[i] = (float)m->params[m->off_W_out + i];
    wubu_cayley_so_forward(&m->params[m->off_P_cayley], m->R_so, m->H1);
}

static int model_init(WuBuModelV2 *m, size_t D_in, size_t H0, size_t H1, size_t D_out,
                      double c_min, uint32_t seed)
{
    if (!m || !(c_min > 0.0)) return -1;
    memset(m, 0, sizeof(*m));
    m->D_in  = D_in;
    m->H0    = H0;
    m->H1    = H1;
    m->D_out = D_out;
    m->c_min = c_min;

    size_t off = 0;
    m->off_W_in     = off; off += H0 * D_in;
    m->off_b_in     = off; off += H0;
    m->off_P_cayley = off; off += H1 * H1;
    m->off_M_hyp    = off; off += H1 * H1;
    m->off_m_bias   = off; off += H1;
    m->off_W_out    = off; off += D_out * H1;
    m->off_b_out    = off; off += D_out;
    m->off_alpha_c0 = off; off += 1;
    m->off_alpha_c1 = off; off += 1;
    m->n_params     = off;

    m->params    = (double *)calloc(m->n_params, sizeof(double));
    m->adam_m    = (double *)calloc(m->n_params, sizeof(double));
    m->adam_v    = (double *)calloc(m->n_params, sizeof(double));
    m->W_in_f32  = (float *)calloc(H0 * D_in, sizeof(float));
    m->W_out_f32 = (float *)calloc(D_out * H1, sizeof(float));
    m->R_so      = (double *)calloc(H1 * H1, sizeof(double));
    if (!m->params || !m->adam_m || !m->adam_v || !m->W_in_f32 || !m->W_out_f32 || !m->R_so) return -1;
    if (wubu_radam_init(&m->radam_mbias, H1) != 0) return -2;

    uint32_t rng = seed ? seed : 0x57554255u;
    /* Interior-safe hyperbolic initialization: keeps initial c*||x||^2 in ~0.05..0.30! */
    double sc_in  = 0.18 / sqrt((double)D_in);
    double sc_hyp = 0.25 * sqrt(2.0 / (double)(H1 + H1));
    double sc_out = sqrt(2.0 / (double)(H1 + D_out));

    for (size_t i = 0; i < H0 * D_in; i++)  m->params[m->off_W_in + i]     = rng_uniform(&rng, -sc_in, sc_in);
    for (size_t i = 0; i < H1 * H1; i++)    m->params[m->off_P_cayley + i] = rng_uniform(&rng, -0.05, 0.05);
    for (size_t i = 0; i < H1 * H1; i++)    m->params[m->off_M_hyp + i]    = rng_uniform(&rng, -sc_hyp, sc_hyp);
    for (size_t i = 0; i < H1; i++)         m->params[m->off_M_hyp + i * H1 + i] += 0.5; /* near-identity residual */
    for (size_t i = 0; i < H1; i++)         m->params[m->off_m_bias + i]   = rng_uniform(&rng, -0.03, 0.03);
    for (size_t i = 0; i < D_out * H1; i++) m->params[m->off_W_out + i]    = rng_uniform(&rng, -sc_out, sc_out);

    /* Golden-ratio initial curvatures: c0 = phi^-1, c1 = 1.0 */
    m->params[m->off_alpha_c0] = wubu_raw_from_curvature(wubu_golden_curvature(1), m->c_min);
    m->params[m->off_alpha_c1] = wubu_raw_from_curvature(wubu_golden_curvature(2), m->c_min);

    model_sync_caches(m);
    return 0;
}

static void model_destroy(WuBuModelV2 *m)
{
    free(m->params); free(m->adam_m); free(m->adam_v);
    free(m->W_in_f32); free(m->W_out_f32); free(m->R_so);
    wubu_radam_destroy(&m->radam_mbias);
    memset(m, 0, sizeof(*m));
}

/* ---------------- Worker Context (with Micro-Batch Checkpointing & Telemetry) ---------------- */

typedef struct {
    double r2_min, r2_sum, r2_max;
    size_t count;
} RadiusTelemetry;

static void rad_init(RadiusTelemetry *rt) { rt->r2_min = 1e9; rt->r2_sum = 0.0; rt->r2_max = 0.0; rt->count = 0; }
static void rad_add(RadiusTelemetry *rt, double r2)
{
    if (r2 < rt->r2_min) rt->r2_min = r2;
    if (r2 > rt->r2_max) rt->r2_max = r2;
    rt->r2_sum += r2;
    rt->count++;
}

typedef struct {
    const WuBuModelV2   *model;
    const WuBuDatasetV2 *ds;
    bool                 eval_val;      /* false = train split, true = held-out val split */
    bool                 compute_grads;
    size_t               working_budget_bytes;
    WuBuTileConfig       tile_cfg;
    size_t               peak_working_per_w[16];
    size_t               peak_scratch_per_w[16];
    size_t               untiled_per_w[16];
    size_t               micro_b_per_w[16];
    bool                 budget_over_per_w[16];
    RadiusTelemetry      s0_per_w[16];
    RadiusTelemetry      s1_per_w[16];
} WorkerSharedV2;

static void worker_eval_or_train(int rank, int active_workers, void *shared_ctx,
                                 double *local_grad, size_t n_params,
                                 double *local_loss_out, size_t *local_samples_out)
{
    (void)n_params;
    WorkerSharedV2 *sh = (WorkerSharedV2 *)shared_ctx;
    const WuBuModelV2 *m = sh->model;
    const WuBuDatasetV2 *ds = sh->ds;

    size_t N_all = sh->eval_val ? ds->N_val : ds->N_train;
    const float *X_all = sh->eval_val ? ds->X_val : ds->X_train;
    const float *Y_all = sh->eval_val ? ds->Y_val : ds->Y_train;
    const int *cls_all = sh->eval_val ? ds->cls_val : ds->cls_train;

    size_t start = (N_all * (size_t)rank) / (size_t)active_workers;
    size_t end   = (N_all * (size_t)(rank + 1)) / (size_t)active_workers;
    if (end <= start) { *local_loss_out = 0.0; *local_samples_out = 0; return; }
    size_t shard_B = end - start;

    /* Per-sample micro-batch activation bytes (f32 buffers for tiled I/O) */
    size_t act_bytes_per_sample = (m->H0 + m->H1 + m->D_out) * sizeof(float) * (sh->compute_grads ? 2u : 1u);
    size_t micro_B = wubu_tile_choose_microbatch(shard_B, act_bytes_per_sample,
                                                 sh->tile_cfg.max_scratch_bytes,
                                                 sh->working_budget_bytes);

    WuBuBudgetSet bs;
    wubu_budget_init(&bs);
    WuBuNamedBudget *work_bud = wubu_budget_declare(&bs, "working_set", sh->working_budget_bytes);

    WuBuTileConfig tcfg = sh->tile_cfg;
    tcfg.budget = work_bud;

    size_t act_bytes = micro_B * act_bytes_per_sample;
    wubu_budget_charge(work_bud, act_bytes);

    float *Z0_f32  = (float *)calloc(micro_B * m->H0, sizeof(float));
    float *U1_f32  = (float *)calloc(micro_B * m->H1, sizeof(float));
    float *Y_f32   = (float *)calloc(micro_B * m->D_out, sizeof(float));
    float *dY_f32  = sh->compute_grads ? (float *)calloc(micro_B * m->D_out, sizeof(float)) : NULL;
    float *dU1_f32 = sh->compute_grads ? (float *)calloc(micro_B * m->H1, sizeof(float)) : NULL;
    float *dZ0_f32 = sh->compute_grads ? (float *)calloc(micro_B * m->H0, sizeof(float)) : NULL;

    /* Per-sample small double scratch for exact hyperbolic geometry (stack-sized, <= 64 dims) */
    double z0[64], p0[64], p1_sc[64], p1_rot[64], p1_mv[64], p1[64], u1[64];
    double du1[64], dp1[64], dp1_mv[64], dmb[64], dp1_rot[64], dp1_sc[64], dp0[64], dz0[64];
    double dR_acc[64 * 64];
    if (sh->compute_grads) memset(dR_acc, 0, m->H1 * m->H1 * sizeof(double));

    double c0 = wubu_curvature_from_raw(m->params[m->off_alpha_c0], m->c_min);
    double c1 = wubu_curvature_from_raw(m->params[m->off_alpha_c1], m->c_min);
    double s0 = 1.0 / sqrt(c0);
    double s1 = 1.0 / sqrt(c1);
    double ratio = s1 / s0; /* sqrt(c0 / c1) */
    size_t copy_h = (m->H0 < m->H1) ? m->H0 : m->H1;

    const double *b_in   = &m->params[m->off_b_in];
    const double *M_hyp  = &m->params[m->off_M_hyp];
    const double *m_bias = &m->params[m->off_m_bias];
    const double *b_out  = &m->params[m->off_b_out];

    double *g_W_in   = sh->compute_grads ? &local_grad[m->off_W_in]     : NULL;
    double *g_b_in   = sh->compute_grads ? &local_grad[m->off_b_in]     : NULL;
    double *g_P_cay  = sh->compute_grads ? &local_grad[m->off_P_cayley] : NULL;
    double *g_M_hyp  = sh->compute_grads ? &local_grad[m->off_M_hyp]    : NULL;
    double *g_m_bias = sh->compute_grads ? &local_grad[m->off_m_bias]   : NULL;
    double *g_W_out  = sh->compute_grads ? &local_grad[m->off_W_out]    : NULL;
    double *g_b_out  = sh->compute_grads ? &local_grad[m->off_b_out]    : NULL;

    float *dW_in_f32  = sh->compute_grads ? (float *)calloc(m->H0 * m->D_in, sizeof(float)) : NULL;
    float *dW_out_f32 = sh->compute_grads ? (float *)calloc(m->D_out * m->H1, sizeof(float)) : NULL;

    double loss_sum = 0.0;
    double dc0_acc = 0.0, dc1_acc = 0.0;
    size_t peak_scratch = 0, max_untiled = 0;
    RadiusTelemetry rt0, rt1;
    rad_init(&rt0); rad_init(&rt1);

    WuBuTileStats st;
    WuBuBallShell sh0 = { m->H0, c0, s0 };
    WuBuBallShell sh1 = { m->H1, c1, s1 };

    for (size_t mb0 = 0; mb0 < shard_B; mb0 += micro_B) {
        size_t bm = (mb0 + micro_B <= shard_B) ? micro_B : (shard_B - mb0);
        const float *X_mb = &X_all[(start + mb0) * m->D_in];

        /* 1. Tiled input projection: Z0 = X_mb * W_in^T + b_in */
        wubu_tiled_gemm(bm, m->H0, m->D_in, X_mb, false, m->W_in_f32, true, Z0_f32, false, &tcfg, &st);
        if (st.scratch_bytes_used > peak_scratch) peak_scratch = st.scratch_bytes_used;
        size_t full_untiled = (shard_B * m->D_in + m->D_in * m->H0 + shard_B * m->H0) * sizeof(float);
        if (full_untiled > max_untiled) max_untiled = full_untiled;

        /* 2. Forward through exact WuBuMath nested Poincare shells (Shell 0 -> SO(H1) -> Mobius MV + bias -> log_0) */
        for (size_t b = 0; b < bm; b++) {
            for (size_t j = 0; j < m->H0; j++) z0[j] = (double)Z0_f32[b * m->H0 + j] + b_in[j];
            wubu_exp_map_zero(c0, z0, p0, m->H0);
            rad_add(&rt0, c0 * wubu_vec_norm_sq(p0, m->H0));

            wubu_shell_transition(&sh0, &sh1, m->R_so, p0, p1_rot);
            wubu_mobius_matvec(c1, M_hyp, p1_rot, p1_mv, m->H1, m->H1);
            wubu_mobius_add(c1, p1_mv, m_bias, p1, m->H1);
            rad_add(&rt1, c1 * wubu_vec_norm_sq(p1, m->H1));

            wubu_log_map_zero(c1, p1, u1, m->H1);
            for (size_t j = 0; j < m->H1; j++) U1_f32[b * m->H1 + j] = (float)u1[j];
        }

        /* 3. Tiled output projection: Y = U1 * W_out^T + b_out */
        wubu_tiled_gemm(bm, m->D_out, m->H1, U1_f32, false, m->W_out_f32, true, Y_f32, false, &tcfg, &st);
        if (st.scratch_bytes_used > peak_scratch) peak_scratch = st.scratch_bytes_used;

        /* 4. Loss & dY */
        for (size_t b = 0; b < bm; b++) {
            size_t idx = start + mb0 + b;
            float *yb  = &Y_f32[b * m->D_out];
            float *dyb = sh->compute_grads ? &dY_f32[b * m->D_out] : NULL;
            for (size_t j = 0; j < m->D_out; j++) yb[j] += (float)b_out[j];

            if (ds->space == WUBU_SPACE_SHAKESPEARE) {
                int tgt = cls_all[idx];
                double mx = yb[0];
                for (size_t j = 1; j < m->D_out; j++) if (yb[j] > mx) mx = yb[j];
                double probs[VOCAB_SIZE], sum_e = 0.0;
                for (size_t j = 0; j < m->D_out; j++) { probs[j] = exp((double)yb[j] - mx); sum_e += probs[j]; }
                for (size_t j = 0; j < m->D_out; j++) probs[j] /= sum_e;
                double pt = probs[tgt] > 1e-12 ? probs[tgt] : 1e-12;
                loss_sum += -log(pt);
                if (dyb) {
                    for (size_t j = 0; j < m->D_out; j++) dyb[j] = (float)(probs[j] - ((int)j == tgt ? 1.0 : 0.0));
                }
            } else if (ds->space == WUBU_SPACE_GOKU_2D) {
                const float *tb = &Y_all[idx * m->D_out];
                double mse = 0.0;
                double inv_d = 2.0 / (double)m->D_out;
                for (size_t j = 0; j < m->D_out; j++) {
                    double pred = 1.0 / (1.0 + exp(-(double)yb[j]));
                    double diff = pred - (double)tb[j];
                    mse += diff * diff;
                    if (dyb) dyb[j] = (float)(inv_d * diff * pred * (1.0 - pred));
                }
                loss_sum += mse / (double)m->D_out;
            } else {
                int tgt = cls_all[idx];
                double mx = yb[0];
                for (size_t j = 1; j < VOCAB_SIZE; j++) if (yb[j] > mx) mx = yb[j];
                double probs[VOCAB_SIZE], sum_e = 0.0;
                for (size_t j = 0; j < VOCAB_SIZE; j++) { probs[j] = exp((double)yb[j] - mx); sum_e += probs[j]; }
                for (size_t j = 0; j < VOCAB_SIZE; j++) probs[j] /= sum_e;
                double pt = probs[tgt] > 1e-12 ? probs[tgt] : 1e-12;
                double ce = -log(pt);
                if (dyb) {
                    for (size_t j = 0; j < VOCAB_SIZE; j++) dyb[j] = (float)(probs[j] - ((int)j == tgt ? 1.0 : 0.0));
                }
                const float *tb = &Y_all[idx * m->D_out + VOCAB_SIZE];
                double mse = 0.0, vis_w = 4.0, inv_v = 2.0 * vis_w / 64.0;
                for (size_t j = 0; j < 64; j++) {
                    double pred = 1.0 / (1.0 + exp(-(double)yb[VOCAB_SIZE + j]));
                    double diff = pred - (double)tb[j];
                    mse += diff * diff;
                    if (dyb) dyb[VOCAB_SIZE + j] = (float)(inv_v * diff * pred * (1.0 - pred));
                }
                loss_sum += ce + vis_w * (mse / 64.0);
            }
        }

        if (!sh->compute_grads) continue;

        /* 5. Backward output layer via WuBuTiling */
        memset(dW_out_f32, 0, m->D_out * m->H1 * sizeof(float));
        wubu_tiled_gemm(m->D_out, m->H1, bm, dY_f32, true, U1_f32, false, dW_out_f32, false, &tcfg, &st);
        if (st.scratch_bytes_used > peak_scratch) peak_scratch = st.scratch_bytes_used;
        for (size_t i = 0; i < m->D_out * m->H1; i++) g_W_out[i] += (double)dW_out_f32[i];
        for (size_t b = 0; b < bm; b++) {
            for (size_t j = 0; j < m->D_out; j++) g_b_out[j] += (double)dY_f32[b * m->D_out + j];
        }

        wubu_tiled_gemm(bm, m->H1, m->D_out, dY_f32, false, m->W_out_f32, false, dU1_f32, false, &tcfg, &st);
        if (st.scratch_bytes_used > peak_scratch) peak_scratch = st.scratch_bytes_used;

        /* 6. Activation-checkpointed exact backward through hyperbolic shells (recomputes shell state per sample!) */
        for (size_t b = 0; b < bm; b++) {
            /* Recompute shell activations from Z0 (activation checkpointing!) */
            for (size_t j = 0; j < m->H0; j++) z0[j] = (double)Z0_f32[b * m->H0 + j] + b_in[j];
            wubu_exp_map_zero(c0, z0, p0, m->H0);
            for (size_t j = 0; j < copy_h; j++) p1_sc[j] = ratio * p0[j];
            for (size_t j = copy_h; j < m->H1; j++) p1_sc[j] = 0.0;
            for (size_t r = 0; r < m->H1; r++) {
                double s = 0.0;
                for (size_t j = 0; j < m->H1; j++) s += m->R_so[r * m->H1 + j] * p1_sc[j];
                p1_rot[r] = s;
            }
            wubu_mobius_matvec(c1, M_hyp, p1_rot, p1_mv, m->H1, m->H1);
            wubu_mobius_add(c1, p1_mv, m_bias, p1, m->H1);

            for (size_t j = 0; j < m->H1; j++) du1[j] = (double)dU1_f32[b * m->H1 + j];

            double dc1_log = 0.0, dc1_add = 0.0, dc1_mv = 0.0, dc0_exp = 0.0;
            wubu_log_map_zero_bwd(c1, p1, du1, dp1, &dc1_log, m->H1);
            /* Intrinsic conformal-volume regularizer: L_conf = -lambda_rad * log(1 - c*||p||^2)
             * = lambda_rad * log(lambda_c(p)/2). Smoothly prevents boundary collapse with zero hard clamping. */
            const double lambda_rad = 0.45;
            {
                double nsq1 = wubu_vec_norm_sq(p1, m->H1);
                double om1  = 1.0 - c1 * nsq1;
                if (om1 < 1e-4) om1 = 1e-4;
                double coef1 = (2.0 * lambda_rad * c1) / om1;
                for (size_t j = 0; j < m->H1; j++) dp1[j] += coef1 * p1[j];
                dc1_acc += (lambda_rad * nsq1) / om1;
            }
            wubu_mobius_add_bwd(c1, p1_mv, m_bias, dp1, dp1_mv, dmb, &dc1_add, m->H1);
            for (size_t j = 0; j < m->H1; j++) g_m_bias[j] += dmb[j];

            wubu_mobius_matvec_bwd(c1, M_hyp, p1_rot, dp1_mv, g_M_hyp, dp1_rot, &dc1_mv, m->H1, m->H1);

            /* Backward through SO(H1) rotation: p1_rot = R * p1_sc */
            for (size_t r = 0; r < m->H1; r++) {
                for (size_t j = 0; j < m->H1; j++) dR_acc[r * m->H1 + j] += dp1_rot[r] * p1_sc[j];
            }
            for (size_t j = 0; j < m->H1; j++) {
                double s = 0.0;
                for (size_t r = 0; r < m->H1; r++) s += m->R_so[r * m->H1 + j] * dp1_rot[r];
                dp1_sc[j] = s;
            }

            /* Backward through shell scale ratio = sqrt(c0 / c1) */
            memset(dp0, 0, m->H0 * sizeof(double));
            double d_ratio = 0.0;
            for (size_t j = 0; j < copy_h; j++) {
                dp0[j] = ratio * dp1_sc[j];
                d_ratio += dp1_sc[j] * p0[j];
            }
            double dc0_tr = d_ratio * (0.5 * ratio / c0);
            double dc1_tr = d_ratio * (-0.5 * ratio / c1);

            {
                double nsq0 = wubu_vec_norm_sq(p0, m->H0);
                double om0  = 1.0 - c0 * nsq0;
                if (om0 < 1e-4) om0 = 1e-4;
                double coef0 = (2.0 * lambda_rad * c0) / om0;
                for (size_t j = 0; j < m->H0; j++) dp0[j] += coef0 * p0[j];
                dc0_acc += (lambda_rad * nsq0) / om0;
            }
            wubu_exp_map_zero_bwd(c0, z0, dp0, dz0, &dc0_exp, m->H0);
            for (size_t j = 0; j < m->H0; j++) {
                dZ0_f32[b * m->H0 + j] = (float)dz0[j];
                g_b_in[j] += dz0[j];
            }

            dc0_acc += dc0_exp + dc0_tr;
            dc1_acc += dc1_log + dc1_add + dc1_mv + dc1_tr;
        }

        /* 7. Backward input layer via WuBuTiling */
        memset(dW_in_f32, 0, m->H0 * m->D_in * sizeof(float));
        wubu_tiled_gemm(m->H0, m->D_in, bm, dZ0_f32, true, X_mb, false, dW_in_f32, false, &tcfg, &st);
        if (st.scratch_bytes_used > peak_scratch) peak_scratch = st.scratch_bytes_used;
        for (size_t i = 0; i < m->H0 * m->D_in; i++) g_W_in[i] += (double)dW_in_f32[i];
    }

    if (sh->compute_grads) {
        wubu_cayley_so_backward(&m->params[m->off_P_cayley], m->R_so, dR_acc, g_P_cay, m->H1);
        local_grad[m->off_alpha_c0] += dc0_acc * wubu_curvature_d_raw(m->params[m->off_alpha_c0]);
        local_grad[m->off_alpha_c1] += dc1_acc * wubu_curvature_d_raw(m->params[m->off_alpha_c1]);
    }

    wubu_budget_release(work_bud, act_bytes);

    if (rank >= 0 && rank < 16) {
        sh->peak_working_per_w[rank] = work_bud->peak;
        sh->peak_scratch_per_w[rank] = peak_scratch;
        sh->untiled_per_w[rank]      = max_untiled;
        sh->micro_b_per_w[rank]      = micro_B;
        sh->budget_over_per_w[rank]  = wubu_budget_any_over(&bs);
        sh->s0_per_w[rank]           = rt0;
        sh->s1_per_w[rank]           = rt1;
    }

    *local_loss_out    = loss_sum;
    *local_samples_out = shard_B;

    free(Z0_f32); free(U1_f32); free(Y_f32);
    free(dY_f32); free(dU1_f32); free(dZ0_f32);
    free(dW_in_f32); free(dW_out_f32);
}

static void sample_shakespeare(const WuBuModelV2 *m, const WuBuTileConfig *tcfg, char out[96])
{
    size_t ctx = 4;
    int buf[4];
    for (size_t c = 0; c < ctx; c++) {
        buf[c] = char_to_id(SHAKESPEARE_CORPUS[c]);
        out[c] = VOCAB_CHARS[buf[c]];
    }
    float x[4 * VOCAB_SIZE], z0f[64], u1f[64], yf[VOCAB_SIZE];
    double z0[64], p0[64], p1_rot[64], p1_mv[64], p1[64], u1[64];
    double c0 = wubu_curvature_from_raw(m->params[m->off_alpha_c0], m->c_min);
    double c1 = wubu_curvature_from_raw(m->params[m->off_alpha_c1], m->c_min);
    WuBuBallShell sh0 = { m->H0, c0, 1.0 / sqrt(c0) };
    WuBuBallShell sh1 = { m->H1, c1, 1.0 / sqrt(c1) };

    for (size_t t = ctx; t < 56; t++) {
        memset(x, 0, sizeof(x));
        for (size_t c = 0; c < ctx; c++) x[c * VOCAB_SIZE + (size_t)buf[c]] = 1.0f;
        wubu_tiled_gemm(1, m->H0, m->D_in, x, false, m->W_in_f32, true, z0f, false, tcfg, NULL);
        for (size_t j = 0; j < m->H0; j++) z0[j] = (double)z0f[j] + m->params[m->off_b_in + j];
        wubu_exp_map_zero(c0, z0, p0, m->H0);
        wubu_shell_transition(&sh0, &sh1, m->R_so, p0, p1_rot);
        wubu_mobius_matvec(c1, &m->params[m->off_M_hyp], p1_rot, p1_mv, m->H1, m->H1);
        wubu_mobius_add(c1, p1_mv, &m->params[m->off_m_bias], p1, m->H1);
        wubu_log_map_zero(c1, p1, u1, m->H1);
        for (size_t j = 0; j < m->H1; j++) u1f[j] = (float)u1[j];
        wubu_tiled_gemm(1, m->D_out, m->H1, u1f, false, m->W_out_f32, true, yf, false, tcfg, NULL);
        for (size_t j = 0; j < m->D_out; j++) yf[j] += (float)m->params[m->off_b_out + j];

        int best = 0;
        for (int j = 1; j < VOCAB_SIZE; j++) if (yf[j] > yf[best]) best = j;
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
    cfg.c_min      = 0.05;
    cfg.seed       = 20261224u;

    if (space == WUBU_SPACE_SHAKESPEARE) {
        cfg.steps         = 45;
        cfg.learning_rate = 0.008;
    } else if (space == WUBU_SPACE_GOKU_2D) {
        cfg.steps         = 60;
        cfg.learning_rate = 0.012;
    } else {
        cfg.steps         = 45;
        cfg.learning_rate = 0.008;
    }

    switch (tier) {
        case WUBU_TIER_TINY:
            cfg.num_workers          = 1;
            cfg.tile_budget_bytes    = 16u * 1024u;
            cfg.working_budget_bytes = 32u * 1024u;
            cfg.use_register_f16     = true;
            cfg.elastic_hive_test    = false;
            break;
        case WUBU_TIER_MID:
            cfg.num_workers          = 2;
            cfg.tile_budget_bytes    = 64u * 1024u;
            cfg.working_budget_bytes = 128u * 1024u;
            cfg.use_register_f16     = false;
            cfg.elastic_hive_test    = false;
            break;
        case WUBU_TIER_HIVE:
        default:
            cfg.num_workers          = 4;
            cfg.tile_budget_bytes    = 128u * 1024u;
            cfg.working_budget_bytes = 256u * 1024u;
            cfg.use_register_f16     = false;
            cfg.elastic_hive_test    = true;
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
    if (!(cfg->c_min > 0.0) || !isfinite(cfg->c_min)) return -1;
    memset(res_out, 0, sizeof(*res_out));

    WuBuDatasetV2 ds;
    if (dataset_build(&ds, cfg->space) != 0) return -2;

    size_t H0 = 24;
    size_t H1 = 24;
    WuBuModelV2 model;
    if (model_init(&model, ds.D_in, H0, H1, ds.D_out, cfg->c_min, cfg->seed) != 0) {
        dataset_destroy(&ds);
        return -3;
    }

    WuBuComputeHive hive;
    if (wubu_compute_hive_init(&hive, cfg->num_workers, model.n_params) != 0) {
        model_destroy(&model);
        dataset_destroy(&ds);
        return -4;
    }

    WorkerSharedV2 sh;
    memset(&sh, 0, sizeof(sh));
    sh.model                      = &model;
    sh.ds                         = &ds;
    sh.working_budget_bytes       = cfg->working_budget_bytes ? cfg->working_budget_bytes : (cfg->tile_budget_bytes * 2u);
    sh.tile_cfg.max_scratch_bytes = cfg->tile_budget_bytes;
    sh.tile_cfg.order             = cfg->tile_order;
    sh.tile_cfg.use_register_f16  = cfg->use_register_f16;

    WuBuHiveCtx hctx = { &hive, worker_eval_or_train, &sh, 0.0 };
    WuBuNestLevel hive_lvl = wubu_hive_nest_level(&hctx);

    res_out->c0_init = wubu_curvature_from_raw(model.params[model.off_alpha_c0], model.c_min);
    res_out->c1_init = wubu_curvature_from_raw(model.params[model.off_alpha_c1], model.c_min);

    double t0 = now_ms();

    /* Initial validation loss */
    sh.eval_val = true; sh.compute_grads = false;
    double init_val_loss = 0.0, dummy = 0.0;
    wubu_nest_execute(&hive_lvl, NULL, &dummy, sizeof(dummy), &init_val_loss);

    double init_train_loss = 0.0, final_train_loss = 0.0;
    size_t peak_working = 0, peak_scratch = 0, max_untiled = 0, micro_b = 0;
    bool any_over = false;

    double beta1 = 0.9, beta2 = 0.999, eps = 1e-8;
    int drop_step = cfg->steps / 3;
    int join_step = (2 * cfg->steps) / 3;

    for (int step = 0; step < cfg->steps; step++) {
        /* Elastic Hive demonstration: drop 1 worker in O(1) at step/3, rejoin at 2*step/3! */
        if (cfg->elastic_hive_test && cfg->num_workers >= 2) {
            if (step == drop_step) wubu_compute_hive_drop_worker(&hive);
            if (step == join_step) wubu_compute_hive_add_worker(&hive);
        }

        sh.eval_val = false; sh.compute_grads = true;
        double step_loss = 0.0;
        if (wubu_nest_execute(&hive_lvl, NULL, &dummy, sizeof(dummy), &step_loss) != 0) {
            wubu_compute_hive_destroy(&hive); model_destroy(&model); dataset_destroy(&ds);
            return -5;
        }
        if (step == 0) init_train_loss = step_loss;
        final_train_loss = step_loss;

        for (int w = 0; w < hive.active_workers && w < 16; w++) {
            if (sh.peak_working_per_w[w] > peak_working) peak_working = sh.peak_working_per_w[w];
            if (sh.peak_scratch_per_w[w] > peak_scratch) peak_scratch = sh.peak_scratch_per_w[w];
            if (sh.untiled_per_w[w] > max_untiled)       max_untiled  = sh.untiled_per_w[w];
            if (micro_b == 0 || sh.micro_b_per_w[w] < micro_b) micro_b = sh.micro_b_per_w[w];
            if (sh.budget_over_per_w[w]) any_over = true;
        }

        /* Decoupled AdamW for W_in, b_in, P_cayley, M_hyp, W_out, b_out, alpha_c0, alpha_c1
         * Weight decay on W_in / M_hyp / W_out regularizes generalization AND keeps
         * tangent inputs naturally inside the Poincare ball interior without clamping. */
        model.adam_t++;
        double bc1 = 1.0 - pow(beta1, (double)model.adam_t);
        double bc2 = 1.0 - pow(beta2, (double)model.adam_t);
        for (size_t i = 0; i < model.n_params; i++) {
            if (i >= model.off_m_bias && i < model.off_m_bias + model.H1) continue;
            double g = hive.agg_grad[i];
            if (g > 5.0) g = 5.0;
            if (g < -5.0) g = -5.0;
            bool is_curv = (i == model.off_alpha_c0 || i == model.off_alpha_c1);
            bool is_mat  = (i < model.off_b_in)
                        || (i >= model.off_M_hyp && i < model.off_m_bias)
                        || (i >= model.off_W_out && i < model.off_b_out);
            double lr_i = is_curv ? (cfg->learning_rate * 0.5) : cfg->learning_rate;
            double wd   = is_mat ? 0.08 : 0.0;
            model.adam_m[i] = beta1 * model.adam_m[i] + (1.0 - beta1) * g;
            model.adam_v[i] = beta2 * model.adam_v[i] + (1.0 - beta2) * g * g;
            double mh = model.adam_m[i] / bc1;
            double vh = model.adam_v[i] / bc2;
            model.params[i] -= lr_i * (mh / (sqrt(vh) + eps) + wd * model.params[i]);
        }

        /* True Riemannian Adam (parallel transport + non-origin exp_x) for m_bias in B_{c1}^{H1} */
        double c1_cur = wubu_curvature_from_raw(model.params[model.off_alpha_c1], model.c_min);
        wubu_radam_step(&model.radam_mbias, c1_cur,
                        &model.params[model.off_m_bias],
                        &hive.agg_grad[model.off_m_bias],
                        cfg->learning_rate * 0.35);

        model_sync_caches(&model);
    }

    /* Final train + held-out validation evaluation + shell radius telemetry */
    sh.eval_val = false; sh.compute_grads = false;
    wubu_nest_execute(&hive_lvl, NULL, &dummy, sizeof(dummy), &final_train_loss);

    sh.eval_val = true; sh.compute_grads = false;
    double final_val_loss = 0.0;
    wubu_nest_execute(&hive_lvl, NULL, &dummy, sizeof(dummy), &final_val_loss);

    double s0_min = 1e9, s0_sum = 0.0, s0_max = 0.0; size_t s0_n = 0;
    double s1_min = 1e9, s1_sum = 0.0, s1_max = 0.0; size_t s1_n = 0;
    for (int w = 0; w < hive.active_workers && w < 16; w++) {
        if (sh.s0_per_w[w].count > 0) {
            if (sh.s0_per_w[w].r2_min < s0_min) s0_min = sh.s0_per_w[w].r2_min;
            if (sh.s0_per_w[w].r2_max > s0_max) s0_max = sh.s0_per_w[w].r2_max;
            s0_sum += sh.s0_per_w[w].r2_sum; s0_n += sh.s0_per_w[w].count;
        }
        if (sh.s1_per_w[w].count > 0) {
            if (sh.s1_per_w[w].r2_min < s1_min) s1_min = sh.s1_per_w[w].r2_min;
            if (sh.s1_per_w[w].r2_max > s1_max) s1_max = sh.s1_per_w[w].r2_max;
            s1_sum += sh.s1_per_w[w].r2_sum; s1_n += sh.s1_per_w[w].count;
        }
    }

    double t1 = now_ms();

    res_out->space                   = cfg->space;
    res_out->num_workers             = cfg->num_workers;
    res_out->working_budget_bytes    = sh.working_budget_bytes;
    res_out->peak_working_bytes      = peak_working;
    res_out->peak_tile_scratch_bytes = peak_scratch;
    res_out->untiled_working_bytes   = max_untiled;
    res_out->micro_batch_size        = micro_b;
    res_out->total_params            = model.n_params;
    res_out->budget_over             = any_over;
    res_out->init_train_loss         = init_train_loss;
    res_out->final_train_loss        = final_train_loss;
    res_out->init_val_loss           = init_val_loss;
    res_out->final_val_loss          = final_val_loss;
    res_out->shell0_r2_min           = s0_n ? s0_min : 0.0;
    res_out->shell0_r2_mean          = s0_n ? (s0_sum / (double)s0_n) : 0.0;
    res_out->shell0_r2_max           = s0_n ? s0_max : 0.0;
    res_out->shell1_r2_min           = s1_n ? s1_min : 0.0;
    res_out->shell1_r2_mean          = s1_n ? (s1_sum / (double)s1_n) : 0.0;
    res_out->shell1_r2_max           = s1_n ? s1_max : 0.0;
    res_out->c0_final                = wubu_curvature_from_raw(model.params[model.off_alpha_c0], model.c_min);
    res_out->c1_final                = wubu_curvature_from_raw(model.params[model.off_alpha_c1], model.c_min);
    res_out->so_orthog_err           = wubu_orthogonality_error(model.R_so, model.H1);
    res_out->elapsed_ms              = t1 - t0;

    if (cfg->space == WUBU_SPACE_SHAKESPEARE) {
        res_out->init_val_metric  = exp(init_val_loss);
        res_out->final_val_metric = exp(final_val_loss);
        WuBuTileConfig stcfg = sh.tile_cfg;
        stcfg.budget = NULL;
        sample_shakespeare(&model, &stcfg, res_out->sample_text);
    } else if (cfg->space == WUBU_SPACE_GOKU_2D) {
        res_out->init_val_metric  = 10.0 * log10(1.0 / (init_val_loss  > 1e-12 ? init_val_loss  : 1e-12));
        res_out->final_val_metric = 10.0 * log10(1.0 / (final_val_loss > 1e-12 ? final_val_loss : 1e-12));
    } else {
        res_out->init_val_metric  = init_val_loss;
        res_out->final_val_metric = 100.0 * (1.0 - (final_val_loss / (init_val_loss > 1e-12 ? init_val_loss : 1.0)));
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
        case WUBU_TIER_TINY: return "Tiny-Compute (1W, 32KB, f16-reg)";
        case WUBU_TIER_MID:  return "Mid-Compute  (2W, 128KB, Z-order)";
        case WUBU_TIER_HIVE: return "Hive-Compute (4W, 256KB, Elastic)";
        default:             return "Unknown Tier";
    }
}
