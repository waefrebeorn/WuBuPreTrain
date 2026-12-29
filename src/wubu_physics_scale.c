/*
 * wubu_physics_scale.c -- Bidirectional Physics-Bounded Atomic Scaling.
 *
 * Growth: exact function-preserving ball-shell nesting and FFN widening
 * (GradMax-aligned new input directions, zero-init output projections).
 * Shrink: Fisher-weighted ridge spectral folding of FFN neurons into the
 * surviving basis, and Mobius/geodesic ball-shell fusion with residual
 * absorption. Every decision is bounded by configurable physics thresholds
 * and a held-out BPC rollback guard.
 */
#include "wubu_physics_scale.h"
#include "wubu_plato_key.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#if defined(__unix__) || defined(__APPLE__)
#include <sys/resource.h>
#endif

#define WUBU_SCALE_EPS 1e-12

/* =====================================================================
 * Small deterministic utilities
 * ===================================================================== */

static uint64_t scale_splitmix(uint64_t *s)
{
    if (*s == 0ULL) *s = 0x9e3779b97f4a7c15ULL;
    *s += 0x9e3779b97f4a7c15ULL;
    uint64_t z = *s;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static double scale_urand(uint64_t *s)
{
    uint64_t z = scale_splitmix(s);
    return ((double)(z >> 11) * (1.0 / 9007199254740992.0)) * 2.0 - 1.0;
}

static size_t min_size(size_t a, size_t b) { return (a < b) ? a : b; }
static double clamp_d(double x, double lo, double hi)
{
    return (x < lo) ? lo : ((x > hi) ? hi : x);
}

static size_t scale_delta_rank(const WuBuConfig *cfg)
{
    uint32_t r = cfg->delta_rank;
    if (r == 0u) r = (cfg->n_heads > 0u) ? (cfg->d_model / cfg->n_heads) : 0u;
    if (r > 32u) r = 32u;
    return (size_t)r;
}

static double scale_curv_floor(const WuBuConfig *cfg, uint32_t layer)
{
    double base = (cfg->c_min_base > 0.0f) ? (double)cfg->c_min_base : 0.05;
    double ratio = (cfg->c_min_ratio > 0.0f) ? (double)cfg->c_min_ratio : WUBU_PHI;
    return base * pow(ratio, (double)layer);
}

static double scale_softplus_inv(double y)
{
    if (y <= 1e-6) return -30.0;
    if (y > 25.0) return y;
    return log(expm1(y));
}

static double scale_alpha_from_c(const WuBuConfig *cfg, double c, uint32_t layer)
{
    double y = c - scale_curv_floor(cfg, layer);
    return scale_softplus_inv(y);
}

static double scale_c_from_alpha(const WuBuConfig *cfg, double alpha, uint32_t layer)
{
    double sp = (alpha > 25.0) ? alpha : log1p(exp(alpha));
    return sp + scale_curv_floor(cfg, layer);
}

static void scale_copy_block(float *dst, size_t doff, const float *src, size_t soff, size_t n)
{
    if (n == 0u) return;
    memcpy(dst + doff, src + soff, n * sizeof(float));
}

static size_t scale_patch_block_len(const WuBuModel *m)
{
    if (m->cfg.patch_size <= 1u) return 0u;
    const size_t P = (size_t)m->cfg.patch_size;
    const size_t D = (size_t)m->cfg.d_model;
    size_t len = D * D + 1u + P * D + D * D + P * D;
    if (m->cfg.patch_attn_pool != 0u) len += D;
    if (m->cfg.patch_ent_learn_bias != 0u) len += 1u;
    if (m->cfg.patch_local_rec != 0u)
        len += D * WUBU_MODEL_CONV_K + D + D + D * D;
    return len;
}

static void scale_copy_meta(WuBuModel *dst, const WuBuModel *src)
{
    dst->step = src->step;
    dst->tokens_seen = src->tokens_seen;
    dst->sampler_rng = src->sampler_rng;
    dst->schedule_steps_done = src->schedule_steps_done;
    dst->saved_num_workers = src->saved_num_workers;
    dst->opt_cold_start = src->opt_cold_start;
    dst->best_val_bpc = src->best_val_bpc;
    dst->best_val_step = src->best_val_step;
    dst->last_train_loss = src->last_train_loss;
    dst->shuffle_seed = src->shuffle_seed;
    dst->data_fp = src->data_fp;
    dst->hive_sync_rounds = src->hive_sync_rounds;
    dst->last_lr_max = src->last_lr_max;
    dst->last_weight_decay = src->last_weight_decay;
    dst->last_grad_clip = src->last_grad_clip;
    dst->ema_steps = src->ema_steps;
}

static int scale_alloc_opt(WuBuModel *dst, const WuBuModel *src)
{
    if (!src) return 0;
    if (src->opt_m && src->opt_v) {
        dst->opt_m = (float *)calloc(dst->n_params, sizeof(float));
        dst->opt_v = (float *)calloc(dst->n_params, sizeof(float));
        if (!dst->opt_m || !dst->opt_v) return -1;
    }
    if (src->opt_muon) {
        dst->opt_muon = (float *)calloc(dst->n_params, sizeof(float));
        if (!dst->opt_muon) return -1;
    }
    if (src->ema_params) {
        dst->ema_params = (float *)calloc(dst->n_params, sizeof(float));
        if (!dst->ema_params) return -1;
    }
    return 0;
}

/* =====================================================================
 * Layout-aware whole-model tensor transfer
 * ===================================================================== */

typedef struct {
    int      mode;          /* 0 = same, 1 = widen, 2 = fold */
    uint32_t new_F;
    const uint32_t *keep;   /* [new_F] source neuron indices (fold) */
    const uint32_t *rem;    /* [n_removed] removed source indices (fold) */
    const double   *coef;   /* [n_removed * new_F] ridge fold coefficients */
    uint32_t n_removed;
    const float    *fill_gate; /* [(new_F - old_F) * D] GradMax rows (widen) */
    const float    *fill_up;
} ScaleFfnPlan;

static void scale_copy_global_blocks(float *dst, const WuBuModel *dm,
                                     const float *src, const WuBuModel *sm)
{
    const size_t V = (size_t)dm->cfg.vocab_size;
    const size_t D = (size_t)dm->cfg.d_model;
    scale_copy_block(dst, dm->off_emb, src, sm->off_emb, V * D);
    if (dm->off_bigram_emb != SIZE_MAX && sm->off_bigram_emb != SIZE_MAX)
        scale_copy_block(dst, dm->off_bigram_emb, src, sm->off_bigram_emb, 1024u * D);
    if (dm->cfg.tie_embeddings == 0u) {
        if (dm->cfg.lm_rank > 0u && dm->off_lm_up != SIZE_MAX && dm->off_lm_dn != SIZE_MAX) {
            const size_t R = (size_t)dm->cfg.lm_rank;
            scale_copy_block(dst, dm->off_lm_up, src, sm->off_lm_up, R * D);
            scale_copy_block(dst, dm->off_lm_dn, src, sm->off_lm_dn, V * R);
        } else if (dm->off_lm_w != SIZE_MAX) {
            scale_copy_block(dst, dm->off_lm_w, src, sm->off_lm_w, V * D);
        }
    }
    scale_copy_block(dst, dm->off_ln_f, src, sm->off_ln_f, D);
    scale_copy_block(dst, dm->off_lm_b, src, sm->off_lm_b, V);

    if (dm->off_loop_res_w != SIZE_MAX && sm->off_loop_res_w != SIZE_MAX) {
        size_t n = min_size((size_t)dm->cfg.n_loops, (size_t)sm->cfg.n_loops);
        scale_copy_block(dst, dm->off_loop_res_w, src, sm->off_loop_res_w, n);
    }
    if (dm->cfg.mtp_steps > 1u && sm->cfg.mtp_steps > 1u) {
        size_t hd = min_size((size_t)dm->cfg.mtp_steps, (size_t)sm->cfg.mtp_steps) - 1u;
        size_t stride = min_size(dm->mtp_stride, sm->mtp_stride);
        scale_copy_block(dst, dm->off_mtp, src, sm->off_mtp, hd * stride);
    }
    if (dm->cfg.patch_size > 1u && sm->cfg.patch_size > 1u) {
        size_t plen = min_size(scale_patch_block_len(dm), scale_patch_block_len(sm));
        scale_copy_block(dst, dm->off_patch_enc_w_in, src, sm->off_patch_enc_w_in, plen);
    }
    if (dm->off_ngram_emb != SIZE_MAX && sm->off_ngram_emb != SIZE_MAX) {
        size_t nb = min_size((size_t)dm->cfg.ngram_buckets, (size_t)sm->cfg.ngram_buckets);
        scale_copy_block(dst, dm->off_ngram_emb, src, sm->off_ngram_emb, 3u * nb * D);
    }
}

static void scale_copy_ffn(float *dst, const WuBuModel *dm,
                           const float *src, const WuBuModel *sm,
                           const ScaleFfnPlan *plan)
{
    const size_t D = (size_t)dm->cfg.d_model;
    const uint32_t F0 = sm->cfg.d_ff;
    const uint32_t F1 = (plan && plan->mode == 1) ? plan->new_F
                       : (plan && plan->mode == 2) ? plan->new_F : F0;
    float *dg = dst + dm->lo_w_gate;
    float *du = dst + dm->lo_w_up;
    float *dd = dst + dm->lo_w_down;
    const float *sg = src + sm->lo_w_gate;
    const float *su = src + sm->lo_w_up;
    const float *sd = src + sm->lo_w_down;

    if (F0 == F1) {
        scale_copy_block(dst, dm->lo_w_gate, src, sm->lo_w_gate, (size_t)F0 * D);
        scale_copy_block(dst, dm->lo_w_up, src, sm->lo_w_up, (size_t)F0 * D);
        scale_copy_block(dst, dm->lo_w_down, src, sm->lo_w_down, D * (size_t)F0);
        return;
    }
    if (F1 > F0) {
        memcpy(dg, sg, (size_t)F0 * D * sizeof(float));
        memcpy(du, su, (size_t)F0 * D * sizeof(float));
        for (uint32_t j = F0; j < F1; j++) {
            const float *fg = (plan && plan->fill_gate) ? plan->fill_gate + (size_t)(j - F0) * D : NULL;
            const float *fu = (plan && plan->fill_up) ? plan->fill_up + (size_t)(j - F0) * D : NULL;
            if (fg) memcpy(dg + (size_t)j * D, fg, D * sizeof(float));
            else memset(dg + (size_t)j * D, 0, D * sizeof(float));
            if (fu) memcpy(du + (size_t)j * D, fu, D * sizeof(float));
            else memset(du + (size_t)j * D, 0, D * sizeof(float));
        }
        for (size_t d = 0; d < D; d++) {
            memcpy(dd + d * F1, sd + d * F0, (size_t)F0 * sizeof(float));
            memset(dd + d * F1 + F0, 0, (size_t)(F1 - F0) * sizeof(float));
        }
        return;
    }
    /* Fold (F1 < F0): keep basis rows, redistribute removed output columns. */
    for (uint32_t k = 0; k < F1; k++) {
        uint32_t s = (plan && plan->keep) ? plan->keep[k] : k;
        memcpy(dg + (size_t)k * D, sg + (size_t)s * D, D * sizeof(float));
        memcpy(du + (size_t)k * D, su + (size_t)s * D, D * sizeof(float));
    }
    for (size_t d = 0; d < D; d++) {
        for (uint32_t k = 0; k < F1; k++) {
            uint32_t s = (plan && plan->keep) ? plan->keep[k] : k;
            double v = (double)sd[d * F0 + s];
            if (plan && plan->coef) {
                for (uint32_t r = 0; r < plan->n_removed; r++) {
                    double c = plan->coef[(size_t)r * F1 + k];
                    if (c != 0.0) v += c * (double)sd[d * F0 + plan->rem[r]];
                }
            }
            dd[d * F1 + k] = (float)v;
        }
    }
}

static void scale_copy_layer(float *dst, const WuBuModel *dm,
                             const float *src, const WuBuModel *sm,
                             size_t l_dst, size_t l_src,
                             const ScaleFfnPlan *plan)
{
    const size_t D = (size_t)dm->cfg.d_model;
    const size_t H = (size_t)dm->cfg.n_heads;
    const size_t db = dm->off_layers + l_dst * dm->layer_stride;
    const size_t sb = sm->off_layers + l_src * sm->layer_stride;
    float *dl = dst + db;
    const float *sl = src + sb;

    /* Prefix through ln2 (offsets depend only on D, so shapes match). */
    scale_copy_block(dl, 0, sl, 0, sm->lo_w_gate);
    scale_copy_ffn(dl, dm, sl, sm, plan);

    #define COPY_LAYER_FIELD(field, count) do { \
        if (dm->field != SIZE_MAX && sm->field != SIZE_MAX) \
            scale_copy_block(dl, dm->field, sl, sm->field, (count)); \
    } while (0)

    if (dm->cfg.attn_window > 0u) {
        COPY_LAYER_FIELD(lo_ln_attn, D);
        COPY_LAYER_FIELD(lo_w_q, D * D);
        COPY_LAYER_FIELD(lo_w_k, D * D);
        COPY_LAYER_FIELD(lo_w_v, D * D);
        COPY_LAYER_FIELD(lo_w_o, D * D);
        COPY_LAYER_FIELD(lo_alpha_c_attn, 1u);
        COPY_LAYER_FIELD(lo_log_beta_attn, H);
        if (dm->cfg.attn_qk_norm != 0u) COPY_LAYER_FIELD(lo_qk_scale_attn, H);
        if (dm->cfg.attn_diff != 0u && (dm->cfg.n_heads % 2u) == 0u)
            COPY_LAYER_FIELD(lo_diff_lambda_attn, H / 2u);
        if (dm->cfg.attn_mix_gate != 0u) COPY_LAYER_FIELD(lo_attn_mix_logit, 1u);
    }
    if (dm->cfg.delta_mem != 0u) {
        const size_t DR = H * scale_delta_rank(&dm->cfg);
        COPY_LAYER_FIELD(lo_delta_wk, DR * D);
        COPY_LAYER_FIELD(lo_delta_wq, DR * D);
        COPY_LAYER_FIELD(lo_delta_wv, DR * D);
        COPY_LAYER_FIELD(lo_delta_wa, H * D);
        COPY_LAYER_FIELD(lo_delta_ba, H);
        COPY_LAYER_FIELD(lo_delta_wb, H * D);
        COPY_LAYER_FIELD(lo_delta_bb, H);
        COPY_LAYER_FIELD(lo_delta_wo, D * DR);
        if (dm->cfg.delta_decoupled_gates != 0u) COPY_LAYER_FIELD(lo_delta_be, H);
    }
    if (dm->cfg.per_head_curv != 0u) COPY_LAYER_FIELD(lo_alpha_c_heads, H);
    if (dm->cfg.adaptive_tangent_beta != 0u) COPY_LAYER_FIELD(lo_tangent_beta_raw, 1u);
    if (dm->cfg.head_gate != 0u) {
        COPY_LAYER_FIELD(lo_w_hgate, H * D);
        COPY_LAYER_FIELD(lo_b_hgate, H);
    }
    if (dm->cfg.value_res != 0u) COPY_LAYER_FIELD(lo_vres_alpha, 1u);
    if (dm->cfg.res_scale != 0u) {
        COPY_LAYER_FIELD(lo_res_ssm, D);
        COPY_LAYER_FIELD(lo_res_ffn, D);
    }
    if (dm->lo_shell_gate_w != SIZE_MAX && sm->lo_shell_gate_w != SIZE_MAX)
        scale_copy_block(dl, dm->lo_shell_gate_w, sl, sm->lo_shell_gate_w, H);

    #undef COPY_LAYER_FIELD
}

static void scale_copy_model_arrays(float *dst, const WuBuModel *dm,
                                    const float *src, const WuBuModel *sm,
                                    const uint32_t *layer_map, size_t n_dst_layers,
                                    const ScaleFfnPlan *plan)
{
    scale_copy_global_blocks(dst, dm, src, sm);
    for (size_t l = 0; l < n_dst_layers; l++) {
        size_t ls = layer_map ? (size_t)layer_map[l] : l;
        scale_copy_layer(dst, dm, src, sm, l, ls, plan);
    }
}

/* =====================================================================
 * GradMax input-direction estimation
 * ===================================================================== */

static double *scale_embedding_cov(const WuBuModel *m)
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

static int scale_top_eigenvector(const double *cov, size_t D, double *v)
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

static void scale_gradmax_rows(float *out, size_t n_rows, size_t D,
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

/* =====================================================================
 * FFN neuron importance + ridge fold coefficients
 * ===================================================================== */

typedef struct { double imp; uint32_t idx; } ScaleImpEntry;

static int scale_cmp_imp_desc(const void *a, const void *b)
{
    const ScaleImpEntry *x = (const ScaleImpEntry *)a;
    const ScaleImpEntry *y = (const ScaleImpEntry *)b;
    if (x->imp < y->imp) return 1;
    if (x->imp > y->imp) return -1;
    return (x->idx < y->idx) ? -1 : ((x->idx > y->idx) ? 1 : 0);
}

static void scale_layer_importance(const WuBuModel *m, size_t l,
                                   const double *fisher_diag,
                                   ScaleImpEntry *entries)
{
    const size_t D = (size_t)m->cfg.d_model;
    const uint32_t F = m->cfg.d_ff;
    const size_t base = m->off_layers + l * m->layer_stride;
    const float *g = m->params + base + m->lo_w_gate;
    const float *u = m->params + base + m->lo_w_up;
    const float *v = m->params + base + m->lo_w_down;
    for (uint32_t j = 0; j < F; j++) {
        double energy = 0.0;
        for (size_t i = 0; i < D; i++) {
            double gv = (double)g[(size_t)j * D + i];
            double uv = (double)u[(size_t)j * D + i];
            energy += gv * gv + uv * uv;
        }
        for (size_t d = 0; d < D; d++) {
            double vv = (double)v[d * F + j];
            energy += vv * vv;
        }
        double fw = 1.0;
        if (fisher_diag) {
            double fs = 0.0;
            for (size_t i = 0; i < D; i++) {
                fs += fisher_diag[base + m->lo_w_gate + (size_t)j * D + i];
                fs += fisher_diag[base + m->lo_w_up + (size_t)j * D + i];
            }
            for (size_t d = 0; d < D; d++)
                fs += fisher_diag[base + m->lo_w_down + d * F + j];
            fw = 1.0 + fs;
        }
        entries[j].idx = j;
        entries[j].imp = energy * fw;
    }
}

static int scale_cholesky_factor(double *A, size_t n)
{
    for (size_t i = 0; i < n; i++) {
        for (size_t j = 0; j <= i; j++) {
            double s = A[i * n + j];
            for (size_t k = 0; k < j; k++) s -= A[i * n + k] * A[j * n + k];
            if (i == j) {
                if (s <= 1e-14) return -1;
                A[i * n + j] = sqrt(s);
            } else {
                A[i * n + j] = s / A[j * n + j];
            }
        }
    }
    return 0;
}

static void scale_cholesky_solve(const double *L, size_t n, double *b)
{
    for (size_t i = 0; i < n; i++) {
        double s = b[i];
        for (size_t k = 0; k < i; k++) s -= L[i * n + k] * b[k];
        b[i] = s / L[i * n + i];
    }
    for (size_t ii = n; ii-- > 0; ) {
        double s = b[ii];
        for (size_t k = ii + 1; k < n; k++) s -= L[k * n + ii] * b[k];
        b[ii] = s / L[ii * n + ii];
    }
}

typedef struct {
    float *x;
    size_t rows;
    size_t cap;
} ScaleCalib;

static void scale_add_norm_row(ScaleCalib *c, const float *v,
                               const float *norm_w, size_t D)
{
    if (c->rows >= c->cap) return;
    double ss = 0.0;
    for (size_t i = 0; i < D; i++) ss += (double)v[i] * (double)v[i];
    double inv = 1.0 / sqrt(ss / (double)D + 1e-12);
    float *dst = c->x + c->rows * D;
    for (size_t i = 0; i < D; i++) {
        double val = (double)v[i] * inv;
        if (norm_w) val *= (double)norm_w[i];
        dst[i] = (float)val;
    }
    c->rows++;
}

static void scale_free_calib(ScaleCalib *cal, size_t n_layers)
{
    if (!cal) return;
    for (size_t l = 0; l < n_layers; l++) free(cal[l].x);
    free(cal);
}

static ScaleCalib *scale_collect_calib(const WuBuModel *m,
                                       const uint8_t *data, size_t data_len,
                                       size_t max_tokens, size_t max_rows)
{
    const uint32_t L = m->cfg.n_layers;
    const size_t D = (size_t)m->cfg.d_model;
    ScaleCalib *cal = (ScaleCalib *)calloc(L, sizeof(ScaleCalib));
    if (!cal) return NULL;
    for (uint32_t l = 0; l < L; l++) {
        cal[l].cap = max_rows;
        cal[l].rows = 0u;
        cal[l].x = (float *)calloc(max_rows * D, sizeof(float));
        if (!cal[l].x) { scale_free_calib(cal, L); return NULL; }
    }
    if (!data || data_len < 8u) {
        /* Synthetic fallback calibration on normalized tangent directions. */
        uint64_t st = 0xabcdef12345ULL;
        for (uint32_t l = 0; l < L; l++) {
            const float *ln2 = m->params + m->off_layers + (size_t)l * m->layer_stride + m->lo_ln2;
            size_t n = (max_rows < 32u) ? max_rows : 32u;
            for (size_t r = 0; r < n; r++) {
                for (size_t i = 0; i < D; i++)
                    cal[l].x[cal[l].rows * D + i] = (float)scale_urand(&st);
                cal[l].rows++;
            }
            for (size_t r = 0; r < n; r++) {
                float *row = cal[l].x + r * D;
                double ss = 0.0;
                for (size_t i = 0; i < D; i++) ss += (double)row[i] * (double)row[i];
                double inv = 1.0 / sqrt(ss / (double)D + 1e-12);
                for (size_t i = 0; i < D; i++)
                    row[i] = (float)((double)row[i] * inv * (double)ln2[i]);
            }
        }
        return cal;
    }
    /* Capture the actual per-layer FFN tangent inputs (rmsnorm(x1_l) * ln2)
     * by running the live model forward on calibration windows. */
    float *capbuf = (float *)calloc((size_t)L * max_rows * D, sizeof(float));
    if (capbuf) {
        wubu_probe_begin_ffn_capture(capbuf, max_rows, D, L);
        uint32_t k = m->cfg.n_loops ? m->cfg.n_loops : 1u;
        size_t T = (size_t)m->cfg.ctx_len;
        if (T > 32u) T = 32u;
        if (T >= data_len) T = data_len - 1u;
        if (T >= 2u) {
            size_t max_win = max_rows / T + 2u;
            for (size_t w = 0; w < max_win; w++) {
                size_t off = w * T;
                if (off + T >= data_len) break;
                float logits[256];
                if (wubu_seq_logits(m, data + off, T, k, logits) != 0) break;
            }
        }
        wubu_probe_end_ffn_capture();
        for (uint32_t l = 0; l < L; l++) {
            size_t rows = wubu_probe_ffn_capture_rows(l);
            if (rows > 0u) {
                memcpy(cal[l].x, capbuf + (size_t)l * max_rows * D, rows * D * sizeof(float));
                cal[l].rows = rows;
            }
        }
        free(capbuf);
    }
    bool need_fallback = false;
    for (uint32_t l = 0; l < L; l++) if (cal[l].rows < 4u) need_fallback = true;
    if (need_fallback) {
        size_t n_tok = min_size(data_len, max_tokens);
        WuBuState st;
        if (wubu_state_init(&st, &m->cfg) == 0) {
            float logits[256];
            for (size_t t = 0; t < n_tok; t++) {
                wubu_step_token(m, &st, data[t], logits);
                for (uint32_t l = 0; l < L; l++) {
                    if (cal[l].rows >= 4u) continue;
                    const float *ln2 = m->params + m->off_layers +
                                       (size_t)l * m->layer_stride + m->lo_ln2;
                    if ((size_t)l < st.n_state_slots)
                        scale_add_norm_row(&cal[l], st.h_state + (size_t)l * D, ln2, D);
                    if (st.last_hidden)
                        scale_add_norm_row(&cal[l], st.last_hidden, ln2, D);
                }
            }
            wubu_state_free(&st);
        }
    }
    return cal;
}

static int scale_solve_ridge(const double *M, const double *Y, size_t rows,
                             size_t F1, size_t D, size_t start, size_t end,
                             double ridge, double *W_out)
{
    if (end <= start) return -1;
    (void)rows;
    double *G = (double *)calloc(F1 * F1, sizeof(double));
    double *B = (double *)calloc(F1 * D, sizeof(double));
    double *b = (double *)calloc(F1, sizeof(double));
    if (!G || !B || !b) { free(G); free(B); free(b); return -2; }
    for (size_t r = start; r < end; r++) {
        const double *m = M + r * F1;
        const double *y = Y + r * D;
        for (size_t i = 0; i < F1; i++) {
            double mi = m[i];
            double *gi = G + i * F1;
            for (size_t j = 0; j <= i; j++) gi[j] += mi * m[j];
            double *bi = B + i * D;
            for (size_t d = 0; d < D; d++) bi[d] += mi * y[d];
        }
    }
    double trace = 0.0;
    for (size_t i = 0; i < F1; i++) trace += G[i * F1 + i];
    double lam = ridge * (trace / (double)F1) + 1e-10;
    for (size_t i = 0; i < F1; i++) {
        for (size_t j = 0; j < i; j++) G[j * F1 + i] = G[i * F1 + j];
        G[i * F1 + i] += lam;
    }
    if (scale_cholesky_factor(G, F1) != 0) { free(G); free(B); free(b); return -3; }
    for (size_t d = 0; d < D; d++) {
        for (size_t i = 0; i < F1; i++) b[i] = B[i * D + d];
        scale_cholesky_solve(G, F1, b);
        for (size_t i = 0; i < F1; i++) W_out[d * F1 + i] = b[i];
    }
    free(G); free(B); free(b);
    return 0;
}

static double scale_eval_fit(const double *M, const double *Y, size_t rows,
                             size_t F1, size_t D, size_t start, size_t end,
                             const double *W, double *out_y_energy)
{
    double err2 = 0.0, y2 = 0.0;
    (void)rows;
    for (size_t r = start; r < end; r++) {
        const double *m = M + r * F1;
        const double *y = Y + r * D;
        for (size_t d = 0; d < D; d++) {
            double yh = 0.0;
            const double *wd = W + d * F1;
            for (size_t k = 0; k < F1; k++) yh += wd[k] * m[k];
            double dy = y[d] - yh;
            err2 += dy * dy;
            y2 += y[d] * y[d];
        }
    }
    if (out_y_energy) *out_y_energy = y2;
    if (y2 <= 1e-18) return 0.0;
    double ret = 1.0 - err2 / y2;
    return clamp_d(ret, 0.0, 1.0);
}

/* Optimal least-squares folding of an FFN layer onto the kept neuron basis.
 * Fits W_down_new = argmin ||M_kept W_down_new^T - Y_orig||^2 over live
 * calibrated tangent inputs, with ridge regularization and a held-out
 * spectral energy retention measurement. */
static int scale_ls_fit_down(const WuBuModel *m, size_t l, const ScaleCalib *cal,
                             const uint32_t *keep, uint32_t F1,
                             double ridge, float *W_out,
                             double *out_retention, double *out_before, double *out_after)
{
    const size_t D = (size_t)m->cfg.d_model;
    const uint32_t F0 = m->cfg.d_ff;
    if (!cal || cal->rows < 4u) return -1;
    const size_t rows = cal->rows;
    const size_t base = m->off_layers + l * m->layer_stride;
    const float *wg = m->params + base + m->lo_w_gate;
    const float *wu = m->params + base + m->lo_w_up;
    const float *wd = m->params + base + m->lo_w_down;
    double *M = (double *)calloc(rows * F1, sizeof(double));
    double *Y = (double *)calloc(rows * D, sizeof(double));
    double *Wfit = (double *)calloc((size_t)F1 * D, sizeof(double));
    float *ga = (float *)calloc(F0, sizeof(float));
    float *ua = (float *)calloc(F0, sizeof(float));
    float *ma = (float *)calloc(F0, sizeof(float));
    if (!M || !Y || !Wfit || !ga || !ua || !ma) {
        free(M); free(Y); free(Wfit); free(ga); free(ua); free(ma);
        return -2;
    }
    uint32_t act_kind = (m->cfg.ffn_act == 1u) ? 1u
                      : (m->cfg.ffn_act == 2u) ? 2u
                      : (m->cfg.ffn_act == 3u) ? 3u
                      : (m->cfg.fast_silu != 0u) ? 4u : 0u;
    for (size_t r = 0; r < rows; r++) {
        const float *x = cal->x + r * D;
        for (uint32_t j = 0; j < F0; j++) {
            double sg = 0.0, su = 0.0;
            const float *gr = wg + (size_t)j * D;
            const float *ur = wu + (size_t)j * D;
            for (size_t i = 0; i < D; i++) {
                sg += (double)gr[i] * (double)x[i];
                su += (double)ur[i] * (double)x[i];
            }
            ga[j] = (float)sg;
            ua[j] = (float)su;
        }
        wubu_ffn_act_fwd(act_kind, ga, ua, ma, F0);
        for (uint32_t k = 0; k < F1; k++) M[r * F1 + k] = (double)ma[keep[k]];
        for (size_t d = 0; d < D; d++) {
            double sy = 0.0;
            const float *wd_d = wd + d * F0;
            for (uint32_t j = 0; j < F0; j++) sy += (double)wd_d[j] * (double)ma[j];
            Y[r * D + d] = sy;
        }
    }
    free(ga); free(ua); free(ma);

    size_t n_fit = (rows >= 32u) ? ((rows * 3u) / 4u) : rows;
    double ret = 1.0, y2_eval = 0.0;
    if (n_fit < rows) {
        if (scale_solve_ridge(M, Y, rows, F1, D, 0u, n_fit, ridge, Wfit) != 0) {
            free(M); free(Y); free(Wfit);
            return -3;
        }
        ret = scale_eval_fit(M, Y, rows, F1, D, n_fit, rows, Wfit, &y2_eval);
    }
    if (scale_solve_ridge(M, Y, rows, F1, D, 0u, rows, ridge, Wfit) != 0) {
        free(M); free(Y); free(Wfit);
        return -3;
    }
    for (size_t d = 0; d < D; d++)
        for (uint32_t k = 0; k < F1; k++)
            W_out[d * F1 + k] = (float)Wfit[d * F1 + k];
    if (out_retention) *out_retention = ret;
    if (out_before) *out_before = (n_fit < rows) ? y2_eval : 0.0;
    if (out_after) *out_after = (n_fit < rows) ? y2_eval * ret : 0.0;
    free(M); free(Y); free(Wfit);
    return 0;
}

/* =====================================================================
 * Model snapshot / restore
 * ===================================================================== */

int wubu_model_snapshot_alloc(WuBuModel *snap, const WuBuModel *src)
{
    if (!snap || !src || !src->params) return -1;
    memset(snap, 0, sizeof(*snap));
    WuBuConfig cfg = src->cfg;
    if (wubu_init(snap, &cfg, 1ULL) != 0) return -2;
    memcpy(snap->params, src->params, src->n_params * sizeof(float));
    if (snap->n_params != src->n_params) { wubu_free(snap); return -3; }
    if (src->opt_m && src->opt_v) {
        snap->opt_m = (float *)malloc(src->n_params * sizeof(float));
        snap->opt_v = (float *)malloc(src->n_params * sizeof(float));
        if (!snap->opt_m || !snap->opt_v) { wubu_free(snap); return -4; }
        memcpy(snap->opt_m, src->opt_m, src->n_params * sizeof(float));
        memcpy(snap->opt_v, src->opt_v, src->n_params * sizeof(float));
    }
    if (src->opt_muon) {
        snap->opt_muon = (float *)malloc(src->n_params * sizeof(float));
        if (!snap->opt_muon) { wubu_free(snap); return -4; }
        memcpy(snap->opt_muon, src->opt_muon, src->n_params * sizeof(float));
    }
    if (src->ema_params) {
        snap->ema_params = (float *)malloc(src->n_params * sizeof(float));
        if (!snap->ema_params) { wubu_free(snap); return -4; }
        memcpy(snap->ema_params, src->ema_params, src->n_params * sizeof(float));
    }
    scale_copy_meta(snap, src);
    return 0;
}

void wubu_model_snapshot_free(WuBuModel *snap)
{
    if (!snap) return;
    wubu_free(snap);
}

/* =====================================================================
 * Exact function-preserving growth morphisms
 * ===================================================================== */

static void scale_probe_tokens(uint8_t *buf, size_t n)
{
    for (size_t i = 0; i < n; i++)
        buf[i] = (uint8_t)((i * 37u + 11u) & 0xFFu);
}

int wubu_scale_logits_delta(const WuBuModel *before, const WuBuModel *after,
                            const uint8_t *tokens, size_t seq_len,
                            double *out_max_abs)
{
    if (!before || !after || !tokens || seq_len == 0u) return -1;
    float a[256], b[256];
    uint32_t ka = before->cfg.n_loops ? before->cfg.n_loops : 1u;
    uint32_t kb = after->cfg.n_loops ? after->cfg.n_loops : 1u;
    if (wubu_seq_logits(before, tokens, seq_len, ka, a) != 0) return -2;
    if (wubu_seq_logits(after, tokens, seq_len, kb, b) != 0) return -3;
    double mx = 0.0;
    for (int i = 0; i < 256; i++) {
        double d = fabs((double)a[i] - (double)b[i]);
        if (d > mx) mx = d;
    }
    if (out_max_abs) *out_max_abs = mx;
    return 0;
}

static double scale_internal_probe_delta(const WuBuModel *before, const WuBuModel *after)
{
    uint8_t probe[32];
    size_t n = 16u;
    if (before->cfg.ctx_len < n) n = before->cfg.ctx_len;
    if (after->cfg.ctx_len < n) n = after->cfg.ctx_len;
    if (n == 0u) n = 1u;
    scale_probe_tokens(probe, n);
    double mx = 0.0;
    if (wubu_scale_logits_delta(before, after, probe, n, &mx) != 0) return 0.0;
    return mx;
}

int wubu_scale_nest_ball(WuBuModel *m, const WuBuScaleConfig *cfg,
                         double *out_logit_delta)
{
    (void)cfg;
    if (!m || !m->params) return -1;
    if (m->cfg.n_layers >= WUBU_MODEL_MAX_LAYERS) return -2;
    if (m->cfg.share_every2 != 0u) return -3;

    WuBuConfig nc = m->cfg;
    nc.n_layers = m->cfg.n_layers + 1u;
    WuBuModel built;
    memset(&built, 0, sizeof(built));
    if (wubu_init(&built, &nc, 1ULL) != 0) return -4;
    if (scale_alloc_opt(&built, m) != 0) { wubu_free(&built); return -5; }

    const uint32_t L0 = m->cfg.n_layers;
    uint32_t layer_map[WUBU_MODEL_MAX_LAYERS];
    for (uint32_t l = 0; l < L0; l++) layer_map[l] = l;
    ScaleFfnPlan same;
    memset(&same, 0, sizeof(same));
    scale_copy_model_arrays(built.params, &built, m->params, m, layer_map, L0, &same);
    if (built.opt_m) {
        scale_copy_model_arrays(built.opt_m, &built, m->opt_m, m, layer_map, L0, &same);
        scale_copy_model_arrays(built.opt_v, &built, m->opt_v, m, layer_map, L0, &same);
    }
    if (built.opt_muon)
        scale_copy_model_arrays(built.opt_muon, &built, m->opt_muon, m, layer_map, L0, &same);
    if (built.ema_params)
        scale_copy_model_arrays(built.ema_params, &built, m->ema_params, m,
                                layer_map, L0, &same);

    /* New shell: inherit the last shell's input path, zero all output paths. */
    scale_copy_layer(built.params, &built, m->params, m, L0, L0 - 1u, &same);
    const size_t D = (size_t)built.cfg.d_model;
    const size_t F = (size_t)built.cfg.d_ff;
    float *nl = built.params + built.off_layers + (size_t)L0 * built.layer_stride;
    memset(nl + built.lo_w_out, 0, D * D * sizeof(float));
    memset(nl + built.lo_w_down, 0, D * F * sizeof(float));
    if (built.cfg.attn_window > 0u)
        memset(nl + built.lo_w_o, 0, D * D * sizeof(float));
    if (built.cfg.delta_mem != 0u) {
        size_t DR = (size_t)built.cfg.n_heads * scale_delta_rank(&built.cfg);
        memset(nl + built.lo_delta_wo, 0, D * DR * sizeof(float));
    }

    /* GradMax-aligned input tangent directions from the embedding covariance. */
    double *cov = scale_embedding_cov(m);
    double *dir = (double *)calloc(D, sizeof(double));
    double *gdir = (double *)calloc(D, sizeof(double));
    if (cov && dir && gdir) {
        if (scale_top_eigenvector(cov, D, dir) == 0) {
            double rms_w = 0.0;
            const float *prev = m->params + m->off_layers + (size_t)(L0 - 1u) * m->layer_stride;
            const float *pin = prev + m->lo_w_in;
            for (size_t i = 0; i < D * D; i++) rms_w += (double)pin[i] * (double)pin[i];
            rms_w = sqrt(rms_w / (double)(D * D));
            if (rms_w < 1e-6) rms_w = 1.0 / sqrt((double)D);
            uint64_t st = 0x11ULL + (uint64_t)L0;
            for (size_t rows = 0; rows < D; rows++) {
                double sign = (rows & 1u) ? -1.0 : 1.0;
                for (size_t i = 0; i < D; i++)
                    nl[built.lo_w_in + rows * D + i] =
                        (float)(sign * rms_w * sqrt((double)D) * dir[i] +
                                0.02 * rms_w * scale_urand(&st));
            }
            scale_gradmax_rows(nl + built.lo_w_gate, F, D, dir, rms_w, st + 1u);
            scale_gradmax_rows(nl + built.lo_w_up, F, D, dir, rms_w, st + 2u);
            (void)gdir;
        }
    }
    free(cov); free(dir); free(gdir);

    /* New nested shell curvature: two times the shell floor, inverted to alpha. */
    double c_target = 2.0 * scale_curv_floor(&built.cfg, L0);
    nl[built.lo_alpha_c] = (float)scale_alpha_from_c(&built.cfg, c_target, L0);
    if (built.cfg.per_head_curv != 0u) {
        for (uint32_t h = 0; h < built.cfg.n_heads; h++) {
            double frac = (built.cfg.n_heads > 1u)
                        ? ((double)h / (double)(built.cfg.n_heads - 1u)) : 0.5;
            double ch = c_target * (0.75 + 0.5 * frac);
            nl[built.lo_alpha_c_heads + h] =
                (float)scale_alpha_from_c(&built.cfg, ch, L0);
        }
    }
    /* Zero new-shell optimizer moments; the fresh EMA shadow starts at the
     * new shell's own parameters. */
    if (built.opt_m) {
        const size_t mb = built.off_layers + (size_t)L0 * built.layer_stride;
        memset(built.opt_m + mb, 0, built.layer_stride * sizeof(float));
        memset(built.opt_v + mb, 0, built.layer_stride * sizeof(float));
    }
    if (built.opt_muon) {
        const size_t mb = built.off_layers + (size_t)L0 * built.layer_stride;
        memset(built.opt_muon + mb, 0, built.layer_stride * sizeof(float));
    }
    if (built.ema_params) {
        const size_t mb = built.off_layers + (size_t)L0 * built.layer_stride;
        memcpy(built.ema_params + mb, built.params + mb,
               built.layer_stride * sizeof(float));
    }

    scale_copy_meta(&built, m);
    double delta = scale_internal_probe_delta(m, &built);
    if (out_logit_delta) *out_logit_delta = delta;
    wubu_free(m);
    *m = built;
    return 0;
}

int wubu_scale_widen_ffn(WuBuModel *m, uint32_t new_d_ff,
                         const WuBuScaleConfig *cfg,
                         double *out_logit_delta)
{
    (void)cfg;
    if (!m || !m->params) return -1;
    const uint32_t F0 = m->cfg.d_ff;
    if (new_d_ff == F0) {
        if (out_logit_delta) *out_logit_delta = 0.0;
        return 0;
    }
    if (new_d_ff < F0 || (new_d_ff % 8u) != 0u) return -2;

    WuBuConfig nc = m->cfg;
    nc.d_ff = new_d_ff;
    if (wubu_validate_config(&nc, NULL, 0u) != 0) return -3;
    WuBuModel built;
    memset(&built, 0, sizeof(built));
    if (wubu_init(&built, &nc, 1ULL) != 0) return -4;
    if (scale_alloc_opt(&built, m) != 0) { wubu_free(&built); return -5; }

    const size_t D = (size_t)m->cfg.d_model;
    const uint32_t add = new_d_ff - F0;
    float *fill_gate = (float *)calloc((size_t)add * D, sizeof(float));
    float *fill_up = (float *)calloc((size_t)add * D, sizeof(float));
    double *cov = scale_embedding_cov(m);
    double *dir = (double *)calloc(D, sizeof(double));
    if (fill_gate && fill_up && cov && dir && scale_top_eigenvector(cov, D, dir) == 0) {
        double rms = 0.0;
        const float *g0 = m->params + m->off_layers + m->lo_w_gate;
        for (size_t i = 0; i < (size_t)F0 * D; i++) rms += (double)g0[i] * (double)g0[i];
        rms = sqrt(rms / (double)((size_t)F0 * D));
        if (rms < 1e-6) rms = 1.0 / sqrt((double)D);
        scale_gradmax_rows(fill_gate, add, D, dir, rms, 0x7717ULL);
        scale_gradmax_rows(fill_up, add, D, dir, rms, 0x9923ULL);
    }
    free(cov); free(dir);

    ScaleFfnPlan plan;
    memset(&plan, 0, sizeof(plan));
    plan.mode = 1;
    plan.new_F = new_d_ff;
    plan.fill_gate = fill_gate;
    plan.fill_up = fill_up;

    scale_copy_model_arrays(built.params, &built, m->params, m, NULL, m->cfg.n_layers, &plan);
    ScaleFfnPlan p2 = plan;
    p2.fill_gate = NULL;
    p2.fill_up = NULL;
    if (built.opt_m) {
        scale_copy_model_arrays(built.opt_m, &built, m->opt_m, m, NULL, m->cfg.n_layers, &p2);
        scale_copy_model_arrays(built.opt_v, &built, m->opt_v, m, NULL, m->cfg.n_layers, &p2);
    }
    if (built.opt_muon)
        scale_copy_model_arrays(built.opt_muon, &built, m->opt_muon, m, NULL,
                                m->cfg.n_layers, &p2);
    if (built.ema_params) {
        scale_copy_model_arrays(built.ema_params, &built, m->ema_params, m, NULL,
                                m->cfg.n_layers, &p2);
        /* Newly added FFN rows/columns shadow their fresh parameters. */
        for (uint32_t l = 0; l < m->cfg.n_layers; l++) {
            const size_t db = built.off_layers + (size_t)l * built.layer_stride;
            const size_t add = (size_t)new_d_ff - (size_t)F0;
            memcpy(built.ema_params + db + built.lo_w_gate + (size_t)F0 * D,
                   built.params + db + built.lo_w_gate + (size_t)F0 * D,
                   add * D * sizeof(float));
            memcpy(built.ema_params + db + built.lo_w_up + (size_t)F0 * D,
                   built.params + db + built.lo_w_up + (size_t)F0 * D,
                   add * D * sizeof(float));
            for (size_t d = 0; d < D; d++)
                memcpy(built.ema_params + db + built.lo_w_down + d * new_d_ff + F0,
                       built.params + db + built.lo_w_down + d * new_d_ff + F0,
                       add * sizeof(float));
        }
    }
    free(fill_gate); free(fill_up);

    scale_copy_meta(&built, m);
    double delta = scale_internal_probe_delta(m, &built);
    if (out_logit_delta) *out_logit_delta = delta;
    wubu_free(m);
    *m = built;
    return 0;
}

int wubu_scale_spin_loop(WuBuModel *m, uint32_t new_loops)
{
    if (!m || !m->params) return -1;
    if (new_loops > WUBU_MODEL_MAX_LOOPS) return -2;
    if (new_loops < 1u) new_loops = 1u;
    if (new_loops == m->cfg.n_loops) return 0;

    /* Loop depth alone adds no static parameters unless loop-attention mixing
     * is active; in that case rebuild the layout-aware parameter store. */
    if (m->off_loop_res_w == SIZE_MAX && m->cfg.loop_attn_res == 0u) {
        m->cfg.n_loops = new_loops;
        return 0;
    }

    WuBuConfig nc = m->cfg;
    nc.n_loops = new_loops;
    WuBuModel built;
    memset(&built, 0, sizeof(built));
    if (wubu_init(&built, &nc, 1ULL) != 0) return -3;
    if (scale_alloc_opt(&built, m) != 0) { wubu_free(&built); return -4; }
    ScaleFfnPlan same;
    memset(&same, 0, sizeof(same));
    scale_copy_model_arrays(built.params, &built, m->params, m, NULL, m->cfg.n_layers, &same);
    if (built.opt_m) {
        scale_copy_model_arrays(built.opt_m, &built, m->opt_m, m, NULL, m->cfg.n_layers, &same);
        scale_copy_model_arrays(built.opt_v, &built, m->opt_v, m, NULL, m->cfg.n_layers, &same);
    }
    if (built.opt_muon)
        scale_copy_model_arrays(built.opt_muon, &built, m->opt_muon, m, NULL,
                                m->cfg.n_layers, &same);
    if (built.ema_params)
        scale_copy_model_arrays(built.ema_params, &built, m->ema_params, m, NULL,
                                m->cfg.n_layers, &same);
    scale_copy_meta(&built, m);
    wubu_free(m);
    *m = built;
    return 0;
}

int wubu_scale_relax_loop(WuBuModel *m, uint32_t new_loops)
{
    if (new_loops < 1u) new_loops = 1u;
    return wubu_scale_spin_loop(m, new_loops);
}

/* =====================================================================
 * Physics-bounded shrink morphisms
 * ===================================================================== */

int wubu_scale_fold_ffn(WuBuModel *m, uint32_t new_d_ff,
                        const WuBuScaleConfig *cfg,
                        const double *fisher_diag,
                        const uint8_t *calib_data, size_t calib_len,
                        WuBuFoldReport *out)
{
    if (!m || !m->params) return -1;
    const uint32_t F0 = m->cfg.d_ff;
    if (new_d_ff >= F0 || new_d_ff < 8u || (new_d_ff % 8u) != 0u) return -2;
    uint32_t floor_ff = (cfg && cfg->min_d_ff > 0u) ? cfg->min_d_ff : 8u;
    if (new_d_ff < floor_ff) return -3;
    const double ridge = (cfg && cfg->fold_ridge > 0.0) ? cfg->fold_ridge : 1e-4;
    const double energy_floor = (cfg && cfg->energy_floor > 0.0) ? cfg->energy_floor : 0.0;

    WuBuConfig nc = m->cfg;
    nc.d_ff = new_d_ff;
    if (wubu_validate_config(&nc, NULL, 0u) != 0) return -4;
    WuBuModel built;
    memset(&built, 0, sizeof(built));
    if (wubu_init(&built, &nc, 1ULL) != 0) return -5;
    if (scale_alloc_opt(&built, m) != 0) { wubu_free(&built); return -6; }

    ScaleCalib *cal = scale_collect_calib(m, calib_data, calib_len, 128u, 256u);
    if (!cal) { wubu_free(&built); return -7; }

    scale_copy_global_blocks(built.params, &built, m->params, m);
    if (built.opt_m) {
        scale_copy_global_blocks(built.opt_m, &built, m->opt_m, m);
        scale_copy_global_blocks(built.opt_v, &built, m->opt_v, m);
    }
    if (built.opt_muon)
        scale_copy_global_blocks(built.opt_muon, &built, m->opt_muon, m);
    if (built.ema_params)
        scale_copy_global_blocks(built.ema_params, &built, m->ema_params, m);

    const size_t D = (size_t)m->cfg.d_model;
    double e_before = 0.0, e_after = 0.0;
    for (size_t l = 0; l < m->cfg.n_layers; l++) {
        ScaleImpEntry *imp = (ScaleImpEntry *)calloc(F0, sizeof(ScaleImpEntry));
        if (!imp) { scale_free_calib(cal, m->cfg.n_layers); wubu_free(&built); return -7; }
        scale_layer_importance(m, l, fisher_diag, imp);
        qsort(imp, F0, sizeof(ScaleImpEntry), scale_cmp_imp_desc);
        uint32_t *keep = (uint32_t *)calloc(new_d_ff, sizeof(uint32_t));
        if (!keep) {
            free(imp); scale_free_calib(cal, m->cfg.n_layers);
            wubu_free(&built); return -7;
        }
        for (uint32_t k = 0; k < new_d_ff; k++) keep[k] = imp[k].idx;
        /* Keep surviving neurons in canonical ascending order so a fold that
         * removes only relaxed (zero) neurons is bit-for-bit exact. */
        for (uint32_t a = 1u; a < new_d_ff; a++) {
            uint32_t v = keep[a];
            uint32_t b = a;
            while (b > 0u && keep[b - 1u] > v) {
                keep[b] = keep[b - 1u];
                b--;
            }
            keep[b] = v;
        }

        /* If the discarded neurons are exactly zero (relaxed capacity), the
         * kept columns already represent the function bit-for-bit; skip the
         * ridge refit so the fold is exact rather than approximate. */
        bool removed_zero = true;
        {
            const size_t base_l = m->off_layers + l * m->layer_stride;
            const float *g_l = m->params + base_l + m->lo_w_gate;
            const float *u_l = m->params + base_l + m->lo_w_up;
            const float *v_l = m->params + base_l + m->lo_w_down;
            for (uint32_t k = new_d_ff; k < F0 && removed_zero; k++) {
                uint32_t s = imp[k].idx;
                for (size_t i = 0; i < D; i++) {
                    if (g_l[(size_t)s * D + i] != 0.0f ||
                        u_l[(size_t)s * D + i] != 0.0f) {
                        removed_zero = false;
                        break;
                    }
                }
                if (!removed_zero) break;
                for (size_t d = 0; d < D; d++) {
                    if (v_l[d * F0 + s] != 0.0f) {
                        removed_zero = false;
                        break;
                    }
                }
            }
        }

        float *w_new = NULL;
        double ret_l = 1.0, e0_l = 0.0, e1_l = 0.0;
        if (!removed_zero) {
            w_new = (float *)calloc((size_t)new_d_ff * D, sizeof(float));
            if (!w_new) {
                free(imp); free(keep); scale_free_calib(cal, m->cfg.n_layers);
                wubu_free(&built); return -7;
            }
            int frc = scale_ls_fit_down(m, l, &cal[l], keep, new_d_ff, ridge,
                                        w_new, &ret_l, &e0_l, &e1_l);
            if (frc != 0) {
                free(imp); free(keep); free(w_new);
                scale_free_calib(cal, m->cfg.n_layers);
                wubu_free(&built);
                return -8;
            }
        }

        ScaleFfnPlan plan;
        memset(&plan, 0, sizeof(plan));
        plan.mode = 2;
        plan.new_F = new_d_ff;
        plan.keep = keep;

        scale_copy_layer(built.params, &built, m->params, m, l, l, &plan);
        if (built.opt_m) {
            scale_copy_layer(built.opt_m, &built, m->opt_m, m, l, l, &plan);
            scale_copy_layer(built.opt_v, &built, m->opt_v, m, l, l, &plan);
        }
        if (built.opt_muon)
            scale_copy_layer(built.opt_muon, &built, m->opt_muon, m, l, l, &plan);
        if (built.ema_params)
            scale_copy_layer(built.ema_params, &built, m->ema_params, m, l, l, &plan);
        if (w_new) {
            const size_t db = built.off_layers + l * built.layer_stride;
            memcpy(built.params + db + built.lo_w_down, w_new,
                   (size_t)new_d_ff * D * sizeof(float));
            /* The refit W_down is a fresh parameter block: its historical
             * moments are meaningless, and its EMA shadow starts at the new
             * weights. */
            if (built.opt_m) {
                memset(built.opt_m + db + built.lo_w_down, 0,
                       (size_t)new_d_ff * D * sizeof(float));
                memset(built.opt_v + db + built.lo_w_down, 0,
                       (size_t)new_d_ff * D * sizeof(float));
            }
            if (built.opt_muon)
                memset(built.opt_muon + db + built.lo_w_down, 0,
                       (size_t)new_d_ff * D * sizeof(float));
            if (built.ema_params)
                memcpy(built.ema_params + db + built.lo_w_down, w_new,
                       (size_t)new_d_ff * D * sizeof(float));
        }

        e_before += e0_l;
        e_after += e1_l;
        free(imp); free(keep); free(w_new);
    }
    scale_free_calib(cal, m->cfg.n_layers);

    double ratio = (e_before > 1e-18) ? (e_after / e_before) : 1.0;
    if (ratio > 1.0) ratio = 1.0;
    if (out) {
        out->retained_energy = ratio;
        out->output_energy_before = e_before;
        out->output_energy_after = e_after;
        out->kept_count = new_d_ff;
        out->removed_count = F0 - new_d_ff;
    }
    if (ratio < energy_floor) {
        wubu_free(&built);
        return -9;
    }
    scale_copy_meta(&built, m);
    wubu_free(m);
    *m = built;
    return 0;
}

int wubu_scale_prune_ffn_naive(WuBuModel *m, uint32_t new_d_ff)
{
    if (!m || !m->params) return -1;
    const uint32_t F0 = m->cfg.d_ff;
    if (new_d_ff >= F0 || new_d_ff < 8u) return -2;
    WuBuConfig nc = m->cfg;
    nc.d_ff = new_d_ff;
    WuBuModel built;
    memset(&built, 0, sizeof(built));
    if (wubu_init(&built, &nc, 1ULL) != 0) return -3;
    if (scale_alloc_opt(&built, m) != 0) { wubu_free(&built); return -4; }

    scale_copy_global_blocks(built.params, &built, m->params, m);
    if (built.opt_m) {
        scale_copy_global_blocks(built.opt_m, &built, m->opt_m, m);
        scale_copy_global_blocks(built.opt_v, &built, m->opt_v, m);
    }
    if (built.opt_muon)
        scale_copy_global_blocks(built.opt_muon, &built, m->opt_muon, m);
    if (built.ema_params)
        scale_copy_global_blocks(built.ema_params, &built, m->ema_params, m);
    for (size_t l = 0; l < m->cfg.n_layers; l++) {
        ScaleImpEntry *imp = (ScaleImpEntry *)calloc(F0, sizeof(ScaleImpEntry));
        uint32_t *keep = (uint32_t *)calloc(new_d_ff, sizeof(uint32_t));
        if (!imp || !keep) { free(imp); free(keep); wubu_free(&built); return -5; }
        scale_layer_importance(m, l, NULL, imp);
        qsort(imp, F0, sizeof(ScaleImpEntry), scale_cmp_imp_desc);
        for (uint32_t k = 0; k < new_d_ff; k++) keep[k] = imp[k].idx;
        /* Keep surviving neurons in canonical ascending order so a fold that
         * removes only relaxed (zero) neurons is bit-for-bit exact. */
        for (uint32_t a = 1u; a < new_d_ff; a++) {
            uint32_t v = keep[a];
            uint32_t b = a;
            while (b > 0u && keep[b - 1u] > v) {
                keep[b] = keep[b - 1u];
                b--;
            }
            keep[b] = v;
        }
        ScaleFfnPlan plan;
        memset(&plan, 0, sizeof(plan));
        plan.mode = 2;
        plan.new_F = new_d_ff;
        plan.keep = keep;
        plan.rem = NULL;
        plan.coef = NULL;
        plan.n_removed = 0;
        scale_copy_layer(built.params, &built, m->params, m, l, l, &plan);
        if (built.opt_m) {
            scale_copy_layer(built.opt_m, &built, m->opt_m, m, l, l, &plan);
            scale_copy_layer(built.opt_v, &built, m->opt_v, m, l, l, &plan);
        }
        if (built.opt_muon)
            scale_copy_layer(built.opt_muon, &built, m->opt_muon, m, l, l, &plan);
        if (built.ema_params)
            scale_copy_layer(built.ema_params, &built, m->ema_params, m, l, l, &plan);
        free(imp); free(keep);
    }
    scale_copy_meta(&built, m);
    wubu_free(m);
    *m = built;
    return 0;
}

static double scale_layer_residual_energy(const WuBuModel *m, size_t l)
{
    const size_t D = (size_t)m->cfg.d_model;
    const size_t F = (size_t)m->cfg.d_ff;
    const size_t b = m->off_layers + l * m->layer_stride;
    const float *lp = m->params + b;
    double e = 0.0;
    for (size_t i = 0; i < D * D; i++) e += (double)lp[m->lo_w_out + i] * (double)lp[m->lo_w_out + i];
    for (size_t i = 0; i < D * F; i++) e += (double)lp[m->lo_w_down + i] * (double)lp[m->lo_w_down + i];
    if (m->cfg.attn_window > 0u)
        for (size_t i = 0; i < D * D; i++) e += (double)lp[m->lo_w_o + i] * (double)lp[m->lo_w_o + i];
    if (m->cfg.delta_mem != 0u) {
        size_t DR = (size_t)m->cfg.n_heads * scale_delta_rank(&m->cfg);
        for (size_t i = 0; i < D * DR; i++) e += (double)lp[m->lo_delta_wo + i] * (double)lp[m->lo_delta_wo + i];
    }
    return e;
}

int wubu_scale_merge_ball(WuBuModel *m, uint32_t layer,
                          const WuBuScaleConfig *cfg,
                          WuBuMergeReport *out)
{
    if (!m || !m->params) return -1;
    if (m->cfg.n_layers <= 1u) return -2;
    if (m->cfg.share_every2 != 0u) return -3;
    if (m->cfg.curv_delta_res != 0u) return -4;

    const uint32_t L0 = m->cfg.n_layers;
    uint32_t victim = layer;
    if (victim == UINT32_MAX) {
        double best = 1e300;
        victim = 0u;
        for (uint32_t l = 0; l < L0; l++) {
            double e = scale_layer_residual_energy(m, l);
            if (l == 0u || e < best) { best = e; victim = l; }
        }
    }
    if (victim >= L0) return -5;

    const double c_parent0 = wubu_layer_curvature(m, victim > 0u ? victim - 1u : 0u);
    const double c_child = wubu_layer_curvature(m, victim);
    /* Geodesic (Mobius) gyro-composition of nested shells through their
     * ball radii R = c^{-1/2}: fusing an inner shell into its parent
     * expands the outer ball radius R_fused = R_parent + R_child. */
    const double r_parent = 1.0 / sqrt((c_parent0 > 1e-12) ? c_parent0 : 1e-12);
    const double r_child = 1.0 / sqrt((c_child > 1e-12) ? c_child : 1e-12);
    double c_fused = 1.0 / ((r_parent + r_child) * (r_parent + r_child));
    {
        double fl = scale_curv_floor(&m->cfg, victim > 0u ? victim - 1u : 0u);
        if (c_fused < fl * 1.0001) c_fused = fl * 1.0001;
    }
    double e_child = scale_layer_residual_energy(m, victim);
    double e_parent = scale_layer_residual_energy(m, victim > 0u ? victim - 1u : 0u);
    double near_identity = e_child / (e_parent + e_child + 1e-18);
    double absorb_base = (cfg && cfg->merge_absorb >= 0.0)
                       ? clamp_d(cfg->merge_absorb, 0.0, 1.0) : 1.0;
    const double absorb = absorb_base * clamp_d(near_identity, 0.0, 1.0);

    WuBuConfig nc = m->cfg;
    nc.n_layers = L0 - 1u;
    WuBuModel built;
    memset(&built, 0, sizeof(built));
    if (wubu_init(&built, &nc, 1ULL) != 0) return -6;
    if (scale_alloc_opt(&built, m) != 0) { wubu_free(&built); return -7; }

    uint32_t layer_map[WUBU_MODEL_MAX_LAYERS];
    for (uint32_t l = 0; l < nc.n_layers; l++) {
        uint32_t old = (l < victim) ? l : (l + 1u);
        layer_map[l] = old;
    }
    ScaleFfnPlan same;
    memset(&same, 0, sizeof(same));
    scale_copy_model_arrays(built.params, &built, m->params, m, layer_map, nc.n_layers, &same);
    if (built.opt_m) {
        scale_copy_model_arrays(built.opt_m, &built, m->opt_m, m, layer_map, nc.n_layers, &same);
        scale_copy_model_arrays(built.opt_v, &built, m->opt_v, m, layer_map, nc.n_layers, &same);
    }
    if (built.opt_muon)
        scale_copy_model_arrays(built.opt_muon, &built, m->opt_muon, m,
                                layer_map, nc.n_layers, &same);
    if (built.ema_params)
        scale_copy_model_arrays(built.ema_params, &built, m->ema_params, m,
                                layer_map, nc.n_layers, &same);

    const uint32_t parent = (victim > 0u) ? (victim - 1u) : 0u;
    const size_t D = (size_t)built.cfg.d_model;
    const size_t F = (size_t)built.cfg.d_ff;
    float *pl = built.params + built.off_layers + (size_t)parent * built.layer_stride;

    /* Absorb the redundant shell's residual projections into the parent. */
    if (absorb > 0.0) {
        const float *src_l = m->params + m->off_layers + (size_t)victim * m->layer_stride;
        for (size_t i = 0; i < D * D; i++)
            pl[built.lo_w_out + i] += (float)(absorb * (double)src_l[m->lo_w_out + i]);
        for (size_t i = 0; i < D * F; i++)
            pl[built.lo_w_down + i] += (float)(absorb * (double)src_l[m->lo_w_down + i]);
        if (built.cfg.attn_window > 0u)
            for (size_t i = 0; i < D * D; i++)
                pl[built.lo_w_o + i] += (float)(absorb * (double)src_l[m->lo_w_o + i]);
        if (built.cfg.delta_mem != 0u) {
            size_t DR = (size_t)built.cfg.n_heads * scale_delta_rank(&built.cfg);
            for (size_t i = 0; i < D * DR; i++)
                pl[built.lo_delta_wo + i] += (float)(absorb * (double)src_l[m->lo_delta_wo + i]);
        }
    }

    /* Möbius gyro-composition of shell curvatures. */
    pl[built.lo_alpha_c] = (float)scale_alpha_from_c(&built.cfg, c_fused, parent);
    if (built.cfg.per_head_curv != 0u) {
        const float *src_l = m->params + m->off_layers + (size_t)victim * m->layer_stride;
        const float *src_p = m->params + m->off_layers + (size_t)(victim > 0u ? victim - 1u : 0u) * m->layer_stride;
        for (uint32_t h = 0; h < built.cfg.n_heads; h++) {
            double cp = scale_c_from_alpha(&m->cfg, (double)src_p[m->lo_alpha_c_heads + h], parent);
            double cc = scale_c_from_alpha(&m->cfg, (double)src_l[m->lo_alpha_c_heads + h], victim);
            double rp = 1.0 / sqrt((cp > 1e-12) ? cp : 1e-12);
            double rc = 1.0 / sqrt((cc > 1e-12) ? cc : 1e-12);
            double cf = 1.0 / ((rp + rc) * (rp + rc));
            double flh = scale_curv_floor(&built.cfg, parent);
            if (cf < flh * 1.0001) cf = flh * 1.0001;
            pl[built.lo_alpha_c_heads + h] = (float)scale_alpha_from_c(&built.cfg, cf, parent);
        }
    }

    /* The parent's absorbed projections and fused curvature are fresh
     * parameters: sync its EMA shadow and clear stale moments there. */
    {
        const size_t pb = built.off_layers + (size_t)parent * built.layer_stride;
        if (built.ema_params)
            memcpy(built.ema_params + pb, built.params + pb,
                   built.layer_stride * sizeof(float));
        if (built.opt_m) {
            memset(built.opt_m + pb + built.lo_w_out, 0, D * D * sizeof(float));
            memset(built.opt_v + pb + built.lo_w_out, 0, D * D * sizeof(float));
            memset(built.opt_m + pb + built.lo_w_down, 0, D * F * sizeof(float));
            memset(built.opt_v + pb + built.lo_w_down, 0, D * F * sizeof(float));
            if (built.cfg.attn_window > 0u) {
                memset(built.opt_m + pb + built.lo_w_o, 0, D * D * sizeof(float));
                memset(built.opt_v + pb + built.lo_w_o, 0, D * D * sizeof(float));
            }
            if (built.cfg.delta_mem != 0u) {
                size_t DR = (size_t)built.cfg.n_heads * scale_delta_rank(&built.cfg);
                memset(built.opt_m + pb + built.lo_delta_wo, 0, D * DR * sizeof(float));
                memset(built.opt_v + pb + built.lo_delta_wo, 0, D * DR * sizeof(float));
            }
        }
        if (built.opt_muon) {
            memset(built.opt_muon + pb + built.lo_w_out, 0, D * D * sizeof(float));
            memset(built.opt_muon + pb + built.lo_w_down, 0, D * F * sizeof(float));
            if (built.cfg.attn_window > 0u)
                memset(built.opt_muon + pb + built.lo_w_o, 0, D * D * sizeof(float));
            if (built.cfg.delta_mem != 0u) {
                size_t DR = (size_t)built.cfg.n_heads * scale_delta_rank(&built.cfg);
                memset(built.opt_muon + pb + built.lo_delta_wo, 0, D * DR * sizeof(float));
            }
        }
    }

    scale_copy_meta(&built, m);
    const size_t params_before = m->n_params;
    const size_t params_after = built.n_params;
    wubu_free(m);
    *m = built;

    if (out) {
        out->removed_layer = victim;
        out->curvature_before = c_parent0;
        out->curvature_after = c_fused;
        out->absorbed_scale = absorb;
        out->params_before = params_before;
        out->params_after = params_after;
    }
    return 0;
}

int wubu_scale_merge_ball_best(WuBuModel *m,
                               const WuBuScaleConfig *cfg,
                               const uint8_t *val_data, size_t val_len,
                               WuBuMergeReport *out)
{
    if (!m || !m->params) return -1;
    if (!val_data || val_len <= (size_t)m->cfg.ctx_len + 1u)
        return wubu_scale_merge_ball(m, UINT32_MAX, cfg, out);
    WuBuModel base;
    if (wubu_model_snapshot_alloc(&base, m) != 0) return -2;
    WuBuModel best;
    memset(&best, 0, sizeof(best));
    bool have_best = false;
    double best_bpc = 1e300;
    WuBuMergeReport best_rep;
    memset(&best_rep, 0, sizeof(best_rep));
    for (uint32_t l = 0; l < m->cfg.n_layers; l++) {
        WuBuModel trial;
        if (wubu_model_snapshot_alloc(&trial, &base) != 0) continue;
        WuBuMergeReport mr;
        memset(&mr, 0, sizeof(mr));
        int rc = wubu_scale_merge_ball(&trial, l, cfg, &mr);
        if (rc == 0) {
            if (cfg && cfg->interior_bound > 0.0)
                (void)wubu_scale_clamp_interior(&trial, val_data, val_len, cfg->interior_bound);
            double bpc = 1e30, bn2 = 0.0;
            if (wubu_scale_eval_bpc(&trial, val_data, val_len, &bpc, &bn2) == 0 &&
                bpc < best_bpc) {
                best_bpc = bpc;
                best_rep = mr;
                if (have_best) wubu_free(&best);
                best = trial;
                have_best = true;
                continue;
            }
        }
        wubu_free(&trial);
    }
    wubu_model_snapshot_free(&base);
    if (!have_best) return -3;
    wubu_free(m);
    *m = best;
    if (out) *out = best_rep;
    return 0;
}

/* =====================================================================
 * Interior closure + BPC guards
 * ===================================================================== */

int wubu_scale_eval_bpc(const WuBuModel *m,
                        const uint8_t *data, size_t data_len,
                        double *out_bpc, double *out_max_bn2)
{
    if (!m || !data || data_len <= (size_t)m->cfg.ctx_len + 1u) return -1;
    WuBuEvalStats ev;
    memset(&ev, 0, sizeof(ev));
    if (wubu_eval_bytes_nograd(m, data, data_len, 4, &ev) != 0) return -2;
    if (out_bpc) *out_bpc = ev.bpc;
    if (out_max_bn2) {
        double bn2 = 0.0;
        size_t T = (size_t)m->cfg.ctx_len;
        if (T >= data_len) T = data_len - 1u;
        if (T >= 2u) (void)wubu_probe_geometric_bn2(m, data, T, &bn2);
        *out_max_bn2 = bn2;
    }
    return 0;
}

static double scale_probe_max_bn2(const WuBuModel *m, const uint8_t *data, size_t data_len)
{
    if (!m || !data || data_len < 2u) return 0.0;
    size_t T = (size_t)m->cfg.ctx_len;
    if (T > 32u) T = 32u;
    if (T >= data_len) T = data_len - 1u;
    if (T < 2u) return 0.0;
    double mx = 0.0;
    for (size_t w = 0; w < 2u; w++) {
        size_t off = w * T;
        if (off + T >= data_len) break;
        double bn2 = 0.0;
        if (wubu_probe_geometric_bn2(m, data + off, T, &bn2) == 0 && bn2 > mx) mx = bn2;
    }
    return mx;
}

int wubu_scale_clamp_interior(WuBuModel *m,
                              const uint8_t *data, size_t data_len,
                              double boundary)
{
    if (!m || !data || data_len == 0u) return -1;
    if (boundary <= 0.0) return 0;
    const size_t probe_n = min_size(data_len, 128u);
    for (int it = 0; it < 16; it++) {
        double mx = scale_probe_max_bn2(m, data, probe_n);
        if (mx < boundary) return 0;
        if (it < 8) {
            double factor = clamp_d((boundary * 0.97) / mx, 0.05, 0.99);
            double cum_prev = 0.0;
            for (uint32_t l = 0; l < m->cfg.n_layers; l++) {
                float *lp = m->params + m->off_layers + (size_t)l * m->layer_stride;
                double c = wubu_layer_curvature(m, l);
                double fl = scale_curv_floor(&m->cfg, l);
                double cn = (c * factor > fl * 1.0001) ? (c * factor) : (fl * 1.0001);
                double alpha_eff = scale_alpha_from_c(&m->cfg, cn, l);
                if (m->cfg.curv_delta_res != 0u) {
                    lp[m->lo_alpha_c] = (float)(alpha_eff - cum_prev);
                    cum_prev = alpha_eff;
                } else {
                    lp[m->lo_alpha_c] = (float)alpha_eff;
                }
                if (m->cfg.per_head_curv != 0u) {
                    for (uint32_t h = 0; h < m->cfg.n_heads; h++) {
                        double ch = scale_c_from_alpha(&m->cfg, (double)lp[m->lo_alpha_c_heads + h], l);
                        double chn = (ch * factor > fl * 1.0001) ? (ch * factor) : (fl * 1.0001);
                        lp[m->lo_alpha_c_heads + h] =
                            (float)scale_alpha_from_c(&m->cfg, chn, l);
                    }
                }
            }
        } else {
            /* Curvature floor reached: damp residual output projections so
             * the interior ball closure stays strictly below the boundary. */
            const size_t D = (size_t)m->cfg.d_model;
            const size_t F = (size_t)m->cfg.d_ff;
            const double damp = 0.85;
            for (uint32_t l = 0; l < m->cfg.n_layers; l++) {
                float *lp = m->params + m->off_layers + (size_t)l * m->layer_stride;
                for (size_t i = 0; i < D * D; i++) lp[m->lo_w_out + i] *= (float)damp;
                for (size_t i = 0; i < D * F; i++) lp[m->lo_w_down + i] *= (float)damp;
                if (m->cfg.attn_window > 0u)
                    for (size_t i = 0; i < D * D; i++) lp[m->lo_w_o + i] *= (float)damp;
                if (m->cfg.delta_mem != 0u) {
                    size_t DR = (size_t)m->cfg.n_heads * scale_delta_rank(&m->cfg);
                    for (size_t i = 0; i < D * DR; i++) lp[m->lo_delta_wo + i] *= (float)damp;
                }
            }
        }
    }
    double mx = scale_probe_max_bn2(m, data, probe_n);
    return (mx < boundary) ? 0 : -1;
}

/* =====================================================================
 * Live physics telemetry
 * ===================================================================== */

void wubu_physics_tracker_init(WuBuPhysicsTracker *tracker)
{
    if (!tracker) return;
    memset(tracker, 0, sizeof(*tracker));
}

static double scale_shell_redundancy(const WuBuModel *m)
{
    if (!m || m->cfg.n_layers < 2u) return 0.0;
    double mn = 1e300, mx = 0.0;
    for (uint32_t l = 0; l < m->cfg.n_layers; l++) {
        double e = scale_layer_residual_energy(m, l);
        if (e < mn) mn = e;
        if (e > mx) mx = e;
    }
    if (mx <= 1e-18) return 0.0;
    return clamp_d(1.0 - mn / mx, 0.0, 1.0);
}

int wubu_physics_telemetry(const WuBuModel *m,
                           const uint8_t *data, size_t data_len,
                           size_t max_bytes, size_t grad_bytes,
                           WuBuPhysicsTracker *tracker,
                           WuBuPhysicsTelemetry *out)
{
    if (!m || !out) return -1;
    memset(out, 0, sizeof(*out));
    out->n_params = m->n_params;

    const size_t D = (size_t)m->cfg.d_model;
    double *cov = (double *)calloc(D * D, sizeof(double));
    if (!cov) return -2;

    double entropy_sum = 0.0, max_bn2 = 0.0;
    size_t n_tok = 0u;
    if (data && data_len > 0u) {
        size_t n = min_size(data_len, max_bytes ? max_bytes : data_len);
        WuBuState st;
        if (wubu_state_init(&st, &m->cfg) != 0) { free(cov); return -3; }
        float logits[256];
        for (size_t t = 0; t < n; t++) {
            wubu_step_token(m, &st, data[t], logits);
            entropy_sum += wubu_logits_entropy(logits);
            const float *h = st.last_hidden;
            if (h) {
                for (size_t i = 0; i < D; i++) {
                    double hi = (double)h[i];
                    for (size_t j = 0; j < D; j++) cov[i * D + j] += hi * (double)h[j];
                }
            }
            n_tok++;
        }
        wubu_state_free(&st);
        if (n_tok > 0u) {
            for (size_t i = 0; i < D * D; i++) cov[i] /= (double)n_tok;
        }
    }
    double tr = 0.0, tr2 = 0.0;
    for (size_t i = 0; i < D; i++) tr += cov[i * D + i];
    for (size_t i = 0; i < D * D; i++) tr2 += cov[i] * cov[i];
    double pr = (tr2 > 1e-18) ? (tr * tr / tr2) : 0.0;
    if (pr > (double)D) pr = (double)D;
    if (pr < 0.0) pr = 0.0;
    free(cov);

    out->effective_rank = pr;
    out->effective_rank_fraction = (D > 0u) ? pr / (double)D : 0.0;
    out->null_space_ratio = clamp_d(1.0 - out->effective_rank_fraction, 0.0, 1.0);
    out->entropy = (n_tok > 0u) ? entropy_sum / (double)n_tok : 0.0;
    out->max_bn2 = max_bn2;
    out->shell_redundancy = scale_shell_redundancy(m);

    /* Empirical Fisher-Rao trace from a live gradient probe. */
    if (data && data_len >= 2u && grad_bytes >= 2u && m->n_params > 0u) {
        size_t gn = min_size(data_len - 1u, grad_bytes);
        double *grad = (double *)calloc(m->n_params, sizeof(double));
        if (grad) {
            double fb_bn2 = 0.0;
            (void)wubu_seq_forward_backward(m, data, gn, grad, &fb_bn2);
            double sq = 0.0;
            for (size_t i = 0; i < m->n_params; i++) sq += grad[i] * grad[i];
            out->fisher_rao_trace = sq / (double)m->n_params;
            if (fb_bn2 > out->max_bn2) out->max_bn2 = fb_bn2;
            free(grad);
        }
    }

    /* Held-out BPC probe. */
    if (data && data_len > (size_t)m->cfg.ctx_len + 1u) {
        double bpc = 0.0, bn2 = 0.0;
        if (wubu_scale_eval_bpc(m, data, min_size(data_len, (size_t)m->cfg.ctx_len * 8u + 2u),
                                &bpc, &bn2) == 0) {
            out->bpc = bpc;
            if (bn2 > out->max_bn2) out->max_bn2 = bn2;
        }
    }

    /* Live velocity and slope from the tracker. */
    uint32_t nl = m->cfg.n_layers;
    if (tracker) {
        double dt = 1.0;
        if (tracker->has_prev) {
            if (m->step > tracker->prev_step) dt = (double)(m->step - tracker->prev_step);
            double vel = 0.0;
            uint32_t ncmp = min_size(tracker->n_curv, nl);
            for (uint32_t l = 0; l < ncmp; l++) {
                double c = wubu_layer_curvature(m, l);
                double d = fabs(c - tracker->prev_curv[l]) / dt;
                if (d > vel) vel = d;
            }
            out->curvature_velocity = vel;
            out->bpc_slope = (out->bpc - tracker->prev_bpc) / dt;
        }
        tracker->has_prev = true;
        tracker->prev_bpc = out->bpc;
        tracker->prev_step = m->step;
        tracker->n_curv = nl;
        for (uint32_t l = 0; l < nl && l < WUBU_MODEL_MAX_LAYERS; l++)
            tracker->prev_curv[l] = wubu_layer_curvature(m, l);
    }

    double Lphys = (double)((m->cfg.share_every2 != 0u)
                          ? ((m->cfg.n_layers + 1u) / 2u) : m->cfg.n_layers);
    double loops = (double)((m->cfg.n_loops > 0u) ? m->cfg.n_loops : 1u);
    out->d_int = out->effective_rank;
    out->m_anc = Lphys * loops;
    out->effective_capacity = out->d_int * out->m_anc;
    return 0;
}

/* =====================================================================
 * Bidirectional physics-bounded controller
 * ===================================================================== */

void wubu_scale_config_default(WuBuScaleConfig *cfg)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->mode = WUBU_SCALE_MODE_OFF;
    cfg->check_every = 50u;
    cfg->min_params = 0u;
    cfg->max_params = 0u;
    cfg->eff_rank_high = 0.80;
    cfg->eff_rank_low = 0.35;
    cfg->bn2_thresh = 0.65;
    cfg->entropy_high = 2.5;
    cfg->entropy_low = 0.40;
    cfg->fisher_high = 0.0;
    cfg->fisher_low = 0.0;
    cfg->energy_floor = 0.99;
    cfg->max_bpc_delta = 0.01;
    cfg->logit_parity_tol = 1e-4;
    cfg->stall_bpc_slope = 1e-4;
    cfg->stall_curv_vel = 1e-6;
    cfg->degrade_bpc_slope = 0.0;
    cfg->target_tolerance = 0.05;
    cfg->parity_tolerance = 1e-5;
    cfg->fold_ridge = 1e-4;
    cfg->redundancy_thresh = 0.50;
    cfg->merge_absorb = 1.0;
    cfg->interior_bound = 0.80;
    cfg->ffn_step = 16u;
    cfg->min_d_ff = 0u;
    cfg->ball_step = 1u;
    cfg->max_loops = WUBU_MODEL_MAX_LOOPS;
    cfg->calibrate = false;
    cfg->rank_high_margin = 0.05;
    cfg->rank_low_margin = 0.03;
    cfg->entropy_high_margin = 0.25;
    cfg->entropy_low_margin = 0.25;
    cfg->fisher_high_factor = 2.0;
    cfg->fisher_low_factor = 0.5;
    cfg->bn2_margin = 0.05;
    cfg->bpc_deviation = 0.05;
    cfg->bpc_sustain_count = 2u;
    cfg->baseline_refresh_every = 64u;
    cfg->baseline_probe_bytes = 256u;
    cfg->baseline_grad_bytes = 64u;
}

void wubu_scale_baseline_init(WuBuScaleBaseline *baseline)
{
    if (!baseline) return;
    memset(baseline, 0, sizeof(*baseline));
}

int wubu_scale_config_validate(const WuBuScaleConfig *cfg)
{
    if (!cfg) return -1;
    if (cfg->min_params > 0u && cfg->max_params > 0u &&
        cfg->min_params > cfg->max_params) return -1;
    if (!cfg->calibrate) return 0;
    if (!isfinite(cfg->rank_high_margin) || cfg->rank_high_margin <= 0.0) return -1;
    if (!isfinite(cfg->rank_low_margin) || cfg->rank_low_margin <= 0.0) return -1;
    if (!isfinite(cfg->entropy_high_margin) || cfg->entropy_high_margin <= 0.0) return -1;
    if (!isfinite(cfg->entropy_low_margin) || cfg->entropy_low_margin <= 0.0) return -1;
    if (!isfinite(cfg->fisher_high_factor) || cfg->fisher_high_factor <= 1.0) return -1;
    if (!isfinite(cfg->fisher_low_factor) || cfg->fisher_low_factor <= 0.0 ||
        cfg->fisher_low_factor >= 1.0) return -1;
    if (!isfinite(cfg->bn2_margin) || cfg->bn2_margin <= 0.0) return -1;
    if (!isfinite(cfg->bpc_deviation) || cfg->bpc_deviation <= 0.0) return -1;
    if (cfg->bpc_sustain_count == 0u) return -1;
    if (cfg->baseline_refresh_every == 0u) return -1;
    if (cfg->baseline_probe_bytes == 0u) return -1;
    if (cfg->baseline_grad_bytes < 2u) return -1;
    return 0;
}

int wubu_scale_calibrate(const WuBuModel *m,
                         const uint8_t *probe, size_t probe_len,
                         const WuBuScaleConfig *cfg,
                         WuBuPhysicsTracker *tracker,
                         WuBuScaleBaseline *out)
{
    if (!m || !probe || probe_len == 0u || !cfg || !out) return -1;
    if (wubu_scale_config_validate(cfg) != 0) return -2;
    WuBuPhysicsTracker local;
    if (!tracker) {
        wubu_physics_tracker_init(&local);
        tracker = &local;
    }
    WuBuScaleBaseline tmp;
    wubu_scale_baseline_init(&tmp);
    size_t pbytes = (cfg->baseline_probe_bytes > 0u)
                  ? cfg->baseline_probe_bytes : probe_len;
    size_t gbytes = (cfg->baseline_grad_bytes > 0u)
                  ? cfg->baseline_grad_bytes : pbytes;
    if (wubu_physics_telemetry(m, probe, probe_len, pbytes, gbytes,
                               tracker, &tmp.tel) != 0)
        return -3;
    tmp.valid = true;
    tmp.captured_step = m->step;
    tmp.observations = 0u;
    tmp.bpc_sustain = 0u;
    *out = tmp;
    return 0;
}

size_t wubu_scale_predicted_params(const WuBuModel *m, WuBuScaleDecisionKind kind,
                                   uint32_t target_ffn, uint32_t target_layers,
                                   uint32_t target_loops)
{
    if (!m) return 0u;
    WuBuConfig c = m->cfg;
    switch (kind) {
        case WUBU_SCALE_GROW_FFN:
        case WUBU_SCALE_SHRINK_FFN:
            if (target_ffn > 0u) c.d_ff = target_ffn;
            break;
        case WUBU_SCALE_GROW_BALL:
        case WUBU_SCALE_SHRINK_BALL:
            if (target_layers > 0u) c.n_layers = target_layers;
            break;
        case WUBU_SCALE_GROW_LOOP:
        case WUBU_SCALE_SHRINK_LOOP:
            if (target_loops > 0u) c.n_loops = target_loops;
            break;
        default:
            break;
    }
    return wubu_count_params(&c);
}

double wubu_scale_estimate_flops_per_token(const WuBuConfig *cfg)
{
    if (!cfg) return 0.0;
    const double d = (double)cfg->d_model;
    const double f = (double)cfg->d_ff;
    const double v = (double)cfg->vocab_size;
    const double t = (double)cfg->ctx_len;
    const double layers = (double)cfg->n_layers;
    const double loops = (double)(cfg->n_loops ? cfg->n_loops : 1u);
    /* Per-layer matmul work: gated FFN (gate/up/down) plus attention when on. */
    const double layer_ffn = 6.0 * d * f;
    const double layer_attn = (cfg->attn_window > 0u)
                            ? (4.0 * d * d + 4.0 * t * d) : 0.0;
    const double forward = 2.0 * v * d + loops * layers * (layer_ffn + layer_attn);
    /* Training step = forward + backward pass (3x forward MAC count). */
    return 3.0 * forward;
}

size_t wubu_process_peak_rss_bytes(void)
{
#if defined(__unix__) || defined(__APPLE__)
    struct rusage ru;
    memset(&ru, 0, sizeof(ru));
    if (getrusage(RUSAGE_SELF, &ru) == 0 && ru.ru_maxrss > 0) {
#if defined(__APPLE__)
        return (size_t)ru.ru_maxrss;
#else
        return (size_t)ru.ru_maxrss * 1024u;
#endif
    }
#endif
    return 0u;
}

static void scale_json_escape(FILE *fp, const char *s)
{
    fputc('"', fp);
    for (const unsigned char *p = (const unsigned char *)(s ? s : ""); *p; p++) {
        switch (*p) {
            case '"':  fputs("\\\"", fp); break;
            case '\\': fputs("\\\\", fp); break;
            case '\n': fputs("\\n", fp); break;
            case '\r': fputs("\\r", fp); break;
            case '\t': fputs("\\t", fp); break;
            default:
                if (*p < 0x20u) fprintf(fp, "\\u%04x", (unsigned int)*p);
                else fputc((int)*p, fp);
                break;
        }
    }
    fputc('"', fp);
}

int wubu_scale_write_json(const char *path, const char *mode,
                          const WuBuScaleSummary *summary,
                          const WuBuScaleEvent *events, size_t n_events)
{
    if (!path || !path[0] || !summary) return -1;
    FILE *fp = fopen(path, "wb");
    if (!fp) return -2;
    const char *mstr = (mode && mode[0]) ? mode : "off";
    fprintf(fp, "{\n");
    fprintf(fp, "  \"schema\": \"wubu.physics_scale.live/1\",\n");
    fprintf(fp, "  \"mode\": ");
    scale_json_escape(fp, mstr);
    fprintf(fp, ",\n");
    fprintf(fp, "  \"params_start\": %zu,\n", summary->params_start);
    fprintf(fp, "  \"params_final\": %zu,\n", summary->params_final);
    fprintf(fp, "  \"tokens\": %llu,\n", (unsigned long long)summary->tokens);
    fprintf(fp, "  \"flops_per_token\": %.6f,\n", summary->flops_per_token);
    fprintf(fp, "  \"flops_total\": %.6f,\n", summary->flops_total);
    fprintf(fp, "  \"peak_rss_bytes\": %zu,\n", summary->peak_rss_bytes);
    fprintf(fp, "  \"max_bn2\": %.6f,\n", summary->max_bn2);
    fprintf(fp, "  \"max_logit_delta\": %.9e,\n", summary->max_logit_delta);
    fprintf(fp, "  \"bpc_start\": %.6f,\n", summary->bpc_start);
    fprintf(fp, "  \"bpc_final\": %.6f,\n", summary->bpc_final);
    fprintf(fp, "  \"grow_events\": %llu,\n", (unsigned long long)summary->grow_events);
    fprintf(fp, "  \"shrink_events\": %llu,\n", (unsigned long long)summary->shrink_events);
    fprintf(fp, "  \"hold_events\": %llu,\n", (unsigned long long)summary->hold_events);
    fprintf(fp, "  \"rollback_events\": %llu,\n", (unsigned long long)summary->rollback_events);
    fprintf(fp, "  \"events\": [");
    for (size_t i = 0; i < n_events; i++) {
        const WuBuScaleEvent *e = &events[i];
        fprintf(fp, "%s\n    {\"step\": %llu, \"kind\": ", (i == 0u) ? "" : ",",
                (unsigned long long)e->step);
        scale_json_escape(fp, e->kind);
        fprintf(fp, ", \"params_before\": %zu, \"params_after\": %zu, "
                    "\"max_logit_delta\": %.9e, \"bpc_before\": %.6f, "
                    "\"bpc_after\": %.6f, \"max_bn2\": %.6f, "
                    "\"effective_rank_fraction\": %.6f, \"null_space_ratio\": %.6f, "
                    "\"fisher_rao_trace\": %.9e, \"entropy\": %.6f, \"loops\": %u, "
                    "\"reason\": ",
                e->params_before, e->params_after, e->max_logit_delta,
                e->bpc_before, e->bpc_after, e->max_bn2,
                e->effective_rank_fraction, e->null_space_ratio,
                e->fisher_rao_trace, e->entropy, e->loops);
        scale_json_escape(fp, e->reason);
        fputc('}', fp);
    }
    fprintf(fp, "%s]\n}\n", (n_events > 0u) ? "\n  " : "");
    int rc = fclose(fp);
    return (rc == 0) ? 0 : -3;
}

static uint32_t scale_round_ffn(uint32_t f)
{
    return ((f + 7u) / 8u) * 8u;
}

static double scale_conf_excess(double val, double thresh, double span)
{
    if (span <= 1e-12) return 1.0;
    return clamp_d((val - thresh) / span, 0.0, 1.0);
}

static WuBuScaleDecision scale_make(WuBuScaleDecisionKind kind,
                                    const WuBuModel *m,
                                    const WuBuScaleConfig *cfg,
                                    const WuBuPhysicsTelemetry *tel,
                                    uint32_t ffn, uint32_t layers, uint32_t loops,
                                    double conf, const char *reason)
{
    WuBuScaleDecision d;
    memset(&d, 0, sizeof(d));
    d.kind = kind;
    d.confidence = conf;
    d.target_ffn = ffn;
    d.target_layers = layers;
    d.target_loops = loops;
    d.params_before = m->n_params;
    d.params_after = wubu_scale_predicted_params(m, kind, ffn, layers, loops);
    (void)cfg;
    (void)tel;
    if (reason) snprintf(d.reason, sizeof(d.reason), "%s", reason);
    return d;
}

WuBuScaleDecision wubu_scale_decide(const WuBuModel *m,
                                    const WuBuScaleConfig *cfg,
                                    const WuBuPhysicsTelemetry *tel)
{
    WuBuScaleDecision hold = scale_make(WUBU_SCALE_HOLD, m, cfg, tel, 0u, 0u, 0u, 0.0, "hold");
    if (!m || !cfg || !tel || cfg->mode == WUBU_SCALE_MODE_OFF)
        return hold;

    const uint32_t L = m->cfg.n_layers;
    const uint32_t F = m->cfg.d_ff;
    const uint32_t K = m->cfg.n_loops ? m->cfg.n_loops : 1u;
    const uint32_t min_ff = (cfg->min_d_ff > 0u) ? cfg->min_d_ff : 8u;

    bool room_grow = (cfg->max_params == 0u || m->n_params < cfg->max_params);
    bool room_shrink = (cfg->min_params == 0u || m->n_params > cfg->min_params);
    bool force_grow = (cfg->min_params > 0u && m->n_params < cfg->min_params);
    bool force_shrink = (cfg->max_params > 0u && m->n_params > cfg->max_params);

    bool sig_bn2 = (tel->max_bn2 >= cfg->bn2_thresh);
    bool sig_rank_hi = (tel->effective_rank_fraction >= cfg->eff_rank_high);
    bool sig_fisher_hi = (cfg->fisher_high > 0.0 && tel->fisher_rao_trace >= cfg->fisher_high);
    bool sig_ent_hi = (tel->entropy >= cfg->entropy_high);
    bool sig_rank_lo = (tel->effective_rank_fraction <= cfg->eff_rank_low);
    bool sig_fisher_lo = (cfg->fisher_low > 0.0 && tel->fisher_rao_trace <= cfg->fisher_low);
    bool sig_ent_lo = (tel->entropy <= cfg->entropy_low);
    bool sig_redundant = (tel->shell_redundancy >= cfg->redundancy_thresh);
    bool sig_stall = (cfg->stall_curv_vel > 0.0 &&
                      fabs(tel->bpc_slope) <= cfg->stall_bpc_slope &&
                      tel->curvature_velocity >= cfg->stall_curv_vel);
    bool sig_degrade = (cfg->degrade_bpc_slope > 0.0 &&
                        tel->bpc_slope >= cfg->degrade_bpc_slope);

    bool want_grow = force_grow || sig_bn2 || sig_rank_hi || sig_fisher_hi ||
                     sig_ent_hi || sig_stall;
    bool want_shrink = force_shrink || sig_rank_lo || sig_fisher_lo || sig_ent_lo ||
                       sig_redundant || sig_degrade;

    int direction = 0; /* +1 grow, -1 shrink */
    if (cfg->mode == WUBU_SCALE_MODE_GROW) direction = 1;
    else if (cfg->mode == WUBU_SCALE_MODE_SHRINK) direction = -1;
    else {
        if (force_shrink) direction = -1;
        else if (force_grow) direction = 1;
        else if (want_grow) direction = 1;
        else if (want_shrink) direction = -1;
    }
    if (direction == 0) return hold;

    /* ---- GROW ---- */
    if (direction > 0) {
        if (sig_ent_hi && K < cfg->max_loops && K < WUBU_MODEL_MAX_LOOPS) {
            uint32_t tl = K + 1u;
            if (tl > cfg->max_loops) tl = cfg->max_loops;
            if (cfg->max_params == 0u ||
                wubu_scale_predicted_params(m, WUBU_SCALE_GROW_LOOP, 0u, 0u, tl) <= cfg->max_params) {
                double conf = scale_conf_excess(tel->entropy, cfg->entropy_high,
                                                (cfg->entropy_high > 1.0) ? cfg->entropy_high : 1.0);
                return scale_make(WUBU_SCALE_GROW_LOOP, m, cfg, tel, 0u, L, tl, conf,
                                  "reasoning entropy high -> spin loop");
            }
        }
        if (sig_bn2 && L < WUBU_MODEL_MAX_LAYERS) {
            uint32_t tl = L + ((cfg->ball_step > 0u) ? cfg->ball_step : 1u);
            if (tl > WUBU_MODEL_MAX_LAYERS) tl = WUBU_MODEL_MAX_LAYERS;
            size_t pa = wubu_scale_predicted_params(m, WUBU_SCALE_GROW_BALL, 0u, tl, 0u);
            if (cfg->max_params == 0u || pa <= cfg->max_params) {
                double conf = scale_conf_excess(tel->max_bn2, cfg->bn2_thresh, 1.0 - cfg->bn2_thresh);
                return scale_make(WUBU_SCALE_GROW_BALL, m, cfg, tel, 0u, tl, K, conf,
                                  "boundary pressure high -> nest ball shell");
            }
        }
        if ((sig_rank_hi || sig_fisher_hi || sig_stall) && room_grow) {
            uint32_t step = (cfg->ffn_step > 0u) ? cfg->ffn_step : 8u;
            uint32_t tf = scale_round_ffn(F + step);
            while (tf > F && cfg->max_params > 0u &&
                   wubu_scale_predicted_params(m, WUBU_SCALE_GROW_FFN, tf, 0u, 0u) > cfg->max_params)
                tf = (tf >= F + 8u) ? (tf - 8u) : F;
            if (tf > F) {
                double conf = sig_rank_hi
                    ? scale_conf_excess(tel->effective_rank_fraction, cfg->eff_rank_high,
                                        1.0 - cfg->eff_rank_high)
                    : 0.5;
                return scale_make(WUBU_SCALE_GROW_FFN, m, cfg, tel, tf, L, K, conf,
                                  (sig_rank_hi || sig_fisher_hi)
                                  ? "capacity saturated -> widen FFN"
                                  : "loss-curvature stall -> widen FFN");
            }
        }
        return hold;
    }

    /* ---- SHRINK ---- */
    bool allow_loop_shrink = (K > 1u) && (sig_ent_lo || sig_fisher_lo);
    if (allow_loop_shrink) {
        uint32_t tl = K - 1u;
        if (cfg->min_params == 0u ||
            wubu_scale_predicted_params(m, WUBU_SCALE_SHRINK_LOOP, 0u, 0u, tl) >= cfg->min_params) {
            double conf = sig_ent_lo
                ? clamp_d((cfg->entropy_low - tel->entropy) /
                          ((cfg->entropy_low > 1e-6) ? cfg->entropy_low : 1e-6), 0.0, 1.0)
                : 0.5;
            return scale_make(WUBU_SCALE_SHRINK_LOOP, m, cfg, tel, 0u, L, tl, conf,
                              "entropy/Fisher low -> relax loop");
        }
    }
    if ((sig_rank_lo || sig_degrade) && room_shrink && F > min_ff) {
        uint32_t step = (cfg->ffn_step > 0u) ? cfg->ffn_step : 8u;
        uint32_t tf = (F > step + min_ff) ? (F - step) : min_ff;
        if (tf >= F) tf = (F > min_ff) ? (F - 8u) : F;
        if ((tf % 8u) != 0u) tf = (tf / 8u) * 8u;
        if (tf < min_ff) tf = min_ff;
        while (tf > min_ff && cfg->min_params > 0u &&
               wubu_scale_predicted_params(m, WUBU_SCALE_SHRINK_FFN, tf, 0u, 0u) < cfg->min_params)
            tf = (tf >= min_ff + 8u) ? (tf - 8u) : tf;
        if (tf < F && tf >= 8u) {
            double conf = sig_rank_lo
                ? clamp_d((cfg->eff_rank_low - tel->effective_rank_fraction) /
                          ((cfg->eff_rank_low > 1e-6) ? cfg->eff_rank_low : 1e-6), 0.0, 1.0)
                : 0.5;
            return scale_make(WUBU_SCALE_SHRINK_FFN, m, cfg, tel, tf, L, K, conf,
                              sig_rank_lo ? "low effective rank -> fold FFN"
                                          : "loss degradation -> fold FFN");
        }
    }
    if (sig_redundant && L > 1u && room_shrink) {
        uint32_t tl = (L > (cfg->ball_step > 0u ? cfg->ball_step : 1u))
                    ? (L - (cfg->ball_step > 0u ? cfg->ball_step : 1u)) : 1u;
        if (tl < 1u) tl = 1u;
        if (cfg->min_params == 0u ||
            wubu_scale_predicted_params(m, WUBU_SCALE_SHRINK_BALL, 0u, tl, 0u) >= cfg->min_params) {
            return scale_make(WUBU_SCALE_SHRINK_BALL, m, cfg, tel, 0u, tl, K,
                              clamp_d(tel->shell_redundancy, 0.0, 1.0),
                              "redundant shell -> fuse ball");
        }
    }
    return hold;
}

static double scale_rel_confidence(double dev, double margin)
{
    if (!isfinite(dev) || !isfinite(margin) || margin <= 1e-12) return 0.0;
    return clamp_d((dev - margin) / margin, 0.0, 1.0);
}

WuBuScaleDecision wubu_scale_decide_calibrated(const WuBuModel *m,
                                               const WuBuScaleConfig *cfg,
                                               const WuBuPhysicsTelemetry *tel,
                                               WuBuScaleBaseline *baseline)
{
    if (!m || !cfg || !tel) {
        WuBuScaleDecision hold;
        memset(&hold, 0, sizeof(hold));
        hold.kind = WUBU_SCALE_HOLD;
        snprintf(hold.reason, sizeof(hold.reason), "hold: invalid calibrated inputs");
        return hold;
    }
    if (!cfg->calibrate)
        return wubu_scale_decide(m, cfg, tel);

    WuBuScaleDecision hold = scale_make(WUBU_SCALE_HOLD, m, cfg, tel,
                                        0u, 0u, 0u, 0.0,
                                        "hold: calibrated pressure neutral");
    if (cfg->mode == WUBU_SCALE_MODE_OFF) return hold;
    if (wubu_scale_config_validate(cfg) != 0)
        return scale_make(WUBU_SCALE_HOLD, m, cfg, tel, 0u, 0u, 0u, 0.0,
                          "hold: invalid calibration configuration");
    if (!baseline || !baseline->valid)
        return scale_make(WUBU_SCALE_HOLD, m, cfg, tel, 0u, 0u, 0u, 0.0,
                          "hold: calibration baseline unavailable");

    const WuBuPhysicsTelemetry *b = &baseline->tel;
    const uint32_t L = m->cfg.n_layers;
    const uint32_t F = m->cfg.d_ff;
    const uint32_t K = m->cfg.n_loops ? m->cfg.n_loops : 1u;
    const uint32_t min_ff = (cfg->min_d_ff > 0u) ? cfg->min_d_ff : 8u;

    bool room_grow = (cfg->max_params == 0u || m->n_params < cfg->max_params);
    bool room_shrink = (cfg->min_params == 0u || m->n_params > cfg->min_params);
    bool force_grow = (cfg->min_params > 0u && m->n_params < cfg->min_params);
    bool force_shrink = (cfg->max_params > 0u && m->n_params > cfg->max_params);

    if (tel->bpc >= b->bpc + cfg->bpc_deviation) {
        if (baseline->bpc_sustain < UINT32_MAX) baseline->bpc_sustain++;
    } else {
        baseline->bpc_sustain = 0u;
    }
    if (baseline->observations < UINT64_MAX) baseline->observations++;

    const double rank_dev_hi = tel->effective_rank_fraction - b->effective_rank_fraction;
    const double rank_dev_lo = b->effective_rank_fraction - tel->effective_rank_fraction;
    const double ent_dev_hi = tel->entropy - b->entropy;
    const double ent_dev_lo = b->entropy - tel->entropy;
    const double bn2_dev = tel->max_bn2 - b->max_bn2;

    bool sig_rank_hi = rank_dev_hi >= cfg->rank_high_margin;
    bool sig_rank_lo = rank_dev_lo >= cfg->rank_low_margin;
    bool sig_ent_hi = ent_dev_hi >= cfg->entropy_high_margin;
    bool sig_ent_lo = ent_dev_lo >= cfg->entropy_low_margin;
    bool sig_bn2 = bn2_dev >= cfg->bn2_margin;
    bool sig_fisher_hi = (b->fisher_rao_trace > 0.0)
        ? (tel->fisher_rao_trace >= b->fisher_rao_trace * cfg->fisher_high_factor)
        : (tel->fisher_rao_trace > 0.0);
    bool sig_fisher_lo = (b->fisher_rao_trace > 0.0) &&
        (tel->fisher_rao_trace <= b->fisher_rao_trace * cfg->fisher_low_factor);
    bool sig_loss = (baseline->bpc_sustain >= cfg->bpc_sustain_count);

    bool want_grow = force_grow || sig_bn2 || sig_rank_hi || sig_fisher_hi ||
                     sig_ent_hi || sig_loss;
    bool want_shrink = force_shrink || sig_rank_lo || sig_fisher_lo ||
                       sig_ent_lo;

    int direction = 0;
    if (cfg->mode == WUBU_SCALE_MODE_GROW) direction = 1;
    else if (cfg->mode == WUBU_SCALE_MODE_SHRINK) direction = -1;
    else {
        if (force_shrink) direction = -1;
        else if (force_grow) direction = 1;
        else if (want_grow) direction = 1;
        else if (want_shrink) direction = -1;
    }
    if (direction == 0) return hold;

    /* ---- GROW ---- */
    if (direction > 0) {
        if (sig_ent_hi && K < cfg->max_loops && K < WUBU_MODEL_MAX_LOOPS) {
            uint32_t tl = K + 1u;
            if (tl > cfg->max_loops) tl = cfg->max_loops;
            if (cfg->max_params == 0u ||
                wubu_scale_predicted_params(m, WUBU_SCALE_GROW_LOOP, 0u, 0u, tl) <= cfg->max_params) {
                return scale_make(WUBU_SCALE_GROW_LOOP, m, cfg, tel, 0u, L, tl,
                                  scale_rel_confidence(ent_dev_hi, cfg->entropy_high_margin),
                                  "calibrated entropy high vs baseline -> spin loop");
            }
        }
        if (sig_bn2 && L < WUBU_MODEL_MAX_LAYERS) {
            uint32_t tl = L + ((cfg->ball_step > 0u) ? cfg->ball_step : 1u);
            if (tl > WUBU_MODEL_MAX_LAYERS) tl = WUBU_MODEL_MAX_LAYERS;
            size_t pa = wubu_scale_predicted_params(m, WUBU_SCALE_GROW_BALL, 0u, tl, 0u);
            if (cfg->max_params == 0u || pa <= cfg->max_params) {
                return scale_make(WUBU_SCALE_GROW_BALL, m, cfg, tel, 0u, tl, K,
                                  scale_rel_confidence(bn2_dev, cfg->bn2_margin),
                                  "calibrated boundary pressure high vs baseline -> nest ball shell");
            }
        }
        if ((sig_rank_hi || sig_fisher_hi || sig_loss) && room_grow) {
            uint32_t step = (cfg->ffn_step > 0u) ? cfg->ffn_step : 8u;
            uint32_t tf = scale_round_ffn(F + step);
            while (tf > F && cfg->max_params > 0u &&
                   wubu_scale_predicted_params(m, WUBU_SCALE_GROW_FFN, tf, 0u, 0u) > cfg->max_params)
                tf = (tf >= F + 8u) ? (tf - 8u) : F;
            if (tf > F) {
                double conf = sig_rank_hi
                    ? scale_rel_confidence(rank_dev_hi, cfg->rank_high_margin)
                    : (sig_loss && !sig_fisher_hi ? 1.0 : 0.5);
                return scale_make(WUBU_SCALE_GROW_FFN, m, cfg, tel, tf, L, K, conf,
                                  (sig_rank_hi || sig_fisher_hi)
                                  ? "calibrated capacity pressure vs baseline -> widen FFN"
                                  : "calibrated sustained loss deviation -> widen FFN");
            }
        }
        return hold;
    }

    /* ---- SHRINK ---- */
    if ((sig_ent_lo || sig_fisher_lo) && K > 1u) {
        uint32_t tl = K - 1u;
        if (cfg->min_params == 0u ||
            wubu_scale_predicted_params(m, WUBU_SCALE_SHRINK_LOOP, 0u, 0u, tl) >= cfg->min_params) {
            double conf = sig_ent_lo
                ? scale_rel_confidence(ent_dev_lo, cfg->entropy_low_margin) : 0.5;
            return scale_make(WUBU_SCALE_SHRINK_LOOP, m, cfg, tel, 0u, L, tl, conf,
                              "calibrated entropy/Fisher low vs baseline -> relax loop");
        }
    }
    if ((sig_rank_lo || sig_fisher_lo) && room_shrink && F > min_ff) {
        uint32_t step = (cfg->ffn_step > 0u) ? cfg->ffn_step : 8u;
        uint32_t tf = (F > step + min_ff) ? (F - step) : min_ff;
        if (tf >= F) tf = (F > min_ff) ? (F - 8u) : F;
        if ((tf % 8u) != 0u) tf = (tf / 8u) * 8u;
        if (tf < min_ff) tf = min_ff;
        while (tf > min_ff && cfg->min_params > 0u &&
               wubu_scale_predicted_params(m, WUBU_SCALE_SHRINK_FFN, tf, 0u, 0u) < cfg->min_params)
            tf = (tf >= min_ff + 8u) ? (tf - 8u) : tf;
        if (tf < F && tf >= 8u) {
            double conf = sig_rank_lo
                ? scale_rel_confidence(rank_dev_lo, cfg->rank_low_margin) : 0.5;
            return scale_make(WUBU_SCALE_SHRINK_FFN, m, cfg, tel, tf, L, K, conf,
                              sig_rank_lo
                              ? "calibrated low effective rank vs baseline -> fold FFN"
                              : "calibrated low Fisher pressure vs baseline -> fold FFN");
        }
    }
    return hold;
}

static const char *scale_kind_name(WuBuScaleDecisionKind kind)
{
    switch (kind) {
        case WUBU_SCALE_HOLD: return "HOLD";
        case WUBU_SCALE_GROW_LOOP: return "GROW_LOOP";
        case WUBU_SCALE_GROW_FFN: return "GROW_FFN";
        case WUBU_SCALE_GROW_BALL: return "GROW_BALL";
        case WUBU_SCALE_SHRINK_LOOP: return "SHRINK_LOOP";
        case WUBU_SCALE_SHRINK_FFN: return "SHRINK_FFN";
        case WUBU_SCALE_SHRINK_BALL: return "SHRINK_BALL";
        default: return "UNKNOWN";
    }
}

void wubu_scale_decision_name(WuBuScaleDecisionKind kind, char *buf, size_t cap)
{
    if (!buf || cap == 0u) return;
    snprintf(buf, cap, "%s", scale_kind_name(kind));
}

int wubu_scale_apply(WuBuModel *m, const WuBuScaleDecision *dec,
                     const WuBuScaleConfig *cfg,
                     const uint8_t *val_data, size_t val_len,
                     WuBuScaleDecision *out_effective)
{
    if (!m || !dec || !cfg) return -1;
    WuBuScaleDecision eff = *dec;
    if (dec->kind == WUBU_SCALE_HOLD || cfg->mode == WUBU_SCALE_MODE_OFF) {
        if (out_effective) *out_effective = eff;
        return 0;
    }
    WuBuModel snap;
    if (wubu_model_snapshot_alloc(&snap, m) != 0) return -2;
    double bpc0 = 0.0, bn20 = 0.0;
    bool have_val = (val_data && val_len > (size_t)m->cfg.ctx_len + 1u);
    if (have_val) (void)wubu_scale_eval_bpc(m, val_data, val_len, &bpc0, &bn20);

    int rc = 0;
    switch (dec->kind) {
        case WUBU_SCALE_GROW_LOOP:
            rc = wubu_scale_spin_loop(m, dec->target_loops);
            break;
        case WUBU_SCALE_GROW_FFN:
            rc = wubu_scale_widen_ffn(m, dec->target_ffn, cfg, NULL);
            break;
        case WUBU_SCALE_GROW_BALL:
            rc = wubu_scale_nest_ball(m, cfg, NULL);
            break;
        case WUBU_SCALE_SHRINK_LOOP:
            rc = wubu_scale_relax_loop(m, dec->target_loops);
            break;
        case WUBU_SCALE_SHRINK_FFN: {
            WuBuFoldReport fr;
            memset(&fr, 0, sizeof(fr));
            double *fisher = NULL;
            if (have_val && m->n_params > 0u) {
                double *grad = (double *)calloc(m->n_params, sizeof(double));
                fisher = (double *)calloc(m->n_params, sizeof(double));
                if (grad && fisher) {
                    size_t gl = min_size(val_len - 1u, 64u);
                    double fb_bn2 = 0.0;
                    (void)wubu_seq_forward_backward(m, val_data, gl, grad, &fb_bn2);
                    for (size_t i = 0; i < m->n_params; i++) fisher[i] = grad[i] * grad[i];
                }
                free(grad);
            }
            rc = wubu_scale_fold_ffn(m, dec->target_ffn, cfg, fisher,
                                     have_val ? val_data : NULL,
                                     have_val ? val_len : 0u, &fr);
            free(fisher);
            break;
        }
        case WUBU_SCALE_SHRINK_BALL: {
            WuBuMergeReport mr;
            memset(&mr, 0, sizeof(mr));
            rc = (have_val ? wubu_scale_merge_ball_best(m, cfg, val_data, val_len, &mr)
                           : wubu_scale_merge_ball(m, UINT32_MAX, cfg, &mr));
            break;
        }
        default:
            rc = 0;
            break;
    }
    if (rc != 0) {
        wubu_free(m);
        *m = snap;
        eff.kind = WUBU_SCALE_HOLD;
        snprintf(eff.reason, sizeof(eff.reason), "morphism rejected (rc=%d) -> rollback", rc);
        if (out_effective) *out_effective = eff;
        return 0;
    }
    /* Exact growth morphisms must preserve the function; reject any drift. */
    if (have_val && cfg->logit_parity_tol > 0.0 &&
        (dec->kind == WUBU_SCALE_GROW_BALL || dec->kind == WUBU_SCALE_GROW_FFN)) {
        size_t n = min_size(val_len, (size_t)m->cfg.ctx_len);
        double delta = 0.0;
        if (n > 0u &&
            wubu_scale_logits_delta(&snap, m, val_data, n, &delta) == 0 &&
            delta > cfg->logit_parity_tol) {
            wubu_free(m);
            *m = snap;
            eff.kind = WUBU_SCALE_HOLD;
            snprintf(eff.reason, sizeof(eff.reason),
                     "parity guard rejected (delta %.3e > %.3e) -> rollback",
                     delta, cfg->logit_parity_tol);
            if (out_effective) *out_effective = eff;
            return 0;
        }
    }
    if (have_val && cfg->interior_bound > 0.0)
        (void)wubu_scale_clamp_interior(m, val_data, val_len, cfg->interior_bound);

    if (have_val) {
        double bpc1 = 0.0, bn21 = 0.0;
        (void)wubu_scale_eval_bpc(m, val_data, val_len, &bpc1, &bn21);
        if (bpc1 - bpc0 > cfg->max_bpc_delta) {
            wubu_free(m);
            *m = snap;
            eff.kind = WUBU_SCALE_HOLD;
            snprintf(eff.reason, sizeof(eff.reason),
                     "BPC guard rejected (%.4f -> %.4f, delta %.4f > %.4f) -> rollback",
                     bpc0, bpc1, bpc1 - bpc0, cfg->max_bpc_delta);
            if (out_effective) *out_effective = eff;
            return 0;
        }
        eff.params_after = m->n_params;
        if (out_effective) *out_effective = eff;
        wubu_model_snapshot_free(&snap);
        return 0;
    }
    eff.params_after = m->n_params;
    if (out_effective) *out_effective = eff;
    wubu_model_snapshot_free(&snap);
    return 0;
}

/* =====================================================================
 * Unified model-family target planning + grow/shrink round-trip driver
 * ===================================================================== */

static uint32_t family_ff_step(const WuBuScaleConfig *cfg)
{
    uint32_t step = (cfg && cfg->ffn_step > 0u) ? cfg->ffn_step : 16u;
    step = ((step + 7u) / 8u) * 8u;
    if (step < 8u) step = 8u;
    return step;
}

static uint32_t family_ff_floor(const WuBuScaleConfig *cfg)
{
    uint32_t floor_ff = (cfg && cfg->min_d_ff > 0u) ? cfg->min_d_ff : 8u;
    floor_ff = ((floor_ff + 7u) / 8u) * 8u;
    if (floor_ff < 8u) floor_ff = 8u;
    return floor_ff;
}

static size_t family_distance(size_t a, size_t b)
{
    return (a >= b) ? (a - b) : (b - a);
}

static uint32_t family_best_ff_for_params(const WuBuConfig *base,
                                          uint32_t layers, uint32_t loops,
                                          size_t target, uint32_t step,
                                          uint32_t anchor_ff, uint32_t min_ff,
                                          uint32_t max_ff, int direction,
                                          size_t *out_params)
{
    WuBuConfig c = *base;
    c.n_layers = layers;
    c.n_loops = loops;
    c.d_ff = anchor_ff;
    size_t p0 = wubu_count_params(&c);
    c.d_ff = anchor_ff + 8u;
    size_t p1 = wubu_count_params(&c);
    if (p1 <= p0) {
        if (out_params) *out_params = p0;
        return anchor_ff;
    }

    /* FFN width enters the parameter count linearly, so solve analytically
     * for the closest quantum, then verify the neighbouring candidates. */
    double slope = (double)(p1 - p0) / 8.0;
    double ideal = (double)anchor_ff + ((double)target - (double)p0) / slope;
    if (direction > 0 && ideal < (double)anchor_ff) ideal = (double)anchor_ff;
    if (direction < 0 && ideal > (double)anchor_ff) ideal = (double)anchor_ff;
    if (ideal < (double)min_ff) ideal = (double)min_ff;
    if (ideal > (double)max_ff) ideal = (double)max_ff;

    double rel = (ideal - (double)anchor_ff) / (double)step;
    long long k = (rel >= 0.0) ? (long long)llround(rel) : -(long long)llround(-rel);
    uint32_t cand = anchor_ff;
    if (k >= 0) {
        size_t f = (size_t)anchor_ff + (size_t)k * (size_t)step;
        if (f > max_ff) f = max_ff;
        cand = (uint32_t)f;
    } else {
        size_t d = (size_t)(-k) * (size_t)step;
        cand = (d >= anchor_ff) ? min_ff : (uint32_t)(anchor_ff - (uint32_t)d);
        if (cand < min_ff) cand = min_ff;
    }
    if (direction > 0 && cand < anchor_ff) cand = anchor_ff;
    if (direction < 0 && cand > anchor_ff) cand = anchor_ff;

    uint32_t candidates[6];
    int nc = 0;
    candidates[nc++] = anchor_ff;
    candidates[nc++] = cand;
    if (cand <= UINT32_MAX - step && cand + step <= max_ff) candidates[nc++] = cand + step;
    if (cand >= step && cand - step >= min_ff) candidates[nc++] = cand - step;
    candidates[nc++] = min_ff;
    if (max_ff != UINT32_MAX) candidates[nc++] = max_ff;

    uint32_t best_f = anchor_ff;
    size_t best_p = p0;
    size_t best_dist = family_distance(p0, target);
    for (int i = 0; i < nc; i++) {
        uint32_t f = candidates[i];
        if (f < min_ff || f > max_ff || (f % 8u) != 0u) continue;
        c.d_ff = f;
        size_t p = wubu_count_params(&c);
        size_t dist = family_distance(p, target);
        if (dist < best_dist || (dist == best_dist && f == anchor_ff)) {
            best_f = f;
            best_p = p;
            best_dist = dist;
        }
    }
    if (out_params) *out_params = best_p;
    return best_f;
}

int wubu_scale_plan_family(const WuBuModel *m, const WuBuScaleConfig *cfg,
                           uint32_t target_layers, uint32_t target_ff,
                           uint32_t target_loops, size_t target_params,
                           WuBuFamilyPlan *out)
{
    if (!m || !out) return -1;
    memset(out, 0, sizeof(*out));

    const WuBuConfig base = m->cfg;
    const uint32_t cur_l = base.n_layers;
    const uint32_t cur_f = base.d_ff;
    const uint32_t cur_k = base.n_loops ? base.n_loops : 1u;
    const uint32_t step = family_ff_step(cfg);
    const uint32_t floor_ff = family_ff_floor(cfg);
    const double tolerance = (cfg && cfg->target_tolerance >= 0.0)
                           ? cfg->target_tolerance : 0.0;

    if (target_layers > WUBU_MODEL_MAX_LAYERS) return -2;
    if (target_loops > WUBU_MODEL_MAX_LOOPS) return -2;
    if (target_ff > 0u && (target_ff % 8u) != 0u) return -2;
    if (target_ff > 0u && target_ff < floor_ff) return -2;

    uint32_t plan_l = target_layers ? target_layers : cur_l;
    uint32_t plan_k = target_loops ? target_loops : cur_k;
    uint32_t plan_f = target_ff ? target_ff : cur_f;

    if (target_params > 0u && target_layers == 0u && target_ff == 0u) {
        /* Search layers x FFN for the closest parameter budget.  Growth is
         * monotonic (no shrinking one dimension while growing another), and
         * checkpoints that share physical layers keep the physical layer count
         * fixed because nested-ball growth is intentionally unsupported. */
        const size_t cur_params = wubu_count_params(&base);
        const bool grow = target_params >= cur_params;
        uint32_t lo_l = grow ? cur_l : 1u;
        uint32_t hi_l = grow ? WUBU_MODEL_MAX_LAYERS : cur_l;
        if (base.share_every2 != 0u) { lo_l = cur_l; hi_l = cur_l; }
        uint32_t min_ff = grow ? cur_f : ((floor_ff < cur_f) ? floor_ff : cur_f);
        uint32_t max_ff = grow ? UINT32_MAX : cur_f;
        int direction = grow ? 1 : -1;
        size_t best_dist = family_distance(cur_params, target_params);
        uint32_t best_l = cur_l, best_f = cur_f;
        for (uint32_t l = lo_l; l <= hi_l; l++) {
            size_t cand_p = 0u;
            uint32_t cand_f = family_best_ff_for_params(&base, l, plan_k,
                                                        target_params, step,
                                                        cur_f, min_ff, max_ff,
                                                        direction, &cand_p);
            size_t dist = family_distance(cand_p, target_params);
            uint32_t cand_dl = (l >= cur_l) ? (l - cur_l) : (cur_l - l);
            uint32_t best_dl = (best_l >= cur_l) ? (best_l - cur_l) : (cur_l - best_l);
            if (dist < best_dist ||
                (dist == best_dist && cand_dl < best_dl) ||
                (dist == best_dist && cand_dl == best_dl && cand_f < best_f)) {
                best_dist = dist;
                best_l = l;
                best_f = cand_f;
            }
        }
        plan_l = best_l;
        plan_f = best_f;
    }

    WuBuConfig planned = base;
    planned.n_layers = plan_l;
    planned.d_ff = plan_f;
    planned.n_loops = plan_k;
    size_t predicted = wubu_count_params(&planned);

    out->target_layers = target_layers;
    out->target_ff = target_ff;
    out->target_loops = target_loops;
    out->target_params = target_params;
    out->tolerance = tolerance;
    out->planned_layers = plan_l;
    out->planned_ff = plan_f;
    out->planned_loops = plan_k;
    out->predicted_params = predicted;
    out->relative_error = (target_params > 0u)
        ? (double)family_distance(predicted, target_params) / (double)target_params
        : 0.0;
    out->within_tolerance = (target_params == 0u) ||
                            (out->relative_error <= tolerance + 1e-12);
    (void)cur_k;
    return 0;
}

static int family_model_finite(const WuBuModel *m)
{
    if (!m || !m->params || m->n_params == 0u) return 0;
    for (size_t i = 0; i < m->n_params; i++) {
        if (!isfinite((double)m->params[i])) return 0;
    }
    return 1;
}

static int family_apply_one(WuBuModel *m, WuBuScaleDecisionKind kind,
                            uint32_t target_ff, uint32_t target_layers,
                            uint32_t target_loops, const WuBuScaleConfig *cfg,
                            const uint8_t *val_data, size_t val_len,
                            const uint8_t *probe, size_t probe_len,
                            WuBuFamilyApplyReport *rep)
{
    const bool exact_growth = (kind == WUBU_SCALE_GROW_BALL ||
                               kind == WUBU_SCALE_GROW_FFN);
    const uint32_t loops_before = m->cfg.n_loops ? m->cfg.n_loops : 1u;
    float logits_before[256];
    bool have_before = false;
    if (exact_growth) {
        if (wubu_seq_logits(m, probe, probe_len, loops_before, logits_before) != 0) {
            snprintf(rep->error, sizeof(rep->error),
                     "pre-growth logits failed for kind=%d", (int)kind);
            return -1;
        }
        have_before = true;
    }

    WuBuScaleDecision dec;
    memset(&dec, 0, sizeof(dec));
    dec.kind = kind;
    dec.target_ffn = target_ff;
    dec.target_layers = target_layers;
    dec.target_loops = target_loops;
    dec.params_before = m->n_params;
    dec.params_after = wubu_scale_predicted_params(m, kind, target_ff,
                                                   target_layers, target_loops);

    WuBuScaleDecision eff;
    memset(&eff, 0, sizeof(eff));
    int rc = wubu_scale_apply(m, &dec, cfg, val_data, val_len, &eff);
    if (rc != 0 || eff.kind != kind) {
        rep->ops_rolled_back++;
        snprintf(rep->error, sizeof(rep->error),
                 "morphism %d rejected (%.120s)", (int)kind,
                 eff.reason[0] ? eff.reason : "guard rollback");
        return -2;
    }
    rep->ops_applied++;
    if (kind == WUBU_SCALE_GROW_LOOP || kind == WUBU_SCALE_GROW_FFN ||
        kind == WUBU_SCALE_GROW_BALL) rep->grow_ops++;
    else rep->shrink_ops++;

    if (have_before) {
        float logits_after[256];
        if (wubu_seq_logits(m, probe, probe_len, loops_before, logits_after) != 0) {
            snprintf(rep->error, sizeof(rep->error),
                     "post-growth logits failed for kind=%d", (int)kind);
            return -3;
        }
        double mx = 0.0;
        for (int i = 0; i < 256; i++) {
            double d = fabs((double)logits_before[i] - (double)logits_after[i]);
            if (d > mx) mx = d;
        }
        if (!isfinite(mx)) {
            snprintf(rep->error, sizeof(rep->error),
                     "non-finite logits parity for kind=%d", (int)kind);
            return -4;
        }
        if (mx > rep->growth_logits_max_abs) rep->growth_logits_max_abs = mx;
    }
    return 0;
}

int wubu_scale_apply_family(WuBuModel *m, const WuBuFamilyPlan *plan,
                            const WuBuScaleConfig *cfg,
                            const uint8_t *val_data, size_t val_len,
                            WuBuFamilyApplyReport *out)
{
    if (!m || !plan || !cfg || !out) return -1;
    WuBuScaleConfig local_cfg = *cfg;
    local_cfg.mode = WUBU_SCALE_MODE_AUTO;
    cfg = &local_cfg;
    memset(out, 0, sizeof(*out));
    out->target_params = plan->target_params;
    out->layers_before = m->cfg.n_layers;
    out->layers_after = m->cfg.n_layers;
    out->ff_before = m->cfg.d_ff;
    out->ff_after = m->cfg.d_ff;
    out->loops_before = m->cfg.n_loops ? m->cfg.n_loops : 1u;
    out->loops_after = out->loops_before;
    out->d_model = m->cfg.d_model;
    out->n_heads = m->cfg.n_heads;
    out->ctx_len = m->cfg.ctx_len;
    out->params_before = m->n_params;
    out->params_after = m->n_params;

    if (!val_data || val_len <= (size_t)m->cfg.ctx_len + 1u) {
        snprintf(out->error, sizeof(out->error),
                 "family scaling requires validation calibration data > ctx_len");
        return -2;
    }

    WuBuPhysicsTracker tracker;
    wubu_physics_tracker_init(&tracker);
    WuBuPhysicsTelemetry tb;
    memset(&tb, 0, sizeof(tb));
    if (wubu_physics_telemetry(m, val_data, val_len, 256u, 64u, &tracker, &tb) != 0) {
        snprintf(out->error, sizeof(out->error), "pre-scale telemetry failed");
        return -3;
    }
    out->bpc_before = tb.bpc;
    out->max_bn2_before = tb.max_bn2;
    out->effective_rank_before = tb.effective_rank;
    out->null_space_before = tb.null_space_ratio;
    out->fisher_before = tb.fisher_rao_trace;
    {
        double bpc_full = 0.0, bn2_full = 0.0;
        if (wubu_scale_eval_bpc(m, val_data, val_len, &bpc_full, &bn2_full) == 0) {
            out->bpc_before = bpc_full;
            if (bn2_full > out->max_bn2_before) out->max_bn2_before = bn2_full;
        }
    }

    uint8_t probe[32];
    size_t probe_len = (val_len < sizeof(probe)) ? val_len : sizeof(probe);
    if (probe_len > (size_t)m->cfg.ctx_len) probe_len = (size_t)m->cfg.ctx_len;
    if (probe_len < 2u) probe_len = 2u;
    memcpy(probe, val_data, probe_len);

    /* Loop depth first (shared parameters), then nested shells, then FFN
     * tangent width.  Every step goes through the BPC-guarded morphism. */
    uint32_t k = m->cfg.n_loops ? m->cfg.n_loops : 1u;
    while (k < plan->planned_loops) {
        if (family_apply_one(m, WUBU_SCALE_GROW_LOOP, 0u, 0u, k + 1u, cfg,
                             val_data, val_len, probe, probe_len, out) != 0)
            return -4;
        k = m->cfg.n_loops ? m->cfg.n_loops : 1u;
    }
    while (k > plan->planned_loops) {
        if (family_apply_one(m, WUBU_SCALE_SHRINK_LOOP, 0u, 0u, k - 1u, cfg,
                             val_data, val_len, probe, probe_len, out) != 0)
            return -4;
        k = m->cfg.n_loops ? m->cfg.n_loops : 1u;
    }

    while (m->cfg.n_layers < plan->planned_layers) {
        if (family_apply_one(m, WUBU_SCALE_GROW_BALL, 0u, m->cfg.n_layers + 1u,
                             0u, cfg, val_data, val_len, probe, probe_len, out) != 0)
            return -5;
    }
    while (m->cfg.n_layers > plan->planned_layers) {
        if (family_apply_one(m, WUBU_SCALE_SHRINK_BALL, 0u, m->cfg.n_layers - 1u,
                             0u, cfg, val_data, val_len, probe, probe_len, out) != 0)
            return -5;
    }

    if (plan->planned_ff > m->cfg.d_ff) {
        if (family_apply_one(m, WUBU_SCALE_GROW_FFN, plan->planned_ff, 0u, 0u,
                             cfg, val_data, val_len, probe, probe_len, out) != 0)
            return -6;
    } else if (plan->planned_ff < m->cfg.d_ff) {
        if (family_apply_one(m, WUBU_SCALE_SHRINK_FFN, plan->planned_ff, 0u, 0u,
                             cfg, val_data, val_len, probe, probe_len, out) != 0)
            return -6;
    }

    out->layers_after = m->cfg.n_layers;
    out->ff_after = m->cfg.d_ff;
    out->loops_after = m->cfg.n_loops ? m->cfg.n_loops : 1u;
    out->params_after = m->n_params;

    if (out->layers_after != plan->planned_layers ||
        out->ff_after != plan->planned_ff ||
        out->loops_after != plan->planned_loops) {
        snprintf(out->error, sizeof(out->error),
                 "target layout mismatch after morphisms (%uL/%uF/%uK vs %uL/%uF/%uK)",
                 out->layers_after, out->ff_after, out->loops_after,
                 plan->planned_layers, plan->planned_ff, plan->planned_loops);
        return -7;
    }

    WuBuPhysicsTelemetry ta;
    memset(&ta, 0, sizeof(ta));
    if (wubu_physics_telemetry(m, val_data, val_len, 256u, 64u, &tracker, &ta) != 0) {
        snprintf(out->error, sizeof(out->error), "post-scale telemetry failed");
        return -8;
    }
    out->bpc_after = ta.bpc;
    out->max_bn2_after = ta.max_bn2;
    out->effective_rank_after = ta.effective_rank;
    out->null_space_after = ta.null_space_ratio;
    out->fisher_after = ta.fisher_rao_trace;
    out->curvature_velocity_after = ta.curvature_velocity;
    out->shell_redundancy_after = ta.shell_redundancy;
    {
        double bpc_full = 0.0, bn2_full = 0.0;
        if (wubu_scale_eval_bpc(m, val_data, val_len, &bpc_full, &bn2_full) == 0) {
            out->bpc_after = bpc_full;
            if (bn2_full > out->max_bn2_after) out->max_bn2_after = bn2_full;
        }
    }

    if (cfg->interior_bound > 0.0 &&
        (!isfinite(out->max_bn2_after) || out->max_bn2_after >= cfg->interior_bound)) {
        (void)wubu_scale_clamp_interior(m, val_data, val_len, cfg->interior_bound);
        double bpc_clamped = 0.0, bn2_clamped = 0.0;
        if (wubu_scale_eval_bpc(m, val_data, val_len,
                                &bpc_clamped, &bn2_clamped) == 0) {
            out->bpc_after = bpc_clamped;
            out->max_bn2_after = bn2_clamped;
        }
    }

    out->bpc_delta = out->bpc_after - out->bpc_before;
    out->finite = family_model_finite(m) &&
                  isfinite(out->bpc_before) && isfinite(out->bpc_after) &&
                  isfinite(out->max_bn2_before) && isfinite(out->max_bn2_after);
    out->growth_parity_ok = isfinite(out->growth_logits_max_abs) &&
                            out->growth_logits_max_abs <= cfg->parity_tolerance;
    out->bpc_guard_ok = isfinite(out->bpc_delta) &&
                        out->bpc_delta <= cfg->max_bpc_delta + 1e-9;
    out->interior_ok = isfinite(out->max_bn2_after) &&
                       cfg->interior_bound > 0.0 &&
                       out->max_bn2_after < cfg->interior_bound;

    if (!out->finite) {
        snprintf(out->error, sizeof(out->error),
                 "non-finite state after family scaling");
        return -9;
    }
    if (!out->growth_parity_ok) {
        snprintf(out->error, sizeof(out->error),
                 "exact growth parity %.3e > %.3e",
                 out->growth_logits_max_abs, cfg->parity_tolerance);
        return -10;
    }
    if (!out->bpc_guard_ok) {
        snprintf(out->error, sizeof(out->error),
                 "BPC guard failed: %.4f -> %.4f (delta %+.4f > %+.4f)",
                 out->bpc_before, out->bpc_after, out->bpc_delta,
                 cfg->max_bpc_delta);
        return -11;
    }
    if (!out->interior_ok) {
        snprintf(out->error, sizeof(out->error),
                 "interior bound failed: max_bn2 %.4f >= %.4f",
                 out->max_bn2_after, cfg->interior_bound);
        return -12;
    }
    return 0;
}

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