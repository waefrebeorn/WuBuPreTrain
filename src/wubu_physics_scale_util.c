/*
 * wubu_physics_scale_util.c -- Deterministic math, ring and copy helpers.
 */
#include "wubu_physics_scale_internal.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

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

double scale_urand(uint64_t *s)
{
    uint64_t z = scale_splitmix(s);
    return ((double)(z >> 11) * (1.0 / 9007199254740992.0)) * 2.0 - 1.0;
}

size_t scale_min_size(size_t a, size_t b) { return (a < b) ? a : b; }
double scale_clamp_d(double x, double lo, double hi)
{
    return (x < lo) ? lo : ((x > hi) ? hi : x);
}

size_t scale_delta_rank(const WuBuConfig *cfg)
{
    uint32_t r = cfg->delta_rank;
    if (r == 0u) r = (cfg->n_heads > 0u) ? (cfg->d_model / cfg->n_heads) : 0u;
    if (r > 32u) r = 32u;
    return (size_t)r;
}

double scale_curv_floor(const WuBuConfig *cfg, uint32_t layer)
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

double scale_alpha_from_c(const WuBuConfig *cfg, double c, uint32_t layer)
{
    double y = c - scale_curv_floor(cfg, layer);
    return scale_softplus_inv(y);
}

double scale_c_from_alpha(const WuBuConfig *cfg, double alpha, uint32_t layer)
{
    double sp = (alpha > 25.0) ? alpha : log1p(exp(alpha));
    return sp + scale_curv_floor(cfg, layer);
}

void scale_copy_block(float *dst, size_t doff, const float *src, size_t soff, size_t n)
{
    if (n == 0u) return;
    memcpy(dst + doff, src + soff, n * sizeof(float));
}

size_t scale_patch_block_len(const WuBuModel *m)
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

void scale_copy_meta(WuBuModel *dst, const WuBuModel *src)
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

int scale_alloc_opt(WuBuModel *dst, const WuBuModel *src)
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
