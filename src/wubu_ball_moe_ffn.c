/*
 * wubu_ball_moe_ffn.c -- live sequence-FFN adapter for the Ball-MoE engine.
 *
 * The model stores one float32 parameter block per layer (see
 * WuBuBallMoEFfnLayout).  Each forward/backward call builds a local
 * WuBuBallMoE (double precision) from that block so hive workers never share
 * mutable engine state; gradients are accumulated into the model's double
 * gradient block.  Only the selection-only router bias is written back into
 * the float block (atomically) when cfg->bias_rate > 0.
 */
#define _POSIX_C_SOURCE 200809L

#include "wubu_ball_moe_ffn.h"
#include "wubu_ball_moe.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

/* ---- deterministic PRNG for block initialization (splitmix64) ---- */
static uint64_t ffn_splitmix(uint64_t *state)
{
    uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static double ffn_uniform(uint64_t *state)
{
    uint64_t u = ffn_splitmix(state) >> 11;
    return (double)u * (1.0 / 9007199254740992.0);
}

static double ffn_normal(uint64_t *state)
{
    double u1 = ffn_uniform(state);
    double u2 = ffn_uniform(state);
    if (u1 < 1e-12) u1 = 1e-12;
    return sqrt(-2.0 * log(u1)) * cos(6.2831853071795864769 * u2);
}

static void ffn_atomic_add_f32(float *dst, float delta)
{
#if defined(__GNUC__) || defined(__clang__)
    uint32_t cur;
    memcpy(&cur, dst, sizeof(cur));
    for (;;) {
        float f;
        memcpy(&f, &cur, sizeof(f));
        float nf = f + delta;
        uint32_t next;
        memcpy(&next, &nf, sizeof(next));
        if (__atomic_compare_exchange_n((uint32_t *)(void *)dst, &cur, next, 0,
                                        __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
            break;
        }
    }
#else
    *dst += delta;
#endif
}

void wubu_ball_moe_ffn_layout(const WuBuBallMoEFfnCfg *cfg,
                              WuBuBallMoEFfnLayout *out)
{
    if (out == NULL) {
        return;
    }
    memset(out, 0, sizeof(*out));
    if (cfg == NULL) {
        return;
    }
    const size_t D = (size_t)cfg->dim;
    const size_t E = (size_t)cfg->n_experts;
    const size_t S = (size_t)cfg->n_shared;
    const size_t H = (size_t)cfg->hidden;
    size_t off = 0u;
    out->proto = off;     off += E * D;
    out->router_w = off;  off += E * D;
    out->router_b = off;  off += E;
    out->bias = off;      off += E;
    out->w1 = off;        off += E * H * D;
    out->b1 = off;        off += E * H;
    out->w2 = off;        off += E * D * H;
    out->b2 = off;        off += E * D;
    out->sh_w1 = off;     off += S * H * D;
    out->sh_b1 = off;     off += S * H;
    out->sh_w2 = off;     off += S * D * H;
    out->sh_b2 = off;     off += S * D;
    out->total = off;
}

int wubu_ball_moe_ffn_init(float *block, const WuBuBallMoEFfnCfg *cfg,
                           uint64_t seed)
{
    if (block == NULL || cfg == NULL || cfg->dim == 0u ||
        cfg->n_experts == 0u || cfg->hidden == 0u ||
        cfg->top_k == 0u || cfg->top_k > cfg->n_experts ||
        !(cfg->curvature > 0.0) || !isfinite(cfg->curvature)) {
        return -1;
    }
    WuBuBallMoEFfnLayout lay;
    wubu_ball_moe_ffn_layout(cfg, &lay);
    if (lay.total == 0u) {
        return -1;
    }
    memset(block, 0, lay.total * sizeof(float));
    uint64_t st = (seed != 0u) ? seed : cfg->seed;

    const size_t E = cfg->n_experts;
    const size_t S = cfg->n_shared;
    const size_t D = cfg->dim;
    const size_t H = cfg->hidden;
    const double proto_scale = cfg->prototype_init_radius /
                               ((double)D > 0.0 ? sqrt((double)D) : 1.0);
    for (size_t i = 0; i < E * D; i++) {
        block[lay.proto + i] = (float)(ffn_normal(&st) * proto_scale);
    }
    for (size_t i = 0; i < E * D; i++) {
        block[lay.router_w + i] = (float)(ffn_normal(&st) * cfg->router_init_scale);
    }
    for (size_t i = 0; i < E; i++) {
        block[lay.router_b + i] = 0.0f;
        block[lay.bias + i] = 0.0f;
    }
    const double w1_scale = cfg->expert_init_scale /
                            ((double)D > 0.0 ? sqrt((double)D) : 1.0);
    const double w2_scale = cfg->expert_init_scale /
                            ((double)H > 0.0 ? sqrt((double)H) : 1.0);
    for (size_t i = 0; i < E * H * D; i++) {
        block[lay.w1 + i] = (float)(ffn_normal(&st) * w1_scale);
    }
    for (size_t i = 0; i < E * D * H; i++) {
        block[lay.w2 + i] = (float)(ffn_normal(&st) * w2_scale);
    }
    for (size_t i = 0; i < S * H * D; i++) {
        block[lay.sh_w1 + i] = (float)(ffn_normal(&st) * w1_scale);
    }
    for (size_t i = 0; i < S * D * H; i++) {
        block[lay.sh_w2 + i] = (float)(ffn_normal(&st) * w2_scale);
    }
    return 0;
}

/* Build the local double engine from a float32 layer block. */
static int ffn_engine_load(WuBuBallMoE *m, const WuBuBallMoEFfnCfg *cfg,
                           const float *block)
{
    WuBuBallMoECfg mc;
    wubu_ball_moe_cfg_default(&mc);
    mc.n_experts = cfg->n_experts;
    mc.n_shared = cfg->n_shared;
    mc.dim = cfg->dim;
    mc.hidden = cfg->hidden;
    mc.top_k = cfg->top_k;
    mc.routing_mode = (uint32_t)WUBU_BALL_MOE_DROPLESS;
    mc.euclid = cfg->euclid ? 1u : 0u;
    mc.curvature = cfg->curvature;
    mc.temperature = cfg->temperature;
    mc.z_loss_weight = cfg->z_loss_weight;
    mc.bias_rate = cfg->bias_rate;
    mc.bias_momentum = cfg->bias_momentum;
    mc.bias_clamp = cfg->bias_clamp;
    mc.shared_weight = cfg->shared_weight;
    mc.eps = cfg->eps;
    mc.capacity_factor = 1e9;   /* dropless: capacity never truncates */
    mc.seed = cfg->seed;
    if (wubu_ball_moe_init(m, &mc) != 0) {
        return -1;
    }
    WuBuBallMoEFfnLayout lay;
    wubu_ball_moe_ffn_layout(cfg, &lay);
    const size_t E = cfg->n_experts;
    const size_t S = cfg->n_shared;
    const size_t D = cfg->dim;
    const size_t H = cfg->hidden;
    for (size_t i = 0; i < E * D; i++) {
        m->p.prototypes[i] = (double)block[lay.proto + i];
        m->p.router_w[i] = (double)block[lay.router_w + i];
    }
    for (size_t i = 0; i < E; i++) {
        m->p.router_b[i] = (double)block[lay.router_b + i];
        m->p.router_bias[i] = (double)block[lay.bias + i];
    }
    for (size_t i = 0; i < E * H * D; i++) {
        m->p.w1[i] = (double)block[lay.w1 + i];
    }
    for (size_t i = 0; i < E * H; i++) {
        m->p.b1[i] = (double)block[lay.b1 + i];
    }
    for (size_t i = 0; i < E * D * H; i++) {
        m->p.w2[i] = (double)block[lay.w2 + i];
    }
    for (size_t i = 0; i < E * D; i++) {
        m->p.b2[i] = (double)block[lay.b2 + i];
    }
    if (S > 0u) {
        for (size_t i = 0; i < S * H * D; i++) {
            m->p.shared_w1[i] = (double)block[lay.sh_w1 + i];
        }
        for (size_t i = 0; i < S * H; i++) {
            m->p.shared_b1[i] = (double)block[lay.sh_b1 + i];
        }
        for (size_t i = 0; i < S * D * H; i++) {
            m->p.shared_w2[i] = (double)block[lay.sh_w2 + i];
        }
        for (size_t i = 0; i < S * D; i++) {
            m->p.shared_b2[i] = (double)block[lay.sh_b2 + i];
        }
    }
    return 0;
}

int wubu_ball_moe_ffn_forward(const WuBuBallMoEFfnCfg *cfg, float *block,
                              const float *x, size_t T, float *out,
                              uint64_t *loads_out)
{
    if (cfg == NULL || block == NULL || x == NULL || out == NULL || T == 0u ||
        cfg->dim == 0u) {
        return -1;
    }
    WuBuBallMoE moe;
    if (ffn_engine_load(&moe, cfg, block) != 0) {
        return -1;
    }
    const size_t D = cfg->dim;
    const size_t E = cfg->n_experts;
    double *xd = (double *)malloc(T * D * sizeof(double));
    double *od = (double *)malloc(T * D * sizeof(double));
    if (xd == NULL || od == NULL) {
        free(xd); free(od);
        wubu_ball_moe_free(&moe);
        return -1;
    }
    for (size_t i = 0; i < T * D; i++) {
        xd[i] = (double)x[i];
    }
    int rc = wubu_ball_moe_forward(&moe, xd, T, od, NULL);
    if (rc == 0) {
        for (size_t i = 0; i < T * D; i++) {
            out[i] = (float)od[i];
        }
        if (loads_out != NULL) {
            for (size_t e = 0; e < E; e++) {
                loads_out[e] = moe.p.loads[e];
            }
        }
        if (cfg->bias_rate > 0.0) {
            double old_bias[64];
            uint32_t ne = (E <= 64u) ? (uint32_t)E : 64u;
            for (uint32_t e = 0; e < ne; e++) {
                old_bias[e] = moe.p.router_bias[e];
            }
            if (wubu_ball_moe_update_router_bias(&moe) == 0) {
                WuBuBallMoEFfnLayout lay;
                wubu_ball_moe_ffn_layout(cfg, &lay);
                for (uint32_t e = 0; e < ne; e++) {
                    double delta = moe.p.router_bias[e] - old_bias[e];
                    if (delta != 0.0) {
                        ffn_atomic_add_f32(block + lay.bias + e, (float)delta);
                    }
                }
            }
        }
    }
    free(xd);
    free(od);
    wubu_ball_moe_free(&moe);
    return (rc == 0) ? 0 : -1;
}

int wubu_ball_moe_ffn_backward(const WuBuBallMoEFfnCfg *cfg, const float *block,
                               const float *x, const float *dout, size_t T,
                               float *dx, double *grad_block)
{
    if (cfg == NULL || block == NULL || x == NULL || dout == NULL ||
        dx == NULL || grad_block == NULL || T == 0u || cfg->dim == 0u) {
        return -1;
    }
    WuBuBallMoE moe;
    if (ffn_engine_load(&moe, cfg, block) != 0) {
        return -1;
    }
    const size_t D = cfg->dim;
    const size_t E = cfg->n_experts;
    const size_t S = cfg->n_shared;
    const size_t H = cfg->hidden;
    double *xd = (double *)malloc(T * D * sizeof(double));
    double *od = (double *)malloc(T * D * sizeof(double));
    double *doutd = (double *)malloc(T * D * sizeof(double));
    double *dxd = (double *)malloc(T * D * sizeof(double));
    WuBuBallMoECache *cache = NULL;
    int rc = -1;
    if (xd == NULL || od == NULL || doutd == NULL || dxd == NULL) {
        goto cleanup;
    }
    for (size_t i = 0; i < T * D; i++) {
        xd[i] = (double)x[i];
        doutd[i] = (double)dout[i];
    }
    if (wubu_ball_moe_forward(&moe, xd, T, od, &cache) != 0) {
        goto cleanup;
    }
    if (wubu_ball_moe_backward(&moe, cache, doutd, dxd) != 0) {
        goto cleanup;
    }
    for (size_t i = 0; i < T * D; i++) {
        dx[i] = (float)dxd[i];
    }
    WuBuBallMoEFfnLayout lay;
    wubu_ball_moe_ffn_layout(cfg, &lay);
    for (size_t i = 0; i < E * D; i++) {
        grad_block[lay.proto + i] += moe.p.d_prototypes[i];
        grad_block[lay.router_w + i] += moe.p.d_router_w[i];
    }
    for (size_t i = 0; i < E; i++) {
        grad_block[lay.router_b + i] += moe.p.d_router_b[i];
    }
    for (size_t i = 0; i < E * H * D; i++) {
        grad_block[lay.w1 + i] += moe.p.d_w1[i];
    }
    for (size_t i = 0; i < E * H; i++) {
        grad_block[lay.b1 + i] += moe.p.d_b1[i];
    }
    for (size_t i = 0; i < E * D * H; i++) {
        grad_block[lay.w2 + i] += moe.p.d_w2[i];
    }
    for (size_t i = 0; i < E * D; i++) {
        grad_block[lay.b2 + i] += moe.p.d_b2[i];
    }
    if (S > 0u) {
        for (size_t i = 0; i < S * H * D; i++) {
            grad_block[lay.sh_w1 + i] += moe.p.d_shared_w1[i];
        }
        for (size_t i = 0; i < S * H; i++) {
            grad_block[lay.sh_b1 + i] += moe.p.d_shared_b1[i];
        }
        for (size_t i = 0; i < S * D * H; i++) {
            grad_block[lay.sh_w2 + i] += moe.p.d_shared_w2[i];
        }
        for (size_t i = 0; i < S * D; i++) {
            grad_block[lay.sh_b2 + i] += moe.p.d_shared_b2[i];
        }
    }
    rc = 0;
cleanup:
    if (cache != NULL) {
        wubu_ball_moe_forward_cache_free(cache);
    }
    free(xd); free(od); free(doutd); free(dxd);
    wubu_ball_moe_free(&moe);
    return rc;
}
