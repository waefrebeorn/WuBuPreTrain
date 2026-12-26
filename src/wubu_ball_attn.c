#include "wubu_ball_attn.h"
#include "wubu_kernels.h"
#include "wubu_space.h"

#if defined(__AVX512F__) || (defined(__AVX2__) && defined(__FMA__))
#define WUBU_BALL_ATTN_USE_KERNELS 1
#else
#define WUBU_BALL_ATTN_USE_KERNELS 0
#endif
#include "wubu_tiling.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#define WBA_STACK_D 64u

/* ---------------- Scalar helpers ---------------- */
static double wba_sigmoid(double x)
{
    if (x >= 0.0) {
        double e = exp(-x);
        return 1.0 / (1.0 + e);
    }
    double e = exp(x);
    return e / (1.0 + e);
}

double wubu_ball_attn_curvature(double c_min, double c_max, double alpha_c)
{
    return c_min + (c_max - c_min) * wba_sigmoid(alpha_c);
}

double wubu_ball_attn_curvature_deriv(double c_min, double c_max, double alpha_c)
{
    double s = wba_sigmoid(alpha_c);
    return (c_max - c_min) * s * (1.0 - s);
}

/* ---------------- Recurrent slot state ---------------- */
int wubu_ball_attn_slot_init(WuBuBallAttnSlotState *st, const WuBuBallAttnCfg *cfg)
{
    if (!st || !cfg || cfg->attn_window == 0u || cfg->d_model == 0u) return -1;
    memset(st, 0, sizeof(*st));
    size_t D = cfg->d_model;
    size_t W = cfg->attn_window;
    st->k_ring = (float *)calloc(W * D, sizeof(float));
    st->v_ring = (float *)calloc(W * D, sizeof(float));
    st->k_nest = (float *)calloc(D, sizeof(float));
    st->v_nest = (float *)calloc(D, sizeof(float));
    if (!st->k_ring || !st->v_ring || !st->k_nest || !st->v_nest) {
        wubu_ball_attn_slot_free(st);
        return -1;
    }
    return 0;
}

void wubu_ball_attn_slot_reset(WuBuBallAttnSlotState *st, const WuBuBallAttnCfg *cfg)
{
    if (!st || !cfg) return;
    size_t D = cfg->d_model;
    size_t W = cfg->attn_window;
    if (st->k_ring) memset(st->k_ring, 0, W * D * sizeof(float));
    if (st->v_ring) memset(st->v_ring, 0, W * D * sizeof(float));
    if (st->k_nest) memset(st->k_nest, 0, D * sizeof(float));
    if (st->v_nest) memset(st->v_nest, 0, D * sizeof(float));
    st->count = 0;
    st->nest_count = 0;
}

void wubu_ball_attn_slot_free(WuBuBallAttnSlotState *st)
{
    if (!st) return;
    free(st->k_ring);
    free(st->v_ring);
    free(st->k_nest);
    free(st->v_nest);
    memset(st, 0, sizeof(*st));
}

/* ---------------- Local rmsnorm (matches wubu_model.c) ---------------- */
static void wba_rmsnorm_fwd(const float *x, const float *w, float *y,
                            float *rrms_out, size_t T, size_t D)
{
    const float eps = 1e-5f;
#if WUBU_BALL_ATTN_USE_KERNELS
    for (size_t t = 0; t < T; t++) {
        float r = wubu_krmsnorm_f32_rrms(x + t * D, w, y + t * D, D, eps);
        if (rrms_out) rrms_out[t] = r;
    }
#else
    for (size_t t = 0; t < T; t++) {
        const float *xt = x + t * D;
        float *yt = y + t * D;
        double ss = 0.0;
        for (size_t j = 0; j < D; j++) ss += (double)xt[j] * (double)xt[j];
        float r = (float)(1.0 / sqrt(ss / (double)D + (double)eps));
        if (rrms_out) rrms_out[t] = r;
        for (size_t j = 0; j < D; j++) yt[j] = xt[j] * r * w[j];
    }
#endif
}

static void wba_rmsnorm_bwd(const float *x, const float *w, const float *rrms,
                            const float *dy, float *dx_acc, double *dw,
                            size_t T, size_t D)
{
    for (size_t t = 0; t < T; t++) {
        const float *xt = x + t * D;
        const float *dyt = dy + t * D;
        float *dxt = dx_acc + t * D;
        double r = (double)rrms[t];
        double dot = 0.0;
        for (size_t j = 0; j < D; j++) {
            double g = (double)dyt[j];
            dw[j] += g * (double)xt[j] * r;
            dot += g * (double)w[j] * (double)xt[j];
        }
        double scale = (r * r * dot) / (double)D;
        for (size_t j = 0; j < D; j++) {
            dxt[j] += (float)(r * ((double)dyt[j] * (double)w[j] - (double)xt[j] * scale));
        }
    }
}

/* ---------------- Tangent lift u -> exp_0(u / sqrt(1 + tau||u||^2)) ---------------- */
static void wba_lift_fwd(double c, double tau, const double *u, double *p, size_t d)
{
    double u2 = 0.0;
    for (size_t j = 0; j < d; j++) u2 += u[j] * u[j];
    double inv_s = 1.0 / sqrt(1.0 + tau * u2);
    double w[WBA_STACK_D] = {0};
    for (size_t j = 0; j < d; j++) w[j] = u[j] * inv_s;
    wubu_exp_map_zero(c, w, p, d);
}

static void wba_lift_bwd(double c, double tau, const double *u, const double *dp,
                         double *du_out, double *dc_acc, size_t d)
{
    double u2 = 0.0;
    for (size_t j = 0; j < d; j++) u2 += u[j] * u[j];
    double s = sqrt(1.0 + tau * u2);
    double inv_s = 1.0 / s;
    double w[WBA_STACK_D] = {0};
    double dw[WBA_STACK_D] = {0};
    for (size_t j = 0; j < d; j++) w[j] = u[j] * inv_s;
    double dc_exp = 0.0;
    wubu_exp_map_zero_bwd(c, w, dp, dw, &dc_exp, d);
    *dc_acc += dc_exp;
    double udw = 0.0;
    for (size_t j = 0; j < d; j++) udw += u[j] * dw[j];
    double inv_s3 = inv_s * inv_s * inv_s;
    for (size_t j = 0; j < d; j++) {
        du_out[j] = inv_s * dw[j] - tau * inv_s3 * udw * u[j];
    }
}

/* ---------------- Exact Klein-Poincare Einstein midpoint ---------------- */
static void wba_midpoint_fwd(double c, const double *const *pts, const double *w,
                             int n, double *out, size_t d)
{
    double mK[WBA_STACK_D];
    for (size_t j = 0; j < d; j++) mK[j] = 0.0;
    double S = 0.0;
    for (int i = 0; i < n; i++) {
        const double *p = pts[i];
        double r2 = 0.0;
        for (size_t j = 0; j < d; j++) r2 += p[j] * p[j];
        double a = 1.0 - c * r2;
        if (a < 1e-12) a = 1e-12;
        double gamma = 2.0 / a - 1.0;
        double wi = w ? w[i] : 1.0;
        S += wi * gamma;
        double scale = 2.0 * wi / a;
        for (size_t j = 0; j < d; j++) mK[j] += scale * p[j];
    }
    if (fabs(S) < 1e-15) S = 1e-15;
    double invS = 1.0 / S;
    double k2 = 0.0;
    for (size_t j = 0; j < d; j++) { mK[j] *= invS; k2 += mK[j] * mK[j]; }
    double inside = 1.0 - c * k2;
    if (inside < 1e-15) inside = 1e-15;
    double denom = 1.0 + sqrt(inside);
    for (size_t j = 0; j < d; j++) out[j] = mK[j] / denom;
}

static void wba_midpoint_bwd(double c, const double *const *pts, const double *w,
                             int n, const double *dmP, double *const *dpts,
                             double *dw, double *dc_acc, size_t d)
{
    double mK[WBA_STACK_D];
    for (size_t j = 0; j < d; j++) mK[j] = 0.0;
    double S = 0.0;
    for (int i = 0; i < n; i++) {
        const double *p = pts[i];
        double r2 = 0.0;
        for (size_t j = 0; j < d; j++) r2 += p[j] * p[j];
        double a = 1.0 - c * r2;
        if (a < 1e-12) a = 1e-12;
        double gamma = 2.0 / a - 1.0;
        double wi = w ? w[i] : 1.0;
        S += wi * gamma;
        double scale = 2.0 * wi / a;
        for (size_t j = 0; j < d; j++) mK[j] += scale * p[j];
    }
    if (fabs(S) < 1e-15) S = 1e-15;
    double invS = 1.0 / S;
    for (size_t j = 0; j < d; j++) mK[j] *= invS;

    double k2 = 0.0;
    for (size_t j = 0; j < d; j++) k2 += mK[j] * mK[j];
    double inside = 1.0 - c * k2;
    if (inside < 1e-15) inside = 1e-15;
    double rad = sqrt(inside);
    double q = 1.0 + rad;

    double gdotM = 0.0;
    for (size_t j = 0; j < d; j++) gdotM += dmP[j] * mK[j];

    double A = 1.0 / q;
    double B = c / (q * q * (rad > 1e-15 ? rad : 1e-15));
    double gK[WBA_STACK_D];
    for (size_t j = 0; j < d; j++) gK[j] = A * dmP[j] + B * gdotM * mK[j];

    *dc_acc += gdotM * k2 / (2.0 * rad * q * q);

    double hdotM = 0.0;
    for (size_t j = 0; j < d; j++) hdotM += gK[j] * mK[j];

    for (int i = 0; i < n; i++) {
        const double *p = pts[i];
        double r2 = 0.0;
        for (size_t j = 0; j < d; j++) r2 += p[j] * p[j];
        double a = 1.0 - c * r2;
        if (a < 1e-12) a = 1e-12;
        double gamma = 2.0 / a - 1.0;
        double wi = w ? w[i] : 1.0;
        double hdotv = 0.0;
        for (size_t j = 0; j < d; j++) hdotv += gK[j] * p[j];
        double diff = hdotv - hdotM;
        if (dw) {
            double t = 0.0;
            for (size_t j = 0; j < d; j++) {
                t += gK[j] * ((2.0 / a) * p[j] - gamma * mK[j]);
            }
            dw[i] += t * invS;
        }
        double vcoef = 4.0 * c * wi / (a * a);
        double acc_coef = 2.0 * wi / a;
        for (size_t j = 0; j < d; j++) {
            dpts[i][j] += invS * (acc_coef * gK[j] + vcoef * diff * p[j]);
        }
        *dc_acc += invS * (2.0 * wi * r2 / (a * a)) * diff;
    }
}

/* ---------------- Smooth squared Poincare geodesic distance score ---------------- */
static double wba_geo_score_fwd(double c, double beta, const double *q,
                                const double *k, size_t d)
{
    double diff2 = 0.0, q2 = 0.0, k2 = 0.0;
    for (size_t j = 0; j < d; j++) {
        double dj = q[j] - k[j];
        diff2 += dj * dj;
        q2 += q[j] * q[j];
        k2 += k[j] * k[j];
    }
    double d1 = 1.0 - c * q2;
    if (d1 < 1e-9) d1 = 1e-9;
    double d2 = 1.0 - c * k2;
    if (d2 < 1e-9) d2 = 1e-9;
    double delta = 2.0 * c * diff2 / (d1 * d2);
    double f;
    if (delta < 1e-6) {
        f = 2.0 * delta * (1.0 - delta / 6.0);
    } else {
        double a = acosh(1.0 + delta);
        f = a * a;
    }
    double D2 = f / c;
    return -0.5 * beta * D2 / sqrt((double)d);
}

static void wba_geo_score_bwd(double c, double beta, const double *q, const double *k,
                              size_t d, double dL_ds, double *dq, double *dk,
                              double *dc_acc, double *dbeta_acc)
{
    double diff2 = 0.0, q2 = 0.0, k2 = 0.0;
    for (size_t j = 0; j < d; j++) {
        double dj = q[j] - k[j];
        diff2 += dj * dj;
        q2 += q[j] * q[j];
        k2 += k[j] * k[j];
    }
    double d1 = 1.0 - c * q2;
    if (d1 < 1e-9) d1 = 1e-9;
    double d2 = 1.0 - c * k2;
    if (d2 < 1e-9) d2 = 1e-9;
    double delta = 2.0 * c * diff2 / (d1 * d2);
    double f, fp;
    if (delta < 1e-6) {
        f = 2.0 * delta * (1.0 - delta / 6.0);
        fp = 2.0 * (1.0 - delta / 3.0);
    } else {
        double a = acosh(1.0 + delta);
        f = a * a;
        fp = 2.0 * a / sqrt(delta * (delta + 2.0));
    }
    double D2 = f / c;
    double sqD = sqrt((double)d);
    double s_delta = -0.5 * beta * fp / (c * sqD);
    double pdelta_pc = delta / c
                     + 2.0 * c * diff2 * (q2 * d2 + k2 * d1) / ((d1 * d2) * (d1 * d2));
    double s_c = 0.5 * beta * f / (sqD * c * c);
    double s_beta = -0.5 * D2 / sqD;

    double L_delta = dL_ds * s_delta;
    *dc_acc += dL_ds * s_c + L_delta * pdelta_pc;
    *dbeta_acc += dL_ds * s_beta;

    double g = 4.0 * c / (d1 * d2);
    double cdiff_d1 = c * diff2 / d1;
    double cdiff_d2 = c * diff2 / d2;
    for (size_t j = 0; j < d; j++) {
        double qk = q[j] - k[j];
        dq[j] += L_delta * g * (qk + cdiff_d1 * q[j]);
        dk[j] += L_delta * g * (-qk + cdiff_d2 * k[j]);
    }
}

/* ---------------- Sequence cache ---------------- */
typedef struct WuBuMlaAttnCache WuBuMlaAttnCache;
static void wubu_mla_internal_cache_free(WuBuMlaAttnCache *m);

struct WuBuBallAttnCache {
    size_t T, D, H, DH, W, max_slots, nnest;
    double c;
    double alpha_c;
    double *beta;
    float  *x;
    float  *ln_w;
    float  *xn;
    float  *rrms;
    float  *Uq, *Uk, *Uv;
    double *q, *k, *v;
    double *mP;
    float  *y;
    double *knest, *vnest;
    double *p;
    float  *Uq_raw, *Uk_raw;
    float  *rrms_q, *rrms_k;
    double *th_cap;
    float  *y_raw;
    /* MLA payload (non-NULL when this cache was produced by the MLA path). */
    WuBuMlaAttnCache *mla;
};

void wubu_ball_attn_cache_free(WuBuBallAttnCache *c)
{
    if (!c) return;
    if (c->mla) {
        wubu_mla_internal_cache_free(c->mla);
        c->mla = NULL;
    }
    free(c->beta);
    free(c->x);
    free(c->ln_w);
    free(c->xn);
    free(c->rrms);
    free(c->Uq);
    free(c->Uk);
    free(c->Uv);
    free(c->q);
    free(c->k);
    free(c->v);
    free(c->mP);
    free(c->y);
    free(c->knest);
    free(c->vnest);
    free(c->p);
    free(c->Uq_raw);
    free(c->Uk_raw);
    free(c->rrms_q);
    free(c->rrms_k);
    free(c->th_cap);
    free(c->y_raw);
    free(c);
}

static WuBuTileConfig wba_tile_cfg(void)
{
    WuBuTileConfig tcfg;
    memset(&tcfg, 0, sizeof(tcfg));
    tcfg.max_scratch_bytes = 64u * 1024u;
    tcfg.order = WUBU_TILE_Z_ORDER;
    tcfg.use_register_f16 = false;
    return tcfg;
}

/* Ball-attention matmuls routed through the dispatched wubu_kernels SIMD GEMM. */
static int wba_gemm(size_t M, size_t N, size_t K,
                    const float *A, bool trans_a,
                    const float *B, bool trans_b,
                    float *C, bool accumulate,
                    const WuBuTileConfig *cfg, WuBuTileStats *stats)
{
#if WUBU_BALL_ATTN_USE_KERNELS
    (void)cfg;
    (void)stats;
    return wubu_kmatmul_f32(M, N, K, A, trans_a, B, trans_b, C, accumulate);
#else
    return wubu_tiled_gemm(M, N, K, A, trans_a, B, trans_b, C, accumulate, cfg, stats);
#endif
}

/* Build slot pointers for token t, head h. rho_pos indicates nesting active. */
static int wba_slot_map(size_t t, size_t W, int rho_pos, size_t h, size_t D, size_t DH,
                        const double *k, const double *v,
                        const double *knest, const double *vnest,
                        const double **kp, const double **vp)
{
    if (t < W) {
        for (size_t i = 0; i <= t; i++) {
            kp[i] = k + i * D + h * DH;
            vp[i] = v + i * D + h * DH;
        }
        return (int)(t + 1u);
    }
    if (rho_pos) {
        kp[0] = knest + (t - W) * D + h * DH;
        vp[0] = vnest + (t - W) * D + h * DH;
        for (size_t i = 1; i <= W; i++) {
            size_t s = t - W + i;
            kp[i] = k + s * D + h * DH;
            vp[i] = v + s * D + h * DH;
        }
        return (int)(W + 1u);
    }
    for (size_t i = 0; i < W; i++) {
        size_t s = t - W + 1u + i;
        kp[i] = k + s * D + h * DH;
        vp[i] = v + s * D + h * DH;
    }
    return (int)W;
}

/* ---------------- Sequence forward ---------------- */
/* Wave 4B: GQA KV-head mapping (W2500-0256) */
static inline size_t wba_kv_head(const WuBuBallAttnCfg *cfg, size_t h)
{
    if (cfg && cfg->kv_groups > 0u && cfg->kv_groups < cfg->n_heads &&
        (cfg->n_heads % cfg->kv_groups) == 0u) {
        size_t gsz = (size_t)(cfg->n_heads / cfg->kv_groups);
        return h / gsz;
    }
    return h;
}

/* Wave 4B: Smooth algebraic Poincare-distance eviction weight (W2500-1452).
 * Uses the exact Poincare distance invariant u = ||a - b||^2 / ((1 - c||a||^2)(1 - c||b||^2)):
 *   novelty = (2 c u) / (1 + 2 c u) in [0, 1)
 *   w_ev = 0.5 + novelty in [0.5, 1.5), w_nest = rho.
 * Completely smooth at a == b (no acosh singularity) for exact analytical BPTT! */
static double wba_hyp_evict_w_fwd(double c, const double *a, const double *b, size_t d)
{
    double diff2 = 0.0, na2 = 0.0, nb2 = 0.0;
    for (size_t j = 0; j < d; j++) {
        double dj = a[j] - b[j];
        diff2 += dj * dj;
        na2 += a[j] * a[j];
        nb2 += b[j] * b[j];
    }
    double da = 1.0 - c * na2; if (da < 1e-7) da = 1e-7;
    double db = 1.0 - c * nb2; if (db < 1e-7) db = 1e-7;
    double z = (2.0 * c * diff2) / (da * db);
    return 0.5 + z / (1.0 + z);
}

static void wba_hyp_evict_w_bwd(double c, const double *a, const double *b, size_t d,
                                double d_wev, double *da_acc, double *db_acc, double *dc_acc)
{
    double diff2 = 0.0, na2 = 0.0, nb2 = 0.0;
    for (size_t j = 0; j < d; j++) {
        double dj = a[j] - b[j];
        diff2 += dj * dj;
        na2 += a[j] * a[j];
        nb2 += b[j] * b[j];
    }
    double da = 1.0 - c * na2; if (da < 1e-7) da = 1e-7;
    double db = 1.0 - c * nb2; if (db < 1e-7) db = 1e-7;
    double denom = da * db;
    double z = (2.0 * c * diff2) / denom;
    double opz = 1.0 + z;
    double dz = d_wev / (opz * opz);
    double inv_denom = 1.0 / denom;
    double c2_inv = (2.0 * c) * inv_denom;
    double z_da = z / da;
    double z_db = z / db;
    for (size_t j = 0; j < d; j++) {
        double dj = a[j] - b[j];
        da_acc[j] += dz * (2.0 * c2_inv * dj + z_da * 2.0 * c * a[j]);
        db_acc[j] += dz * (-2.0 * c2_inv * dj + z_db * 2.0 * c * b[j]);
    }
    if (dc_acc) {
        *dc_acc += dz * (2.0 * diff2 * inv_denom + z_da * na2 + z_db * nb2);
    }
}

int wubu_ball_attn_forward(const WuBuBallAttnCfg *cfg,
                           const float *x, const float *ln_w,
                           const float *w_q, const float *w_k,
                           const float *w_v, const float *w_o,
                           const float *alpha_c, const float *log_beta,
                           size_t T, float *out, double *out_max_bn2,
                           WuBuBallAttnCache **out_cache)
{
    if (!cfg || !x || !ln_w || !w_q || !w_k || !w_v || !w_o ||
        !alpha_c || !log_beta || !out || T == 0u || cfg->attn_window == 0u) {
        return -1;
    }
    const size_t D  = cfg->d_model;
    const size_t H  = cfg->n_heads;
    const size_t DH = cfg->d_head;
    const size_t W  = cfg->attn_window;
    if (D == 0u || H == 0u || DH == 0u || DH > WBA_STACK_D ||
        H > WUBU_BALL_ATTN_MAX_HEADS) {
        return -1;
    }
    const bool euc = (cfg->euclidean_mode != 0);
    const double c = wubu_ball_attn_curvature(cfg->c_min, cfg->c_max, (double)*alpha_c);
    const double tau = cfg->tangent_beta;
    const double rho = cfg->nest_decay;

    WuBuBallAttnCache *cache = (WuBuBallAttnCache *)calloc(1, sizeof(*cache));
    if (!cache) return -1;
    cache->T = T; cache->D = D; cache->H = H; cache->DH = DH;
    cache->W = W; cache->max_slots = W + 1u;
    cache->nnest = (T > W) ? (T - W) : 0u;
    cache->c = c;
    cache->alpha_c = (double)*alpha_c;

    size_t TD = T * D;
    cache->beta  = (double *)malloc(H * sizeof(double));
    cache->x     = (float *)malloc(TD * sizeof(float));
    cache->ln_w  = (float *)malloc(D * sizeof(float));
    cache->xn    = (float *)malloc(TD * sizeof(float));
    cache->rrms  = (float *)malloc(T * sizeof(float));
    cache->Uq    = (float *)malloc(TD * sizeof(float));
    cache->Uk    = (float *)malloc(TD * sizeof(float));
    cache->Uv    = (float *)malloc(TD * sizeof(float));
    cache->q     = (double *)malloc(TD * sizeof(double));
    cache->k     = (double *)malloc(TD * sizeof(double));
    cache->v     = (double *)malloc(TD * sizeof(double));
    cache->mP    = (double *)malloc(TD * sizeof(double));
    cache->y     = (float *)malloc(TD * sizeof(float));
    cache->knest = cache->nnest ? (double *)malloc(cache->nnest * D * sizeof(double)) : NULL;
    cache->vnest = cache->nnest ? (double *)malloc(cache->nnest * D * sizeof(double)) : NULL;
    cache->p     = (double *)malloc(T * H * cache->max_slots * sizeof(double));
    if (cfg->qk_norm) {
        cache->Uq_raw = (float *)malloc(TD * sizeof(float));
        cache->Uk_raw = (float *)malloc(TD * sizeof(float));
        cache->rrms_q = (float *)malloc(T * H * sizeof(float));
        cache->rrms_k = (float *)malloc(T * H * sizeof(float));
    }
    if (cfg->score_softcap > 0.0) {
        cache->th_cap = (double *)calloc(T * H * cache->max_slots, sizeof(double));
    }

    const double **kp = (const double **)malloc(cache->max_slots * sizeof(*kp));
    const double **vp = (const double **)malloc(cache->max_slots * sizeof(*vp));
    double *scores = (double *)malloc(cache->max_slots * sizeof(double));
    double *pw = (double *)malloc(cache->max_slots * sizeof(double));

    int rc = 0;
    if (!cache->beta || !cache->x || !cache->ln_w || !cache->xn || !cache->rrms ||
        !cache->Uq || !cache->Uk || !cache->Uv || !cache->q || !cache->k ||
        !cache->v || !cache->mP || !cache->y || !cache->p ||
        (cfg->qk_norm && (!cache->Uq_raw || !cache->Uk_raw || !cache->rrms_q || !cache->rrms_k)) ||
        (cfg->score_softcap > 0.0 && !cache->th_cap) ||
        (cache->nnest && (!cache->knest || !cache->vnest)) ||
        !kp || !vp || !scores || !pw) {
        rc = -1;
        goto cleanup;
    }

    memcpy(cache->x, x, TD * sizeof(float));
    memcpy(cache->ln_w, ln_w, D * sizeof(float));
    for (size_t h = 0; h < H; h++) cache->beta[h] = exp((double)log_beta[h]);

    wba_rmsnorm_fwd(x, ln_w, cache->xn, cache->rrms, T, D);

    WuBuTileConfig tcfg = wba_tile_cfg();
    if (wba_gemm(T, D, D, cache->xn, false, w_q, true, cache->Uq, false, &tcfg, NULL) != 0 ||
        wba_gemm(T, D, D, cache->xn, false, w_k, true, cache->Uk, false, &tcfg, NULL) != 0 ||
        wba_gemm(T, D, D, cache->xn, false, w_v, true, cache->Uv, false, &tcfg, NULL) != 0) {
        rc = -1;
        goto cleanup;
    }
    if (cfg->qk_norm) {
        memcpy(cache->Uq_raw, cache->Uq, TD * sizeof(float));
        memcpy(cache->Uk_raw, cache->Uk, TD * sizeof(float));
        for (size_t t = 0; t < T; t++) {
            for (size_t h = 0; h < H; h++) {
                size_t base = t * D + h * DH;
                double s_h = cfg->qk_scale ? (double)cfg->qk_scale[h] : 1.0;
                double ssq = 0.0, ssk = 0.0;
                for (size_t j = 0; j < DH; j++) {
                    double qv = (double)cache->Uq_raw[base + j];
                    double kv = (double)cache->Uk_raw[base + j];
                    ssq += qv * qv;
                    ssk += kv * kv;
                }
                double rq = 1.0 / sqrt(ssq / (double)DH + 1e-5);
                double rk = 1.0 / sqrt(ssk / (double)DH + 1e-5);
                cache->rrms_q[t * H + h] = (float)rq;
                cache->rrms_k[t * H + h] = (float)rk;
                for (size_t j = 0; j < DH; j++) {
                    cache->Uq[base + j] = (float)((double)cache->Uq_raw[base + j] * rq * s_h);
                    cache->Uk[base + j] = (float)((double)cache->Uk_raw[base + j] * rk * s_h);
                }
            }
        }
    }

    double max_bn2 = 0.0;
    double uq[WBA_STACK_D], uk[WBA_STACK_D], uv[WBA_STACK_D];

    for (size_t t = 0; t < T; t++) {
        for (size_t h = 0; h < H; h++) {
            size_t base = t * D + h * DH;
            if (euc) {
                for (size_t j = 0; j < DH; j++) {
                    cache->q[base + j] = (double)cache->Uq[base + j];
                    cache->k[base + j] = (double)cache->Uk[base + j];
                    cache->v[base + j] = (double)cache->Uv[base + j];
                }
            } else {
                for (size_t j = 0; j < DH; j++) {
                    uq[j] = (double)cache->Uq[base + j];
                    uk[j] = (double)cache->Uk[base + j];
                    uv[j] = (double)cache->Uv[base + j];
                }
                wba_lift_fwd(c, tau, uq, cache->q + base, DH);
                wba_lift_fwd(c, tau, uk, cache->k + base, DH);
                wba_lift_fwd(c, tau, uv, cache->v + base, DH);
                double qn2 = 0.0, kn2 = 0.0, vn2 = 0.0;
                for (size_t j = 0; j < DH; j++) {
                    double qv = cache->q[base + j];
                    double kv = cache->k[base + j];
                    double vv = cache->v[base + j];
                    qn2 += qv * qv;
                    kn2 += kv * kv;
                    vn2 += vv * vv;
                }
                if (c * qn2 > max_bn2) max_bn2 = c * qn2;
                if (c * kn2 > max_bn2) max_bn2 = c * kn2;
                if (c * vn2 > max_bn2) max_bn2 = c * vn2;
            }
        }
    }

    if (!euc && rho > 0.0 && cache->nnest > 0u) {
        double w2[2] = { rho, 1.0 };
        for (size_t e = 0; e < cache->nnest; e++) {
            for (size_t h = 0; h < H; h++) {
                size_t ebase = e * D + h * DH;
                size_t nebase = e * D + h * DH;
                if (e == 0u) {
                    memcpy(cache->knest + nebase, cache->k + ebase, DH * sizeof(double));
                    memcpy(cache->vnest + nebase, cache->v + ebase, DH * sizeof(double));
                } else {
                    const double *kpts[2] = {
                        cache->knest + (e - 1u) * D + h * DH,
                        cache->k + ebase
                    };
                    const double *vpts[2] = {
                        cache->vnest + (e - 1u) * D + h * DH,
                        cache->v + ebase
                    };
                    double w2_eff[2] = { w2[0], cfg->hyp_evict ? wba_hyp_evict_w_fwd(c, kpts[0], kpts[1], DH) : w2[1] };
                    wba_midpoint_fwd(c, kpts, w2_eff, 2, cache->knest + nebase, DH);
                    wba_midpoint_fwd(c, vpts, w2_eff, 2, cache->vnest + nebase, DH);
                }
                double knn2 = 0.0, vnn2 = 0.0;
                for (size_t j = 0; j < DH; j++) {
                    double kn = cache->knest[nebase + j];
                    double vn = cache->vnest[nebase + j];
                    knn2 += kn * kn;
                    vnn2 += vn * vn;
                }
                if (c * knn2 > max_bn2) max_bn2 = c * knn2;
                if (c * vnn2 > max_bn2) max_bn2 = c * vnn2;
            }
        }
    }

    const double inv_sqD = 1.0 / sqrt((double)DH);

    for (size_t t = 0; t < T; t++) {
        for (size_t h = 0; h < H; h++) {
            int nslots;
            size_t kh = wba_kv_head(cfg, h);
            if (euc || rho <= 0.0) {
                nslots = wba_slot_map(t, W, 0, kh, D, DH,
                                      cache->k, cache->v, NULL, NULL, kp, vp);
            } else {
                nslots = wba_slot_map(t, W, 1, kh, D, DH,
                                      cache->k, cache->v, cache->knest, cache->vnest, kp, vp);
            }
            const double *qt = cache->q + t * D + h * DH;
            double *pstore = cache->p + (t * H + h) * cache->max_slots;

            if (euc) {
                for (int i = 0; i < nslots; i++) {
                    double dot = 0.0;
                    for (size_t j = 0; j < DH; j++) dot += qt[j] * kp[i][j];
                    double sc = cache->beta[h] * dot * inv_sqD;
                    if (cfg->score_softcap > 0.0) {
                        double th = tanh(sc / cfg->score_softcap);
                        cache->th_cap[(t * H + h) * cache->max_slots + (size_t)i] = th;
                        sc = cfg->score_softcap * th;
                    }
                    scores[i] = sc;
                }
                double mx = -1e30;
                for (int i = 0; i < nslots; i++) if (scores[i] > mx) mx = scores[i];
                double sum = 0.0;
                for (int i = 0; i < nslots; i++) { pw[i] = exp(scores[i] - mx); sum += pw[i]; }
                for (int i = 0; i < nslots; i++) { pw[i] /= sum; pstore[i] = pw[i]; }
                float *yt = cache->y + t * D + h * DH;
                for (size_t j = 0; j < DH; j++) yt[j] = 0.0f;
                for (int i = 0; i < nslots; i++) {
                    for (size_t j = 0; j < DH; j++) yt[j] += (float)(pw[i] * vp[i][j]);
                }
            } else {
                for (int i = 0; i < nslots; i++) {
                    double sc = wba_geo_score_fwd(c, cache->beta[h], qt, kp[i], DH);
                    if (cfg->score_softcap > 0.0) {
                        double th = tanh(sc / cfg->score_softcap);
                        cache->th_cap[(t * H + h) * cache->max_slots + (size_t)i] = th;
                        sc = cfg->score_softcap * th;
                    }
                    scores[i] = sc;
                }
                double mx = -1e30;
                for (int i = 0; i < nslots; i++) if (scores[i] > mx) mx = scores[i];
                double sum = 0.0;
                for (int i = 0; i < nslots; i++) { pw[i] = exp(scores[i] - mx); sum += pw[i]; }
                for (int i = 0; i < nslots; i++) { pw[i] /= sum; pstore[i] = pw[i]; }

                double mP_t[WBA_STACK_D];
                wba_midpoint_fwd(c, vp, pw, nslots, mP_t, DH);
                double mn2 = 0.0;
                for (size_t j = 0; j < DH; j++) {
                    cache->mP[t * D + h * DH + j] = mP_t[j];
                    mn2 += mP_t[j] * mP_t[j];
                }
                if (c * mn2 > max_bn2) max_bn2 = c * mn2;
                double yh[WBA_STACK_D];
                wubu_log_map_zero(c, mP_t, yh, DH);
                for (size_t j = 0; j < DH; j++) cache->y[t * D + h * DH + j] = (float)yh[j];
            }
        }
    }

    /* Differential Transformer paired-head subtraction (W2500-0334) */
    if (cfg->attn_diff && (H % 2u) == 0u) {
        cache->y_raw = (float *)malloc(T * D * sizeof(float));
        if (!cache->y_raw) { rc = -1; goto cleanup; }
        memcpy(cache->y_raw, cache->y, T * D * sizeof(float));
        for (size_t g = 0; g < H / 2u; g++) {
            double raw = cfg->diff_lambda ? (double)cfg->diff_lambda[g] : -1.4;
            double lam = 1.0 / (1.0 + exp(-raw));
            for (size_t t = 0; t < T; t++) {
                size_t b1 = t * D + (2u * g) * DH;
                size_t b2 = t * D + (2u * g + 1u) * DH;
                for (size_t j = 0; j < DH; j++) {
                    double y1 = (double)cache->y_raw[b1 + j];
                    double y2 = (double)cache->y_raw[b2 + j];
                    cache->y[b1 + j] = (float)(y1 - lam * y2);
                    cache->y[b2 + j] = (float)(y2 - lam * y1);
                }
            }
        }
    }

        if (wba_gemm(T, D, D, cache->y, false, w_o, true, out, false, &tcfg, NULL) != 0) {
        rc = -1;
        goto cleanup;
    }
    if (cfg->mix_scale > 0.0) {
        float ms = (float)cfg->mix_scale;
        for (size_t i = 0; i < TD; i++) out[i] *= ms;
    }

    if (out_max_bn2) *out_max_bn2 = max_bn2;

cleanup:
    free(kp);
    free(vp);
    free(scores);
    free(pw);
    if (rc == 0 && out_cache) {
        *out_cache = cache;
    } else {
        wubu_ball_attn_cache_free(cache);
    }
    return rc;
}

/* ---------------- Sequence backward ---------------- */
void wubu_ball_attn_backward(const WuBuBallAttnCfg *cfg,
                             const WuBuBallAttnCache *cache,
                             const float *d_out, size_t T,
                             float *dx_acc,
                             const float *w_q, const float *w_k,
                             const float *w_v, const float *w_o,
                             double *d_ln_w,
                             double *d_w_q, double *d_w_k,
                             double *d_w_v, double *d_w_o,
                             double *d_alpha_c, double *d_log_beta)
{
    if (!cfg || !cache || !d_out || !cache->x || T == 0u) return;
    const size_t D  = cache->D;
    const size_t H  = cache->H;
    const size_t DH = cache->DH;
    const size_t W  = cache->W;
    const size_t max_slots = cache->max_slots;
    const bool euc = (cfg->euclidean_mode != 0);
    const double c = cache->c;
    const double tau = cfg->tangent_beta;
    const double rho = cfg->nest_decay;
    const size_t nnest = cache->nnest;
    const size_t TD = T * D;
    const double inv_sqD = 1.0 / sqrt((double)DH);

    float *dy     = (float *)malloc(TD * sizeof(float));
    float *dw_tmp = (float *)malloc(D * D * sizeof(float));
    float *dUqF   = (float *)calloc(TD, sizeof(float));
    float *dUkF   = (float *)calloc(TD, sizeof(float));
    float *dUvF   = (float *)calloc(TD, sizeof(float));
    float *dxn    = (float *)calloc(TD, sizeof(float));
    double *dq    = (double *)calloc(TD, sizeof(double));
    double *dk    = (double *)calloc(TD, sizeof(double));
    double *dv    = (double *)calloc(TD, sizeof(double));
    double *dkN   = (double *)calloc(nnest ? nnest * D : 1u, sizeof(double));
    double *dvN   = (double *)calloc(nnest ? nnest * D : 1u, sizeof(double));
    double *dbeta = (double *)calloc(H, sizeof(double));

    const double **kp = (const double **)malloc(max_slots * sizeof(*kp));
    const double **vp = (const double **)malloc(max_slots * sizeof(*vp));
    double **dkp = (double **)malloc(max_slots * sizeof(*dkp));
    double **dvp = (double **)malloc(max_slots * sizeof(*dvp));
    double *dp = (double *)malloc(max_slots * sizeof(double));
    double *pw = (double *)malloc(max_slots * sizeof(double));

    if (!dy || !dw_tmp || !dUqF || !dUkF || !dUvF || !dxn || !dq || !dk || !dv ||
        !dkN || !dvN || !dbeta || !kp || !vp || !dkp || !dvp || !dp || !pw) {
        goto cleanup;
    }

    WuBuTileConfig tcfg = wba_tile_cfg();
    double d_c = 0.0;

    /* out projection: out = mix_scale * (y * W_o^T) */
    float *d_out_eff_buf = NULL;
    const float *d_out_use = d_out;
    if (cfg->mix_scale > 0.0) {
        d_out_eff_buf = (float *)malloc(TD * sizeof(float));
        if (d_out_eff_buf) {
            if (cfg->d_mix_scale) {
                if (wba_gemm(T, D, D, cache->y, false, w_o, true, d_out_eff_buf, false, &tcfg, NULL) == 0) {
                    double dm = 0.0;
                    for (size_t i = 0; i < TD; i++) dm += (double)d_out[i] * (double)d_out_eff_buf[i];
                    *cfg->d_mix_scale += dm;
                }
            }
            float ms = (float)cfg->mix_scale;
            for (size_t i = 0; i < TD; i++) d_out_eff_buf[i] = d_out[i] * ms;
            d_out_use = d_out_eff_buf;
        }
    }
    if (wba_gemm(T, D, D, d_out_use, false, w_o,
                        false, dy, false, &tcfg, NULL) != 0) { free(d_out_eff_buf); goto cleanup; }
    if (wba_gemm(D, D, T, d_out_use, true, cache->y, false, dw_tmp, false, &tcfg, NULL) != 0) { free(d_out_eff_buf); goto cleanup; }
    free(d_out_eff_buf);
    for (size_t i = 0; i < D * D; i++) d_w_o[i] += (double)dw_tmp[i];

    /* Differential Transformer paired-head subtraction backward (W2500-0334) */
    if (cfg->attn_diff && (H % 2u) == 0u && cache->y_raw) {
        for (size_t g = 0; g < H / 2u; g++) {
            double raw = cfg->diff_lambda ? (double)cfg->diff_lambda[g] : -1.4;
            double lam = 1.0 / (1.0 + exp(-raw));
            double d_lam = 0.0;
            for (size_t t = 0; t < T; t++) {
                size_t b1 = t * D + (2u * g) * DH;
                size_t b2 = t * D + (2u * g + 1u) * DH;
                for (size_t j = 0; j < DH; j++) {
                    double dy1 = (double)dy[b1 + j];
                    double dy2 = (double)dy[b2 + j];
                    double y1 = (double)cache->y_raw[b1 + j];
                    double y2 = (double)cache->y_raw[b2 + j];
                    d_lam += -dy1 * y2 - dy2 * y1;
                    dy[b1 + j] = (float)(dy1 - lam * dy2);
                    dy[b2 + j] = (float)(dy2 - lam * dy1);
                }
            }
            if (cfg->d_diff_lambda) {
                cfg->d_diff_lambda[g] += d_lam * lam * (1.0 - lam);
            }
        }
    }

    for (size_t t = 0; t < T; t++) {
        for (size_t h = 0; h < H; h++) {
            int nslots;
            int rho_pos = (!euc && rho > 0.0) ? 1 : 0;
            size_t kh = wba_kv_head(cfg, h);
            nslots = wba_slot_map(t, W, rho_pos, kh, D, DH,
                                  cache->k, cache->v, cache->knest, cache->vnest, kp, vp);
            for (int i = 0; i < nslots; i++) {
                if (t < W) {
                    size_t s = (size_t)i;
                    dkp[i] = dk + s * D + kh * DH;
                    dvp[i] = dv + s * D + kh * DH;
                } else if (rho_pos) {
                    if (i == 0) {
                        dkp[i] = dkN + (t - W) * D + kh * DH;
                        dvp[i] = dvN + (t - W) * D + kh * DH;
                    } else {
                        size_t s = t - W + (size_t)i;
                        dkp[i] = dk + s * D + kh * DH;
                        dvp[i] = dv + s * D + kh * DH;
                    }
                } else {
                    size_t s = t - W + 1u + (size_t)i;
                    dkp[i] = dk + s * D + kh * DH;
                    dvp[i] = dv + s * D + kh * DH;
                }
            }

            const double *qt = cache->q + t * D + h * DH;
            const double *pstore = cache->p + (t * H + h) * max_slots;
            for (int i = 0; i < nslots; i++) pw[i] = pstore[i];

            double dyt[WBA_STACK_D];
            for (size_t j = 0; j < DH; j++) dyt[j] = (double)dy[t * D + h * DH + j];

            double *dqt = dq + t * D + h * DH;

            if (euc) {
                for (int i = 0; i < nslots; i++) {
                    double dot = 0.0;
                    for (size_t j = 0; j < DH; j++) dot += dyt[j] * vp[i][j];
                    dp[i] = dot;
                }
                for (int i = 0; i < nslots; i++) {
                    for (size_t j = 0; j < DH; j++) dvp[i][j] += pw[i] * dyt[j];
                }
                double sum_pdp = 0.0;
                for (int i = 0; i < nslots; i++) sum_pdp += pw[i] * dp[i];
                for (int i = 0; i < nslots; i++) {
                    double ds = pw[i] * (dp[i] - sum_pdp);
                    if (cfg->score_softcap > 0.0) {
                        double th = cache->th_cap[(t * H + h) * max_slots + (size_t)i];
                        ds *= (1.0 - th * th);
                    }
                    double qk = 0.0;
                    for (size_t j = 0; j < DH; j++) qk += qt[j] * kp[i][j];
                    dbeta[h] += ds * qk * inv_sqD;
                    double coef = ds * cache->beta[h] * inv_sqD;
                    for (size_t j = 0; j < DH; j++) {
                        dqt[j] += coef * kp[i][j];
                        dkp[i][j] += coef * qt[j];
                    }
                }
            } else {
                double mP_t[WBA_STACK_D], dmP[WBA_STACK_D];
                for (size_t j = 0; j < DH; j++) mP_t[j] = cache->mP[t * D + h * DH + j];
                double dc_log = 0.0;
                wubu_log_map_zero_bwd(c, mP_t, dyt, dmP, &dc_log, DH);
                d_c += dc_log;
                for (int i = 0; i < nslots; i++) dp[i] = 0.0;
                wba_midpoint_bwd(c, vp, pw, nslots, dmP, dvp, dp, &d_c, DH);

                double sum_pdp = 0.0;
                for (int i = 0; i < nslots; i++) sum_pdp += pw[i] * dp[i];
                for (int i = 0; i < nslots; i++) {
                    double ds = pw[i] * (dp[i] - sum_pdp);
                    if (cfg->score_softcap > 0.0) {
                        double th = cache->th_cap[(t * H + h) * max_slots + (size_t)i];
                        ds *= (1.0 - th * th);
                    }
                    double dbeta_h = 0.0;
                    wba_geo_score_bwd(c, cache->beta[h], qt, kp[i], DH, ds,
                                      dqt, dkp[i], &d_c, &dbeta_h);
                    dbeta[h] += dbeta_h;
                }
            }
        }
    }

    /* Nest recurrence BPTT (t = T-1 .. W) */
    if (!euc && rho > 0.0 && nnest > 0u) {
        double w2[2] = { rho, 1.0 };
        for (size_t ee = nnest; ee-- > 0u; ) {
            for (size_t h = 0; h < H; h++) {
                double *dkn = dkN + ee * D + h * DH;
                double *dvn = dvN + ee * D + h * DH;
                if (ee == 0u) {
                    for (size_t j = 0; j < DH; j++) {
                        dk[h * DH + j] += dkn[j];
                        dv[h * DH + j] += dvn[j];
                    }
                } else {
                    const double *kpts[2] = {
                        cache->knest + (ee - 1u) * D + h * DH,
                        cache->k + ee * D + h * DH
                    };
                    const double *vpts[2] = {
                        cache->vnest + (ee - 1u) * D + h * DH,
                        cache->v + ee * D + h * DH
                    };
                    double *kdst[2] = {
                        dkN + (ee - 1u) * D + h * DH,
                        dk + ee * D + h * DH
                    };
                    double *vdst[2] = {
                        dvN + (ee - 1u) * D + h * DH,
                        dv + ee * D + h * DH
                    };
                    double w2_eff[2] = { w2[0], cfg->hyp_evict ? wba_hyp_evict_w_fwd(c, kpts[0], kpts[1], DH) : w2[1] };
                    double dw_k[2] = { 0.0, 0.0 }, dw_v[2] = { 0.0, 0.0 };
                    wba_midpoint_bwd(c, kpts, w2_eff, 2, dkn, kdst, dw_k, &d_c, DH);
                    wba_midpoint_bwd(c, vpts, w2_eff, 2, dvn, vdst, dw_v, &d_c, DH);
                    if (cfg->hyp_evict) {
                        wba_hyp_evict_w_bwd(c, kpts[0], kpts[1], DH, dw_k[1] + dw_v[1], kdst[0], kdst[1], &d_c);
                    }
                }
            }
        }
    }

    /* Tangent-lift backward (or identity in Euclidean mode) */
    for (size_t t = 0; t < T; t++) {
        for (size_t h = 0; h < H; h++) {
            size_t base = t * D + h * DH;
            if (euc) {
                for (size_t j = 0; j < DH; j++) {
                    dUqF[base + j] = (float)dq[base + j];
                    dUkF[base + j] = (float)dk[base + j];
                    dUvF[base + j] = (float)dv[base + j];
                }
            } else {
                double u[WBA_STACK_D], du[WBA_STACK_D];
                for (size_t j = 0; j < DH; j++) u[j] = (double)cache->Uq[base + j];
                wba_lift_bwd(c, tau, u, dq + base, du, &d_c, DH);
                for (size_t j = 0; j < DH; j++) dUqF[base + j] = (float)du[j];

                for (size_t j = 0; j < DH; j++) u[j] = (double)cache->Uk[base + j];
                wba_lift_bwd(c, tau, u, dk + base, du, &d_c, DH);
                for (size_t j = 0; j < DH; j++) dUkF[base + j] = (float)du[j];

                for (size_t j = 0; j < DH; j++) u[j] = (double)cache->Uv[base + j];
                wba_lift_bwd(c, tau, u, dv + base, du, &d_c, DH);
                for (size_t j = 0; j < DH; j++) dUvF[base + j] = (float)du[j];
            }
        }
    }

    /* QK-Norm backward */
    if (cfg->qk_norm) {
        for (size_t t = 0; t < T; t++) {
            for (size_t h = 0; h < H; h++) {
                size_t base = t * D + h * DH;
                double s_h = cfg->qk_scale ? (double)cfg->qk_scale[h] : 1.0;
                double rq = (double)cache->rrms_q[t * H + h];
                double rk = (double)cache->rrms_k[t * H + h];
                double dot_q = 0.0, dot_k = 0.0, ds_h = 0.0;
                for (size_t j = 0; j < DH; j++) {
                    double gq = (double)dUqF[base + j];
                    double gk = (double)dUkF[base + j];
                    double uq_r = (double)cache->Uq_raw[base + j];
                    double uk_r = (double)cache->Uk_raw[base + j];
                    ds_h += gq * uq_r * rq + gk * uk_r * rk;
                    dot_q += gq * s_h * uq_r;
                    dot_k += gk * s_h * uk_r;
                }
                if (cfg->d_qk_scale) cfg->d_qk_scale[h] += ds_h;
                double scale_q = (rq * rq * dot_q) / (double)DH;
                double scale_k = (rk * rk * dot_k) / (double)DH;
                for (size_t j = 0; j < DH; j++) {
                    double gq = (double)dUqF[base + j];
                    double gk = (double)dUkF[base + j];
                    double uq_r = (double)cache->Uq_raw[base + j];
                    double uk_r = (double)cache->Uk_raw[base + j];
                    dUqF[base + j] = (float)(rq * (gq * s_h - uq_r * scale_q));
                    dUkF[base + j] = (float)(rk * (gk * s_h - uk_r * scale_k));
                }
            }
        }
    }

    /* Projection backward */
    if (wba_gemm(D, D, T, dUqF, true, cache->xn, false, dw_tmp, false, &tcfg, NULL) != 0) goto cleanup;
    for (size_t i = 0; i < D * D; i++) d_w_q[i] += (double)dw_tmp[i];
    if (wba_gemm(D, D, T, dUkF, true, cache->xn, false, dw_tmp, false, &tcfg, NULL) != 0) goto cleanup;
    for (size_t i = 0; i < D * D; i++) d_w_k[i] += (double)dw_tmp[i];
    if (wba_gemm(D, D, T, dUvF, true, cache->xn, false, dw_tmp, false, &tcfg, NULL) != 0) goto cleanup;
    for (size_t i = 0; i < D * D; i++) d_w_v[i] += (double)dw_tmp[i];

    if (wba_gemm(T, D, D, dUqF, false, w_q, false, dxn, false, &tcfg, NULL) != 0) goto cleanup;
    if (wba_gemm(T, D, D, dUkF, false, w_k, false, dxn, true, &tcfg, NULL) != 0) goto cleanup;
    if (wba_gemm(T, D, D, dUvF, false, w_v, false, dxn, true, &tcfg, NULL) != 0) goto cleanup;

    /* ln_attn rmsnorm backward (accumulates into dx_acc) */
    wba_rmsnorm_bwd(cache->x, cache->ln_w, cache->rrms, dxn, dx_acc, d_ln_w, T, D);

    if (d_alpha_c) {
        *d_alpha_c += d_c * wubu_ball_attn_curvature_deriv(cfg->c_min, cfg->c_max,
                                                            cache->alpha_c);
    }
    if (d_log_beta) {
        for (size_t h = 0; h < H; h++) {
            d_log_beta[h] += dbeta[h] * cache->beta[h];
        }
    }

cleanup:
    free(dy);
    free(dw_tmp);
    free(dUqF);
    free(dUkF);
    free(dUvF);
    free(dxn);
    free(dq);
    free(dk);
    free(dv);
    free(dkN);
    free(dvN);
    free(dbeta);
    free(kp);
    free(vp);
    free(dkp);
    free(dvp);
    free(dp);
    free(pw);
}

/* ---------------- Recurrent single-token step ---------------- */
static void wba_matvec(const float *W, const float *x, float *y, size_t rows, size_t cols)
{
#if WUBU_BALL_ATTN_USE_KERNELS
    wubu_kmatmul_f32(1u, rows, cols, x, false, W, true, y, false);
#else
    for (size_t r = 0; r < rows; r++) {
        const float *wr = W + r * cols;
        double acc = 0.0;
        for (size_t c = 0; c < cols; c++) acc += (double)wr[c] * (double)x[c];
        y[r] = (float)acc;
    }
#endif
}

int wubu_ball_attn_step(const WuBuBallAttnCfg *cfg,
                        WuBuBallAttnSlotState *st,
                        const float *x, const float *ln_w,
                        const float *w_q, const float *w_k,
                        const float *w_v, const float *w_o,
                        const float *alpha_c, const float *log_beta,
                        float *out, double *out_max_bn2)
{
    if (!cfg || !st || !x || !ln_w || !w_q || !w_k || !w_v || !w_o ||
        !alpha_c || !log_beta || !out || cfg->attn_window == 0u) {
        return -1;
    }
    const size_t D  = cfg->d_model;
    const size_t H  = cfg->n_heads;
    const size_t DH = cfg->d_head;
    const size_t W  = cfg->attn_window;
    if (DH == 0u || DH > WBA_STACK_D || H > WUBU_BALL_ATTN_MAX_HEADS) return -1;
    const bool euc = (cfg->euclidean_mode != 0);
    const double c = wubu_ball_attn_curvature(cfg->c_min, cfg->c_max, (double)*alpha_c);
    const double tau = cfg->tangent_beta;
    const double rho = cfg->nest_decay;

    float *xn   = (float *)malloc(D * sizeof(float));
    float *uq   = (float *)malloc(D * sizeof(float));
    float *uk   = (float *)malloc(D * sizeof(float));
    float *uv   = (float *)malloc(D * sizeof(float));
    double *qh  = (double *)malloc(D * sizeof(double));
    double *kh  = (double *)malloc(D * sizeof(double));
    double *vh  = (double *)malloc(D * sizeof(double));
    double *yh  = (double *)malloc(D * sizeof(double));
    const double **kp = (const double **)malloc((W + 1u) * sizeof(*kp));
    const double **vp = (const double **)malloc((W + 1u) * sizeof(*vp));
    double *slotK = (double *)malloc((W + 1u) * D * sizeof(double));
    double *slotV = (double *)malloc((W + 1u) * D * sizeof(double));
    double *scores = (double *)malloc((W + 1u) * sizeof(double));
    double *pw = (double *)malloc((W + 1u) * sizeof(double));

    int rc = 0;
    if (!xn || !uq || !uk || !uv || !qh || !kh || !vh || !yh || !kp || !vp ||
        !slotK || !slotV || !scores || !pw) {
        rc = -1;
        goto cleanup;
    }

    float rrms = 0.0f;
    wba_rmsnorm_fwd(x, ln_w, xn, &rrms, 1u, D);
    (void)rrms;
    wba_matvec(w_q, xn, uq, D, D);
    wba_matvec(w_k, xn, uk, D, D);
    wba_matvec(w_v, xn, uv, D, D);
    if (cfg->qk_norm) {
        for (size_t h = 0; h < H; h++) {
            size_t base = h * DH;
            double s_h = cfg->qk_scale ? (double)cfg->qk_scale[h] : 1.0;
            double ssq = 0.0, ssk = 0.0;
            for (size_t j = 0; j < DH; j++) {
                double qv = (double)uq[base + j];
                double kv = (double)uk[base + j];
                ssq += qv * qv;
                ssk += kv * kv;
            }
            double rq = 1.0 / sqrt(ssq / (double)DH + 1e-5);
            double rk = 1.0 / sqrt(ssk / (double)DH + 1e-5);
            for (size_t j = 0; j < DH; j++) {
                uq[base + j] = (float)((double)uq[base + j] * rq * s_h);
                uk[base + j] = (float)((double)uk[base + j] * rk * s_h);
            }
        }
    }

    double max_bn2 = 0.0;
    double uvec[WBA_STACK_D];
    for (size_t h = 0; h < H; h++) {
        size_t base = h * DH;
        if (euc) {
            for (size_t j = 0; j < DH; j++) {
                qh[base + j] = (double)uq[base + j];
                kh[base + j] = (double)uk[base + j];
                vh[base + j] = (double)uv[base + j];
            }
        } else {
            for (size_t j = 0; j < DH; j++) uvec[j] = (double)uq[base + j];
            wba_lift_fwd(c, tau, uvec, qh + base, DH);
            for (size_t j = 0; j < DH; j++) uvec[j] = (double)uk[base + j];
            wba_lift_fwd(c, tau, uvec, kh + base, DH);
            for (size_t j = 0; j < DH; j++) uvec[j] = (double)uv[base + j];
            wba_lift_fwd(c, tau, uvec, vh + base, DH);
            double qn2 = 0.0, kn2 = 0.0, vn2 = 0.0;
            for (size_t j = 0; j < DH; j++) {
                qn2 += qh[base + j] * qh[base + j];
                kn2 += kh[base + j] * kh[base + j];
                vn2 += vh[base + j] * vh[base + j];
            }
            if (c * qn2 > max_bn2) max_bn2 = c * qn2;
            if (c * kn2 > max_bn2) max_bn2 = c * kn2;
            if (c * vn2 > max_bn2) max_bn2 = c * vn2;
        }
    }

    uint32_t t = st->count;
    uint32_t pos = (uint32_t)(t % W);

    /* Evict oldest ring entry into nested summary ball (hyperbolic + nesting). */
    if (!euc && rho > 0.0 && t >= W) {
        for (size_t h = 0; h < H; h++) {
            double ke[WBA_STACK_D], ve[WBA_STACK_D];
            double kn[WBA_STACK_D], vn[WBA_STACK_D];
            for (size_t j = 0; j < DH; j++) {
                ke[j] = (double)st->k_ring[(size_t)pos * D + h * DH + j];
                ve[j] = (double)st->v_ring[(size_t)pos * D + h * DH + j];
            }
            if (st->nest_count == 0u) {
                memcpy(kn, ke, DH * sizeof(double));
                memcpy(vn, ve, DH * sizeof(double));
            } else {
                double w2[2] = { rho, 1.0 };
                double kprev[WBA_STACK_D], vprev[WBA_STACK_D];
                for (size_t j = 0; j < DH; j++) {
                    kprev[j] = (double)st->k_nest[h * DH + j];
                    vprev[j] = (double)st->v_nest[h * DH + j];
                }
                const double *kpts[2] = { kprev, ke };
                const double *vpts[2] = { vprev, ve };
                double w2_eff[2] = { w2[0], cfg->hyp_evict ? wba_hyp_evict_w_fwd(c, kpts[0], kpts[1], DH) : w2[1] };
                wba_midpoint_fwd(c, kpts, w2_eff, 2, kn, DH);
                wba_midpoint_fwd(c, vpts, w2_eff, 2, vn, DH);
            }
            double knn2 = 0.0, vnn2 = 0.0;
            for (size_t j = 0; j < DH; j++) {
                st->k_nest[h * DH + j] = (float)kn[j];
                st->v_nest[h * DH + j] = (float)vn[j];
                knn2 += kn[j] * kn[j];
                vnn2 += vn[j] * vn[j];
            }
            if (c * knn2 > max_bn2) max_bn2 = c * knn2;
            if (c * vnn2 > max_bn2) max_bn2 = c * vnn2;
        }
        st->nest_count++;
    }

    /* Push current lifted key/value into ring. */
    for (size_t j = 0; j < D; j++) {
        st->k_ring[(size_t)pos * D + j] = (float)kh[j];
        st->v_ring[(size_t)pos * D + j] = (float)vh[j];
    }

    /* Build slot point arrays (into slotK/slotV) for the active window. */
    int nslots = 0;
    if (t < W) {
        nslots = (int)(t + 1u);
        for (uint32_t i = 0; i <= t; i++) {
            for (size_t j = 0; j < D; j++) {
                slotK[(size_t)i * D + j] = (double)st->k_ring[(size_t)i * D + j];
                slotV[(size_t)i * D + j] = (double)st->v_ring[(size_t)i * D + j];
            }
        }
    } else if (!euc && rho > 0.0) {
        nslots = (int)(W + 1u);
        for (size_t j = 0; j < D; j++) {
            slotK[j] = (double)st->k_nest[j];
            slotV[j] = (double)st->v_nest[j];
        }
        for (uint32_t i = 1; i <= W; i++) {
            uint32_t s = t - W + i;
            uint32_t ridx = (uint32_t)(s % W);
            for (size_t j = 0; j < D; j++) {
                slotK[(size_t)i * D + j] = (double)st->k_ring[(size_t)ridx * D + j];
                slotV[(size_t)i * D + j] = (double)st->v_ring[(size_t)ridx * D + j];
            }
        }
    } else {
        nslots = (int)W;
        for (uint32_t i = 0; i < W; i++) {
            uint32_t s = t - W + 1u + i;
            uint32_t ridx = (uint32_t)(s % W);
            for (size_t j = 0; j < D; j++) {
                slotK[(size_t)i * D + j] = (double)st->k_ring[(size_t)ridx * D + j];
                slotV[(size_t)i * D + j] = (double)st->v_ring[(size_t)ridx * D + j];
            }
        }
    }

    const double inv_sqD = 1.0 / sqrt((double)DH);
    for (size_t h = 0; h < H; h++) {
        size_t kh_idx = wba_kv_head(cfg, h);
        for (int i = 0; i < nslots; i++) {
            kp[i] = slotK + (size_t)i * D + kh_idx * DH;
            vp[i] = slotV + (size_t)i * D + kh_idx * DH;
        }
        const double *qt = qh + h * DH;
        double beta_h = exp((double)log_beta[h]);

        if (euc) {
            for (int i = 0; i < nslots; i++) {
                double dot = 0.0;
                for (size_t j = 0; j < DH; j++) dot += qt[j] * kp[i][j];
                double sc = beta_h * dot * inv_sqD;
                if (cfg->score_softcap > 0.0) sc = cfg->score_softcap * tanh(sc / cfg->score_softcap);
                scores[i] = sc;
            }
            double mx = -1e30;
            for (int i = 0; i < nslots; i++) if (scores[i] > mx) mx = scores[i];
            double sum = 0.0;
            for (int i = 0; i < nslots; i++) { pw[i] = exp(scores[i] - mx); sum += pw[i]; }
            for (int i = 0; i < nslots; i++) pw[i] /= sum;
            for (size_t j = 0; j < DH; j++) {
                double acc = 0.0;
                for (int i = 0; i < nslots; i++) acc += pw[i] * vp[i][j];
                yh[h * DH + j] = acc;
            }
        } else {
            for (int i = 0; i < nslots; i++) {
                double sc = wba_geo_score_fwd(c, beta_h, qt, kp[i], DH);
                if (cfg->score_softcap > 0.0) sc = cfg->score_softcap * tanh(sc / cfg->score_softcap);
                scores[i] = sc;
            }
            double mx = -1e30;
            for (int i = 0; i < nslots; i++) if (scores[i] > mx) mx = scores[i];
            double sum = 0.0;
            for (int i = 0; i < nslots; i++) { pw[i] = exp(scores[i] - mx); sum += pw[i]; }
            for (int i = 0; i < nslots; i++) pw[i] /= sum;

            double mP_t[WBA_STACK_D];
            wba_midpoint_fwd(c, vp, pw, nslots, mP_t, DH);
            double mn2 = 0.0;
            for (size_t j = 0; j < DH; j++) mn2 += mP_t[j] * mP_t[j];
            if (c * mn2 > max_bn2) max_bn2 = c * mn2;
            double y_t[WBA_STACK_D];
            wubu_log_map_zero(c, mP_t, y_t, DH);
            for (size_t j = 0; j < DH; j++) yh[h * DH + j] = y_t[j];
        }
    }

    /* Differential Transformer paired-head subtraction (W2500-0334) */
    if (cfg->attn_diff && (H % 2u) == 0u) {
        for (size_t g = 0; g < H / 2u; g++) {
            double raw = cfg->diff_lambda ? (double)cfg->diff_lambda[g] : -1.4;
            double lam = 1.0 / (1.0 + exp(-raw));
            size_t b1 = (2u * g) * DH;
            size_t b2 = (2u * g + 1u) * DH;
            for (size_t j = 0; j < DH; j++) {
                double y1 = yh[b1 + j];
                double y2 = yh[b2 + j];
                yh[b1 + j] = y1 - lam * y2;
                yh[b2 + j] = y2 - lam * y1;
            }
        }
    }

        /* out = W_o * y  (use a temp because wba_matvec does not support aliasing) */
    {
        float *otmp = (float *)malloc(D * sizeof(float));
        if (!otmp) { rc = -1; goto cleanup; }
        for (size_t j = 0; j < D; j++) otmp[j] = (float)yh[j];
        wba_matvec(w_o, otmp, out, D, D);
        free(otmp);
    }

    st->count = t + 1u;
    if (out_max_bn2) *out_max_bn2 = max_bn2;

cleanup:
    free(xn);
    free(uq);
    free(uk);
    free(uv);
    free(qh);
    free(kh);
    free(vh);
    free(yh);
    free(kp);
    free(vp);
    free(slotK);
    free(slotV);
    free(scores);
    free(pw);
    return rc;
}

/* ── Span-aware masked Poincare Ball Attention forward (OMNI-022 / OMNI-034) ── */
int wubu_ball_attn_forward_masked(const WuBuBallAttnCfg *cfg,
                                  const float *x, const float *ln_w,
                                  const float *w_q, const float *w_k,
                                  const float *w_v, const float *w_o,
                                  const float *alpha_c, const float *log_beta,
                                  const uint8_t *attn_mask,
                                  size_t T, float *out, double *out_max_bn2)
{
    if (!cfg || !x || !ln_w || !w_q || !w_k || !w_v || !w_o ||
        !alpha_c || !log_beta || !out || T == 0u) {
        return -1;
    }
    const size_t D  = cfg->d_model;
    const size_t H  = cfg->n_heads;
    const size_t DH = cfg->d_head;
    if (D == 0u || H == 0u || DH == 0u || DH > WBA_STACK_D ||
        H > WUBU_BALL_ATTN_MAX_HEADS) {
        return -1;
    }
    const bool euc   = (cfg->euclidean_mode != 0);
    const double c   = wubu_ball_attn_curvature(cfg->c_min, cfg->c_max, (double)*alpha_c);
    const double tau = cfg->tangent_beta;
    const double inv_sqD = 1.0 / sqrt((double)DH);

    size_t TD = T * D;
    float  *xn   = (float *)malloc(TD * sizeof(float));
    float  *Uq   = (float *)malloc(TD * sizeof(float));
    float  *Uk   = (float *)malloc(TD * sizeof(float));
    float  *Uv   = (float *)malloc(TD * sizeof(float));
    double *q    = (double *)malloc(TD * sizeof(double));
    double *k    = (double *)malloc(TD * sizeof(double));
    double *v    = (double *)malloc(TD * sizeof(double));
    float  *y    = (float *)malloc(TD * sizeof(float));
    double *scores = (double *)malloc(T * sizeof(double));
    double *pw     = (double *)malloc(T * sizeof(double));
    const double **vp = (const double **)malloc(T * sizeof(const double *));
    if (!xn || !Uq || !Uk || !Uv || !q || !k || !v || !y || !scores || !pw || !vp) {
        free(xn); free(Uq); free(Uk); free(Uv); free(q); free(k); free(v);
        free(y); free(scores); free(pw); free(vp);
        return -1;
    }

    double beta[WUBU_BALL_ATTN_MAX_HEADS];
    for (size_t h = 0; h < H; h++) {
        double lb = (double)log_beta[h];
        if (lb > 4.0) lb = 4.0;
        if (lb < -4.0) lb = -4.0;
        beta[h] = exp(lb);
    }

    for (size_t t = 0; t < T; t++) {
        const float *xt = x + t * D;
        float *xnt = xn + t * D;
        double ss = 0.0;
        for (size_t d = 0; d < D; d++) ss += (double)xt[d] * (double)xt[d];
        float rrms = (float)(1.0 / sqrt(ss / (double)D + 1e-6));
        for (size_t d = 0; d < D; d++) xnt[d] = xt[d] * rrms * ln_w[d];
    }

    for (size_t t = 0; t < T; t++) {
        const float *xnt = xn + t * D;
        for (size_t o = 0; o < D; o++) {
            double sq = 0.0, sk = 0.0, sv = 0.0;
            const float *wq_r = w_q + o * D;
            const float *wk_r = w_k + o * D;
            const float *wv_r = w_v + o * D;
            for (size_t d = 0; d < D; d++) {
                double xv = (double)xnt[d];
                sq += (double)wq_r[d] * xv;
                sk += (double)wk_r[d] * xv;
                sv += (double)wv_r[d] * xv;
            }
            Uq[t * D + o] = (float)sq;
            Uk[t * D + o] = (float)sk;
            Uv[t * D + o] = (float)sv;
        }
    }

    double max_bn2 = 0.0;
    double uq_b[WBA_STACK_D], uk_b[WBA_STACK_D], uv_b[WBA_STACK_D];
    for (size_t t = 0; t < T; t++) {
        for (size_t h = 0; h < H; h++) {
            size_t base = t * D + h * DH;
            if (euc) {
                for (size_t j = 0; j < DH; j++) {
                    q[base + j] = (double)Uq[base + j];
                    k[base + j] = (double)Uk[base + j];
                    v[base + j] = (double)Uv[base + j];
                }
            } else {
                for (size_t j = 0; j < DH; j++) {
                    uq_b[j] = (double)Uq[base + j];
                    uk_b[j] = (double)Uk[base + j];
                    uv_b[j] = (double)Uv[base + j];
                }
                wba_lift_fwd(c, tau, uq_b, q + base, DH);
                wba_lift_fwd(c, tau, uk_b, k + base, DH);
                wba_lift_fwd(c, tau, uv_b, v + base, DH);
                double qn2 = 0.0, kn2 = 0.0, vn2 = 0.0;
                for (size_t j = 0; j < DH; j++) {
                    qn2 += q[base + j] * q[base + j];
                    kn2 += k[base + j] * k[base + j];
                    vn2 += v[base + j] * v[base + j];
                }
                if (c * qn2 > max_bn2) max_bn2 = c * qn2;
                if (c * kn2 > max_bn2) max_bn2 = c * kn2;
                if (c * vn2 > max_bn2) max_bn2 = c * vn2;
            }
        }
    }

    for (size_t t = 0; t < T; t++) {
        const uint8_t *mrow = attn_mask ? (attn_mask + t * T) : NULL;
        for (size_t h = 0; h < H; h++) {
            const double *qt = q + t * D + h * DH;
            size_t n_allowed = 0u;
            double mx = -1e30;
            for (size_t s = 0; s < T; s++) {
                bool allow = mrow ? (mrow[s] != 0u) : (s <= t);
                if (!allow) continue;
                const double *ks = k + s * D + h * DH;
                const double *vs = v + s * D + h * DH;
                double sc;
                if (euc) {
                    double dot = 0.0;
                    for (size_t j = 0; j < DH; j++) dot += qt[j] * ks[j];
                    sc = beta[h] * dot * inv_sqD;
                } else {
                    sc = wba_geo_score_fwd(c, beta[h], qt, ks, DH);
                }
                if (cfg->score_softcap > 0.0)
                    sc = cfg->score_softcap * tanh(sc / cfg->score_softcap);
                scores[n_allowed] = sc;
                vp[n_allowed] = vs;
                if (sc > mx) mx = sc;
                n_allowed++;
            }
            float *yt = y + t * D + h * DH;
            if (n_allowed == 0u) {
                for (size_t j = 0; j < DH; j++) yt[j] = 0.0f;
                continue;
            }
            double sum = 0.0;
            for (size_t i = 0; i < n_allowed; i++) {
                pw[i] = exp(scores[i] - mx);
                sum += pw[i];
            }
            for (size_t i = 0; i < n_allowed; i++) pw[i] /= sum;

            if (euc) {
                for (size_t j = 0; j < DH; j++) yt[j] = 0.0f;
                for (size_t i = 0; i < n_allowed; i++)
                    for (size_t j = 0; j < DH; j++)
                        yt[j] += (float)(pw[i] * vp[i][j]);
            } else {
                double mP_t[WBA_STACK_D], yh[WBA_STACK_D];
                wba_midpoint_fwd(c, vp, pw, (int)n_allowed, mP_t, DH);
                double mn2 = 0.0;
                for (size_t j = 0; j < DH; j++) mn2 += mP_t[j] * mP_t[j];
                if (c * mn2 > max_bn2) max_bn2 = c * mn2;
                wubu_log_map_zero(c, mP_t, yh, DH);
                for (size_t j = 0; j < DH; j++) yt[j] = (float)yh[j];
            }
        }
    }

    for (size_t t = 0; t < T; t++) {
        const float *yt = y + t * D;
        float *ot = out + t * D;
        for (size_t o = 0; o < D; o++) {
            double acc = 0.0;
            const float *wo_r = w_o + o * D;
            for (size_t d = 0; d < D; d++) acc += (double)wo_r[d] * (double)yt[d];
            ot[o] = (float)acc;
        }
    }

    if (out_max_bn2) *out_max_bn2 = max_bn2;
    free(xn); free(Uq); free(Uk); free(Uv); free(q); free(k); free(v);
    free(y); free(scores); free(pw); free(vp);
    return 0;
}

/* =====================================================================
 * Multi-Head Latent Attention (MLA) with compressed KV cache
 * ===================================================================== */

struct WuBuMlaAttnCache {
    size_t T, D, H, DH, R, r, W;
    double tau;
    double *beta;     /* [H] inverse temperature in score */
    double *x;        /* [T*D] normalized input */
    double *q;        /* [T*D] W_q x (raw, pre-RoPE) */
    double *latent;   /* [T*R] ball-closed c_KV (the compressed KV cache) */
    double *krope;    /* [T*r] RoPE(W_kr x) (shared decoupled key cache) */
    double *y;        /* [T*D] pre-W_o attention output */
    double *p;        /* [T*H*T] attention probabilities */
    float  *raw_x;    /* [T*D] pre-RMSNorm input (for rmsnorm_bwd) */
    float  *rrms;     /* [T] RMSNorm statistics */
    size_t  kv_elems; /* logical KV cache elements T*(R+r) */
};

static void wubu_mla_internal_cache_free(WuBuMlaAttnCache *c)
{
    if (!c) return;
    free(c->beta);
    free(c->x);
    free(c->q);
    free(c->latent);
    free(c->krope);
    free(c->y);
    free(c->p);
    free(c->raw_x);
    free(c->rrms);
    free(c);
}

size_t wubu_mla_attn_kv_cache_elems(const WuBuMlaAttnCfg *cfg)
{
    if (!cfg || cfg->mla_rank == 0u) return 0u;
    size_t rope = (size_t)cfg->rope_dim;
    if (rope > (size_t)cfg->d_head) rope = (size_t)cfg->d_head;
    return (size_t)cfg->mla_rank + rope;
}

double wubu_mla_attn_kv_compression_ratio(const WuBuMlaAttnCfg *cfg)
{
    if (!cfg || cfg->mla_rank == 0u) return 1.0;
    size_t full = 2u * (size_t)cfg->d_model;
    size_t comp = wubu_mla_attn_kv_cache_elems(cfg);
    return (comp > 0u) ? (double)full / (double)comp : 1.0;
}

size_t wubu_mla_attn_cache_kv_elems(const WuBuBallAttnCache *cache)
{
    if (!cache || !cache->mla) return 0u;
    return cache->mla->kv_elems;
}

void wubu_mla_attn_cache_set_norm(WuBuBallAttnCache *cache, const float *raw_x,
                                  const float *xn, const float *rrms,
                                  size_t T, size_t D)
{
    (void)xn; /* normalized copy already lives in cache->mla->x */
    if (!cache || !cache->mla || !raw_x || !rrms) return;
    WuBuMlaAttnCache *c = cache->mla;
    free(c->raw_x);
    free(c->rrms);
    c->raw_x = (float *)malloc(T * D * sizeof(float));
    c->rrms  = (float *)malloc(T * sizeof(float));
    if (c->raw_x) memcpy(c->raw_x, raw_x, T * D * sizeof(float));
    if (c->rrms)  memcpy(c->rrms, rrms, T * sizeof(float));
}

const float *wubu_mla_attn_cache_raw_x(const WuBuBallAttnCache *cache)
{
    return (cache && cache->mla) ? cache->mla->raw_x : NULL;
}

const float *wubu_mla_attn_cache_rrms(const WuBuBallAttnCache *cache)
{
    return (cache && cache->mla) ? cache->mla->rrms : NULL;
}

static double mla_sincos_angle(double base, size_t pair, size_t pairs, size_t pos)
{
    if (pairs == 0u) return 0.0;
    double freq = pow(base > 1.0 ? base : 2.0, -(2.0 * (double)pair) / (double)pairs);
    return (double)pos * freq;
}

static void mla_apply_rope_vec(double *v, size_t r, size_t pos, double base, int inverse)
{
    size_t pairs = r / 2u;
    for (size_t pr = 0; pr < pairs; pr++) {
        double ang = mla_sincos_angle(base, pr, pairs, pos);
        double cs = cos(ang), sn = sin(ang);
        if (inverse) sn = -sn;
        double a = v[2u * pr];
        double b = v[2u * pr + 1u];
        v[2u * pr]      = a * cs - b * sn;
        v[2u * pr + 1u] = a * sn + b * cs;
    }
}

static int mla_cfg_valid(const WuBuMlaAttnCfg *cfg)
{
    if (!cfg || cfg->n_heads == 0u || cfg->d_head == 0u || cfg->d_model == 0u) return 0;
    if ((size_t)cfg->n_heads * (size_t)cfg->d_head != (size_t)cfg->d_model) return 0;
    if (cfg->mla_rank == 0u) return 0;
    if ((cfg->rope_dim & 1u) != 0u) return 0;
    if (cfg->rope_dim > cfg->d_head) return 0;
    return 1;
}

/* Project h -> latent (with smooth Poincare ball closure) and expand to K, V. */
static void mla_expand_token(const WuBuMlaAttnCfg *cfg, const double *x,
                             const double *w_dkv, const double *w_uk,
                             const double *w_uv, double *latent,
                             double *k_out, double *v_out, double *u_raw)
{
    const size_t D = cfg->d_model;
    const size_t R = cfg->mla_rank;
    double u2 = 0.0;
    for (size_t r = 0; r < R; r++) {
        double acc = 0.0;
        const double *wr = w_dkv + r * D;
        for (size_t j = 0; j < D; j++) acc += wr[j] * x[j];
        u_raw[r] = acc;
        u2 += acc * acc;
    }
    double g = 1.0 / sqrt(1.0 + cfg->tangent_beta * u2);
    for (size_t r = 0; r < R; r++) latent[r] = u_raw[r] * g;
    for (size_t i = 0; i < D; i++) {
        double ak = 0.0, av = 0.0;
        const double *ruk = w_uk + i * R;
        const double *ruv = w_uv + i * R;
        for (size_t r = 0; r < R; r++) {
            ak += ruk[r] * latent[r];
            av += ruv[r] * latent[r];
        }
        k_out[i] = ak;
        v_out[i] = av;
    }
}

static void mla_rope_key_token(const WuBuMlaAttnCfg *cfg, const double *x,
                               const double *w_kr, size_t pos, double *krope_out)
{
    const size_t D = cfg->d_model;
    const size_t r = cfg->rope_dim;
    for (size_t j = 0; j < r; j++) {
        double acc = 0.0;
        const double *wr = w_kr + j * D;
        for (size_t d = 0; d < D; d++) acc += wr[d] * x[d];
        krope_out[j] = acc;
    }
    mla_apply_rope_vec(krope_out, r, pos, cfg->rope_base, 0);
}

static void mla_softmax(double *v, size_t n, double *mx_out)
{
    double mx = -1e300;
    for (size_t i = 0; i < n; i++) if (v[i] > mx) mx = v[i];
    double sum = 0.0;
    for (size_t i = 0; i < n; i++) { v[i] = exp(v[i] - mx); sum += v[i]; }
    if (sum < 1e-300) sum = 1e-300;
    for (size_t i = 0; i < n; i++) v[i] /= sum;
    if (mx_out) *mx_out = mx;
}

int wubu_mla_attn_forward(const WuBuMlaAttnCfg *cfg,
                          const double *x,
                          const double *w_dkv, const double *w_uk,
                          const double *w_uv, const double *w_kr,
                          const double *w_q, const double *w_o,
                          const double *log_beta,
                          size_t T, double *out,
                          WuBuBallAttnCache **out_cache)
{
    if (!mla_cfg_valid(cfg) || !x || !w_dkv || !w_uk || !w_uv || !w_kr ||
        !w_q || !w_o || !out || T == 0u) return -1;
    const size_t D = cfg->d_model, H = cfg->n_heads, DH = cfg->d_head;
    const size_t R = cfg->mla_rank, r = cfg->rope_dim;
    size_t W = cfg->window;
    if (cfg->causal && (W == 0u || W > T)) W = T;

    WuBuMlaAttnCache *c = (WuBuMlaAttnCache *)calloc(1u, sizeof(*c));
    if (!c) return -1;
    c->T = T; c->D = D; c->H = H; c->DH = DH; c->R = R; c->r = r; c->W = W;
    c->tau = cfg->tangent_beta;
    c->beta = (double *)calloc(H, sizeof(double));
    c->x = (double *)malloc(T * D * sizeof(double));
    c->q = (double *)malloc(T * D * sizeof(double));
    c->latent = (double *)malloc(T * R * sizeof(double));
    c->krope = (double *)malloc(T * r * sizeof(double));
    c->y = (double *)malloc(T * D * sizeof(double));
    c->p = (double *)calloc(T * H * T, sizeof(double));
    double *kall = (double *)malloc(T * D * sizeof(double));
    double *vall = (double *)malloc(T * D * sizeof(double));
    double *uraw = (double *)malloc(R * sizeof(double));
    double *scores = (double *)malloc(T * sizeof(double));
    double *qrot = (double *)malloc(r * sizeof(double));
    if (!c->beta || !c->x || !c->q || !c->latent || !c->krope || !c->y || !c->p ||
        !kall || !vall || !uraw || !scores || !qrot) {
        wubu_mla_internal_cache_free(c);
        free(kall); free(vall); free(uraw); free(scores); free(qrot);
        return -1;
    }
    for (size_t h = 0; h < H; h++) c->beta[h] = log_beta ? exp(log_beta[h]) : 1.0;
    memcpy(c->x, x, T * D * sizeof(double));
    c->kv_elems = T * (R + r);

    for (size_t t = 0; t < T; t++) {
        const double *xt = x + t * D;
        mla_expand_token(cfg, xt, w_dkv, w_uk, w_uv,
                         c->latent + t * R, kall + t * D, vall + t * D, uraw);
        mla_rope_key_token(cfg, xt, w_kr, t, c->krope + t * r);
        double *qt = c->q + t * D;
        for (size_t i = 0; i < D; i++) {
            double acc = 0.0;
            const double *wq = w_q + i * D;
            for (size_t j = 0; j < D; j++) acc += wq[j] * xt[j];
            qt[i] = acc;
        }
    }

    const double inv_sq = 1.0 / sqrt((double)(DH + r));
    for (size_t t = 0; t < T; t++) {
        for (size_t h = 0; h < H; h++) {
            const double *qh = c->q + t * D + h * DH;
            for (size_t j = 0; j < r; j++) qrot[j] = qh[j];
            mla_apply_rope_vec(qrot, r, t, cfg->rope_base, 0);
            size_t s0 = 0u, s1 = T - 1u;
            if (cfg->causal) {
                s1 = t;
                if (W > 0u && t + 1u > W) s0 = t + 1u - W;
            }
            size_t ns = 0u;
            for (size_t s = s0; s <= s1; s++) {
                const double *kh = kall + s * D + h * DH;
                double dot = 0.0;
                for (size_t j = 0; j < DH; j++) dot += qh[j] * kh[j];
                for (size_t j = 0; j < r; j++) dot += qrot[j] * c->krope[s * r + j];
                scores[ns++] = c->beta[h] * dot * inv_sq;
            }
            mla_softmax(scores, ns, NULL);
            double *prow = c->p + (t * H + h) * T;
            for (size_t i = 0; i < ns; i++) prow[s0 + i] = scores[i];
            double *yt = c->y + t * D + h * DH;
            for (size_t j = 0; j < DH; j++) yt[j] = 0.0;
            for (size_t i = 0; i < ns; i++) {
                size_t s = s0 + i;
                const double *vh = vall + s * D + h * DH;
                for (size_t j = 0; j < DH; j++) yt[j] += scores[i] * vh[j];
            }
        }
    }

    for (size_t t = 0; t < T; t++) {
        const double *yt = c->y + t * D;
        double *ot = out + t * D;
        for (size_t i = 0; i < D; i++) {
            double acc = 0.0;
            const double *wo = w_o + i * D;
            for (size_t j = 0; j < D; j++) acc += wo[j] * yt[j];
            ot[i] = acc;
        }
    }

    free(kall); free(vall); free(uraw); free(scores); free(qrot);

    if (out_cache) {
        WuBuBallAttnCache *shell = (WuBuBallAttnCache *)calloc(1u, sizeof(*shell));
        if (!shell) {
            wubu_mla_internal_cache_free(c);
            return -1;
        }
        shell->mla = c;
        shell->T = T; shell->D = D; shell->H = H; shell->DH = DH; shell->W = W;
        *out_cache = shell;
    } else {
        wubu_mla_internal_cache_free(c);
    }
    return 0;
}

void wubu_mla_attn_backward(const WuBuMlaAttnCfg *cfg,
                            const WuBuBallAttnCache *cache,
                            const double *w_dkv, const double *w_uk,
                            const double *w_uv, const double *w_kr,
                            const double *w_q, const double *w_o,
                            const double *d_out, size_t T,
                            double *dx_acc,
                            double *d_w_dkv, double *d_w_uk,
                            double *d_w_uv, double *d_w_kr,
                            double *d_w_q, double *d_w_o,
                            double *d_log_beta)
{
    if (!cfg || !cache || !cache->mla || !d_out || !dx_acc ||
        !w_dkv || !w_uk || !w_uv || !w_kr || !w_q || !w_o || T == 0u) return;
    WuBuMlaAttnCache *c = cache->mla;
    const size_t D = c->D, H = c->H, DH = c->DH, R = c->R, r = c->r;
    const size_t W = c->W;
    const double tau = c->tau;
    const double inv_sq = 1.0 / sqrt((double)(DH + r));

    double *dy = (double *)calloc(T * D, sizeof(double));
    double *kall = (double *)malloc(T * D * sizeof(double));
    double *vall = (double *)malloc(T * D * sizeof(double));
    double *dq = (double *)calloc(T * D, sizeof(double));
    double *dk = (double *)calloc(T * D, sizeof(double));
    double *dv = (double *)calloc(T * D, sizeof(double));
    double *dkrope = (double *)calloc(T * r, sizeof(double));
    double *dbeta = (double *)calloc(H, sizeof(double));
    double *uraw = (double *)malloc(R * sizeof(double));
    double *dc = (double *)malloc(R * sizeof(double));
    double *du = (double *)malloc(R * sizeof(double));
    double *scores = (double *)malloc(T * sizeof(double));
    double *dp = (double *)malloc(T * sizeof(double));
    double *qrot = (double *)malloc(r * sizeof(double));
    double *dqrope = (double *)malloc(r * sizeof(double));
    if (!dy || !kall || !vall || !dq || !dk || !dv || !dkrope || !dbeta || !uraw ||
        !dc || !du || !scores || !dp || !qrot || !dqrope) {
        free(dy); free(kall); free(vall); free(dq); free(dk); free(dv);
        free(dkrope); free(dbeta); free(uraw); free(dc); free(du);
        free(scores); free(dp); free(qrot); free(dqrope);
        return;
    }

    /* Recompute expanded K/V from the compressed latent cache. */
    for (size_t t = 0; t < T; t++) {
        const double *lat = c->latent + t * R;
        for (size_t i = 0; i < D; i++) {
            double ak = 0.0, av = 0.0;
            const double *ruk = w_uk + i * R;
            const double *ruv = w_uv + i * R;
            for (size_t q = 0; q < R; q++) { ak += ruk[q] * lat[q]; av += ruv[q] * lat[q]; }
            kall[t * D + i] = ak;
            vall[t * D + i] = av;
        }
    }

    /* out = W_o y: dW_o and dy. */
    for (size_t t = 0; t < T; t++) {
        const double *dot = d_out + t * D;
        const double *yt = c->y + t * D;
        for (size_t i = 0; i < D; i++) {
            double *dwo = d_w_o + i * D;
            for (size_t j = 0; j < D; j++) dwo[j] += dot[i] * yt[j];
        }
        double *dyt = dy + t * D;
        for (size_t j = 0; j < D; j++) {
            double acc = 0.0;
            for (size_t i = 0; i < D; i++) acc += w_o[i * D + j] * dot[i];
            dyt[j] = acc;
        }
    }

    for (size_t t = 0; t < T; t++) {
        for (size_t h = 0; h < H; h++) {
            const double *dyt = dy + t * D + h * DH;
            const double *qh = c->q + t * D + h * DH;
            const double *prow = c->p + (t * H + h) * T;
            size_t s0 = 0u, s1 = T - 1u;
            if (cfg->causal) {
                s1 = t;
                if (W > 0u && t + 1u > W) s0 = t + 1u - W;
            }
            size_t ns = s1 - s0 + 1u;
            for (size_t i = 0; i < ns; i++) {
                size_t s = s0 + i;
                const double *vh = vall + s * D + h * DH;
                double d = 0.0;
                for (size_t j = 0; j < DH; j++) d += dyt[j] * vh[j];
                dp[i] = d;
            }
            double sum_pdp = 0.0;
            for (size_t i = 0; i < ns; i++) sum_pdp += prow[s0 + i] * dp[i];

            for (size_t j = 0; j < r; j++) qrot[j] = qh[j];
            mla_apply_rope_vec(qrot, r, t, cfg->rope_base, 0);
            for (size_t j = 0; j < r; j++) dqrope[j] = 0.0;

            double *dqh = dq + t * D + h * DH;
            for (size_t i = 0; i < ns; i++) {
                size_t s = s0 + i;
                double ps = prow[s];
                double ds = ps * (dp[i] - sum_pdp);
                const double *kh = kall + s * D + h * DH;
                double raw = 0.0;
                for (size_t j = 0; j < DH; j++) raw += qh[j] * kh[j];
                for (size_t j = 0; j < r; j++) raw += qrot[j] * c->krope[s * r + j];
                dbeta[h] += ds * c->beta[h] * raw * inv_sq;
                double coef = ds * c->beta[h] * inv_sq;
                double *dkh = dk + s * D + h * DH;
                double *dvh = dv + s * D + h * DH;
                for (size_t j = 0; j < DH; j++) {
                    dqh[j] += coef * kh[j];
                    dkh[j] += coef * qh[j];
                    dvh[j] += ps * dyt[j];
                }
                for (size_t j = 0; j < r; j++) {
                    dqrope[j] += coef * c->krope[s * r + j];
                    dkrope[s * r + j] += coef * qrot[j];
                }
            }
            mla_apply_rope_vec(dqrope, r, t, cfg->rope_base, 1);
            for (size_t j = 0; j < r; j++) dqh[j] += dqrope[j];
        }
    }

    /* RoPE inverse on decoupled key gradients -> gradient of pre-rotation key. */
    for (size_t t = 0; t < T; t++) mla_apply_rope_vec(dkrope + t * r, r, t, cfg->rope_base, 1);

    double g = 0.0;
    for (size_t t = 0; t < T; t++) {
        const double *xt = c->x + t * D;
        const double *lat = c->latent + t * R;
        const double *dk_t = dk + t * D;
        const double *dv_t = dv + t * D;
        for (size_t q = 0; q < R; q++) dc[q] = 0.0;

        for (size_t i = 0; i < D; i++) {
            double *duk = d_w_uk + i * R;
            double *duv = d_w_uv + i * R;
            double kvi = dk_t[i], vvi = dv_t[i];
            for (size_t q = 0; q < R; q++) {
                duk[q] += kvi * lat[q];
                duv[q] += vvi * lat[q];
            }
        }
        for (size_t q = 0; q < R; q++) {
            double s = 0.0;
            for (size_t i = 0; i < D; i++)
                s += w_uk[i * R + q] * dk_t[i] + w_uv[i * R + q] * dv_t[i];
            dc[q] = s;
        }
        double u2 = 0.0, udc = 0.0;
        for (size_t q = 0; q < R; q++) {
            double acc = 0.0;
            const double *wd = w_dkv + q * D;
            for (size_t j = 0; j < D; j++) acc += wd[j] * xt[j];
            uraw[q] = acc;
            u2 += acc * acc;
            udc += acc * dc[q];
        }
        g = 1.0 / sqrt(1.0 + tau * u2);
        double g3 = g * g * g;
        for (size_t q = 0; q < R; q++) du[q] = g * dc[q] - tau * g3 * udc * uraw[q];

        for (size_t q = 0; q < R; q++) {
            double *dwd = d_w_dkv + q * D;
            double *dx_t = dx_acc + t * D;
            for (size_t j = 0; j < D; j++) {
                dwd[j] += du[q] * xt[j];
                dx_t[j] += w_dkv[q * D + j] * du[q];
            }
        }
        const double *dkr = dkrope + t * r;
        for (size_t j = 0; j < r; j++) {
            double *dwkr = d_w_kr + j * D;
            double dkj = dkr[j];
            for (size_t d = 0; d < D; d++) {
                dwkr[d] += dkj * xt[d];
                dx_acc[t * D + d] += w_kr[j * D + d] * dkj;
            }
        }
        const double *dq_t = dq + t * D;
        for (size_t i = 0; i < D; i++) {
            double *dwq = d_w_q + i * D;
            double dqi = dq_t[i];
            for (size_t j = 0; j < D; j++) {
                dwq[j] += dqi * xt[j];
                dx_acc[t * D + j] += w_q[i * D + j] * dqi;
            }
        }
    }
    if (d_log_beta) {
        for (size_t h = 0; h < H; h++) d_log_beta[h] += dbeta[h];
    }

    free(dy); free(kall); free(vall); free(dq); free(dk); free(dv);
    free(dkrope); free(dbeta); free(uraw); free(dc); free(du);
    free(scores); free(dp); free(qrot); free(dqrope);
}

int wubu_mla_attn_slot_init(WuBuMlaSlotState *st, const WuBuMlaAttnCfg *cfg)
{
    if (!st || !cfg || cfg->mla_rank == 0u) return -1;
    memset(st, 0, sizeof(*st));
    size_t W = (cfg->window > 0u) ? (size_t)cfg->window : 1u;
    st->latent_ring = (double *)calloc(W * cfg->mla_rank, sizeof(double));
    st->krope_ring = (double *)calloc(W * (size_t)cfg->rope_dim, sizeof(double));
    if (!st->latent_ring || !st->krope_ring) {
        wubu_mla_attn_slot_free(st);
        return -1;
    }
    return 0;
}

void wubu_mla_attn_slot_reset(WuBuMlaSlotState *st)
{
    if (!st) return;
    st->count = 0u;
}

void wubu_mla_attn_slot_free(WuBuMlaSlotState *st)
{
    if (!st) return;
    free(st->latent_ring);
    free(st->krope_ring);
    memset(st, 0, sizeof(*st));
}

int wubu_mla_attn_step(const WuBuMlaAttnCfg *cfg, WuBuMlaSlotState *st,
                       const double *x,
                       const double *w_dkv, const double *w_uk,
                       const double *w_uv, const double *w_kr,
                       const double *w_q, const double *w_o,
                       const double *log_beta, uint32_t pos,
                       double *out)
{
    if (!mla_cfg_valid(cfg) || !st || !st->latent_ring || !x || !out) return -1;
    const size_t D = cfg->d_model, H = cfg->n_heads, DH = cfg->d_head;
    const size_t R = cfg->mla_rank, r = cfg->rope_dim;
    const size_t W = (cfg->window > 0u) ? (size_t)cfg->window : 1u;

    double *q = (double *)malloc(D * sizeof(double));
    double *k = (double *)malloc(D * sizeof(double));
    double *v = (double *)malloc(D * sizeof(double));
    double *lat = (double *)malloc(R * sizeof(double));
    double *uraw = (double *)malloc(R * sizeof(double));
    double *krope = (double *)malloc(r * sizeof(double));
    double *qrot = (double *)malloc(r * sizeof(double));
    double *scores = (double *)malloc(W * sizeof(double));
    double *y = (double *)calloc(D, sizeof(double));
    double *kold = (double *)malloc(D * sizeof(double));
    double *vold = (double *)malloc(D * sizeof(double));
    if (!q || !k || !v || !lat || !uraw || !krope || !qrot || !scores || !y ||
        !kold || !vold) {
        free(q); free(k); free(v); free(lat); free(uraw); free(krope);
        free(qrot); free(scores); free(y); free(kold); free(vold);
        return -1;
    }

    mla_expand_token(cfg, x, w_dkv, w_uk, w_uv, lat, k, v, uraw);
    mla_rope_key_token(cfg, x, w_kr, (size_t)pos, krope);
    for (size_t i = 0; i < D; i++) {
        double acc = 0.0;
        const double *wq = w_q + i * D;
        for (size_t j = 0; j < D; j++) acc += wq[j] * x[j];
        q[i] = acc;
    }

    size_t slot = (size_t)pos % W;
    memcpy(st->latent_ring + slot * R, lat, R * sizeof(double));
    memcpy(st->krope_ring + slot * r, krope, r * sizeof(double));
    st->count = (st->count < W) ? (st->count + 1u) : W;

    double inv_sq = 1.0 / sqrt((double)(DH + r));
    for (size_t h = 0; h < H; h++) {
        const double *qh = q + h * DH;
        double beta = log_beta ? exp(log_beta[h]) : 1.0;
        for (size_t j = 0; j < r; j++) qrot[j] = qh[j];
        mla_apply_rope_vec(qrot, r, (size_t)pos, cfg->rope_base, 0);
        size_t ns = st->count;
        for (size_t back = 0; back < ns; back++) {
            size_t s = (size_t)pos - back;
            size_t sslot = s % W;
            const double *ls = st->latent_ring + sslot * R;
            for (size_t i = 0; i < D; i++) {
                double ak = 0.0;
                const double *ruk = w_uk + i * R;
                for (size_t qq = 0; qq < R; qq++) ak += ruk[qq] * ls[qq];
                kold[i] = ak;
            }
            const double *kh = kold + h * DH;
            double dot = 0.0;
            for (size_t j = 0; j < DH; j++) dot += qh[j] * kh[j];
            for (size_t j = 0; j < r; j++) dot += qrot[j] * st->krope_ring[sslot * r + j];
            scores[back] = beta * dot * inv_sq;
        }
        mla_softmax(scores, ns, NULL);
        for (size_t i = 0; i < DH; i++) y[h * DH + i] = 0.0;
        for (size_t back = 0; back < ns; back++) {
            size_t s = (size_t)pos - back;
            size_t sslot = s % W;
            const double *ls = st->latent_ring + sslot * R;
            for (size_t i = 0; i < D; i++) {
                double av = 0.0;
                const double *ruv = w_uv + i * R;
                for (size_t qq = 0; qq < R; qq++) av += ruv[qq] * ls[qq];
                vold[i] = av;
            }
            const double *vh = vold + h * DH;
            for (size_t i = 0; i < DH; i++) y[h * DH + i] += scores[back] * vh[i];
        }
    }
    for (size_t i = 0; i < D; i++) {
        double acc = 0.0;
        const double *wo = w_o + i * D;
        for (size_t j = 0; j < D; j++) acc += wo[j] * y[j];
        out[i] = acc;
    }
    free(q); free(k); free(v); free(lat); free(uraw); free(krope);
    free(qrot); free(scores); free(y); free(kold); free(vold);
    return 0;
}
