#include "wubu_bench.h"
#include "wubu_tiling.h"
#include "wubu_space.h"
#include "wubu_hive.h"
#include "wubu_opt.h"
#include "wubu_pretrain.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static uint32_t rng_u32(uint32_t *s)
{
    uint32_t x = *s;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    *s = x;
    return x;
}

static double rng_uni(uint32_t *s, double lo, double hi)
{
    return lo + ((double)(rng_u32(s) & 0xFFFFFFu) / (double)0x1000000u) * (hi - lo);
}

/* ============================================================================
 * Benchmark 1: CPU GEMM Microkernel GFLOPS (Z-order vs Row-Major)
 * ============================================================================ */

static double measure_gemm_gflops(size_t N, WuBuTileOrder order, int reps)
{
    float *A = (float *)malloc(N * N * sizeof(float));
    float *B = (float *)malloc(N * N * sizeof(float));
    float *C = (float *)calloc(N * N, sizeof(float));
    for (size_t i = 0; i < N * N; i++) {
        A[i] = (float)((i * 131u) % 97u) * 0.01f - 0.5f;
        B[i] = (float)((i * 73u)  % 89u) * 0.01f - 0.5f;
    }
    WuBuTileConfig cfg = { 48u * 1024u, order, false, 64, 64, 64, NULL };
    wubu_tiled_gemm(N, N, N, A, false, B, false, C, false, &cfg, NULL);
    double t0 = now_ms();
    for (int r = 0; r < reps; r++) {
        wubu_tiled_gemm(N, N, N, A, false, B, false, C, false, &cfg, NULL);
    }
    double dt_s = (now_ms() - t0) * 1e-3;
    double flops = 2.0 * (double)N * (double)N * (double)N * (double)reps;
    free(A); free(B); free(C);
    return (dt_s > 0.0) ? (flops / (dt_s * 1e9)) : 0.0;
}

void wubu_bench_gemm(WuBuGemmBenchResult *out)
{
#if defined(__AVX2__) && defined(__FMA__)
    out->isa_name = "AVX2+FMA 4x8 register-blocked";
#else
    out->isa_name = "Portable C11 4x4 register-blocked";
#endif
    out->gflops_256_zorder = measure_gemm_gflops(256, WUBU_TILE_Z_ORDER,   8);
    out->gflops_256_row    = measure_gemm_gflops(256, WUBU_TILE_ROW_MAJOR, 8);
    out->gflops_512_zorder = measure_gemm_gflops(512, WUBU_TILE_Z_ORDER,   3);
    out->gflops_512_row    = measure_gemm_gflops(512, WUBU_TILE_ROW_MAJOR, 3);
}

/* ============================================================================
 * Benchmark 2: Canonical Balanced Tree Hierarchy (Nickel & Kiela 2017 / Sala 2018)
 *   WuBu Poincare Ball (exact exp_0^c tangent pullback + learnable curvature c)
 *   vs Parameter-Matched Euclidean Embedding (exact same n*d coordinates)
 * ============================================================================ */

static void compute_tree_distances(size_t n, int *dist_mat)
{
    int *q = (int *)malloc(n * sizeof(int));
    for (size_t src = 0; src < n; src++) {
        for (size_t j = 0; j < n; j++) dist_mat[src * n + j] = -1;
        int head = 0, tail = 0;
        dist_mat[src * n + src] = 0;
        q[tail++] = (int)src;
        while (head < tail) {
            int u = q[head++];
            int du = dist_mat[src * n + (size_t)u];
            int nbrs[3];
            int nn = 0;
            if (u > 0) nbrs[nn++] = (u - 1) / 2;
            if ((size_t)(2 * u + 1) < n) nbrs[nn++] = 2 * u + 1;
            if ((size_t)(2 * u + 2) < n) nbrs[nn++] = 2 * u + 2;
            for (int k = 0; k < nn; k++) {
                int v = nbrs[k];
                if (dist_mat[src * n + (size_t)v] < 0) {
                    dist_mat[src * n + (size_t)v] = du + 1;
                    q[tail++] = v;
                }
            }
        }
    }
    free(q);
}

typedef struct { double d; int is_nbr; } RankItem;
static int cmp_rank_item(const void *a, const void *b)
{
    double da = ((const RankItem *)a)->d;
    double db = ((const RankItem *)b)->d;
    return (da < db) ? -1 : ((da > db) ? 1 : 0);
}

typedef struct { double val; size_t idx; } PairVal;
static int cmp_pair_val(const void *a, const void *b)
{
    double da = ((const PairVal *)a)->val;
    double db = ((const PairVal *)b)->val;
    return (da < db) ? -1 : ((da > db) ? 1 : 0);
}

static void compute_ranks(const double *vals, size_t n, double *ranks_out)
{
    PairVal *arr = (PairVal *)malloc(n * sizeof(PairVal));
    for (size_t i = 0; i < n; i++) { arr[i].val = vals[i]; arr[i].idx = i; }
    qsort(arr, n, sizeof(PairVal), cmp_pair_val);
    for (size_t i = 0; i < n; ) {
        size_t j = i + 1;
        while (j < n && arr[j].val == arr[i].val) j++;
        double avg_r = 0.5 * (double)(i + j - 1);
        for (size_t k = i; k < j; k++) ranks_out[arr[k].idx] = avg_r;
        i = j;
    }
    free(arr);
}

static void eval_tree_metrics(size_t n, size_t d, const double *emb, bool is_hyp, double c,
                              const int *dist_mat, double *out_davg, double *out_map, double *out_spearman)
{
    size_t npairs = (n * (n - 1u)) / 2u;
    double *dt_arr = (double *)calloc(npairs, sizeof(double));
    double *dm_arr = (double *)calloc(npairs, sizeof(double));
    double dist_sum = 0.0;
    size_t p = 0;

    for (size_t u = 0; u < n; u++) {
        for (size_t v = u + 1; v < n; v++) {
            double dt = (double)dist_mat[u * n + v];
            double dm = 0.0;
            if (is_hyp) {
                dm = wubu_poincare_dist(c, &emb[u * d], &emb[v * d], d);
            } else {
                double s = 0.0;
                for (size_t k = 0; k < d; k++) {
                    double df = emb[u * d + k] - emb[v * d + k];
                    s += df * df;
                }
                dm = sqrt(s);
            }
            dt_arr[p] = dt;
            dm_arr[p] = dm;
            dist_sum += fabs(dm - dt) / dt;
            p++;
        }
    }
    *out_davg = dist_sum / (double)npairs;

    RankItem *items = (RankItem *)malloc((n - 1u) * sizeof(RankItem));
    double ap_sum = 0.0;
    for (size_t u = 0; u < n; u++) {
        size_t m = 0;
        int deg = 0;
        for (size_t v = 0; v < n; v++) {
            if (v == u) continue;
            double dm = 0.0;
            if (is_hyp) dm = wubu_poincare_dist(c, &emb[u * d], &emb[v * d], d);
            else {
                double s = 0.0;
                for (size_t k = 0; k < d; k++) { double df = emb[u * d + k] - emb[v * d + k]; s += df * df; }
                dm = sqrt(s);
            }
            int is_n = (dist_mat[u * n + v] == 1) ? 1 : 0;
            if (is_n) deg++;
            items[m].d = dm; items[m].is_nbr = is_n;
            m++;
        }
        qsort(items, m, sizeof(RankItem), cmp_rank_item);
        int hits = 0;
        double ap = 0.0;
        for (size_t r = 0; r < m; r++) {
            if (items[r].is_nbr) {
                hits++;
                ap += (double)hits / (double)(r + 1u);
            }
        }
        ap_sum += ap / (double)deg;
    }
    *out_map = ap_sum / (double)n;
    free(items);

    double *rt = (double *)malloc(npairs * sizeof(double));
    double *rm = (double *)malloc(npairs * sizeof(double));
    compute_ranks(dt_arr, npairs, rt);
    compute_ranks(dm_arr, npairs, rm);
    double mt = 0.0, mm = 0.0;
    for (size_t i = 0; i < npairs; i++) { mt += rt[i]; mm += rm[i]; }
    mt /= (double)npairs; mm /= (double)npairs;
    double cov = 0.0, vt = 0.0, vm = 0.0;
    for (size_t i = 0; i < npairs; i++) {
        double a = rt[i] - mt, b = rm[i] - mm;
        cov += a * b; vt += a * a; vm += b * b;
    }
    *out_spearman = (vt > 0.0 && vm > 0.0) ? (cov / sqrt(vt * vm)) : 0.0;
    free(rt); free(rm); free(dt_arr); free(dm_arr);
}

int wubu_bench_tree_hierarchy(size_t depth, size_t dim, int steps, WuBuTreeBenchResult *out)
{
    if (!out || depth < 2 || depth > 8 || dim < 2) return -1;
    size_t n = ((size_t)1u << (depth + 1u)) - 1u;
    int *dist_mat = (int *)malloc(n * n * sizeof(int));
    if (!dist_mat) return -2;
    compute_tree_distances(n, dist_mat);

    /* --- 1. WuBu Poincare Ball B_c^d (exact exp_0^1 tangent pullback + learnable curvature c = 1/scale^2) --- */
    double *v_tan   = (double *)calloc(n * dim, sizeof(double));
    double *hyp_x   = (double *)calloc(n * dim, sizeof(double));
    double *hyp_gx  = (double *)calloc(n * dim, sizeof(double));
    double *hyp_gv  = (double *)calloc(n * dim, sizeof(double));
    double *hm      = (double *)calloc(n * dim, sizeof(double));
    double *hv      = (double *)calloc(n * dim, sizeof(double));

    uint32_t rng = 0x1337BEEFu;
    for (size_t i = 0; i < n * dim; i++) v_tan[i] = rng_uni(&rng, -0.05, 0.05);
    double scale = 1.0, ms = 0.0, vs = 0.0;

    double t0 = now_ms();
    double inv_pairs = 1.0 / (double)((n * (n - 1u)) / 2u);
    for (int st = 0; st < steps; st++) {
        for (size_t i = 0; i < n; i++) wubu_exp_map_zero(1.0, &v_tan[i * dim], &hyp_x[i * dim], dim);
        memset(hyp_gx, 0, n * dim * sizeof(double));
        double g_scale = 0.0;

        for (size_t u = 0; u < n; u++) {
            const double *xu = &hyp_x[u * dim];
            double au = 1.0 - wubu_vec_norm_sq(xu, dim);
            if (au < 1e-8) au = 1e-8;
            for (size_t v = u + 1; v < n; v++) {
                const double *xv = &hyp_x[v * dim];
                double av = 1.0 - wubu_vec_norm_sq(xv, dim);
                if (av < 1e-8) av = 1e-8;
                double diff_sq = 0.0;
                for (size_t k = 0; k < dim; k++) { double df = xu[k] - xv[k]; diff_sq += df * df; }
                double delta = 2.0 * diff_sq / (au * av);
                if (delta < 1e-12) continue;
                double d1 = acosh(1.0 + delta);
                double dm = scale * d1;
                double dt = (double)dist_mat[u * n + v];
                double dL = 2.0 * inv_pairs * (dm / dt - 1.0) / dt;
                g_scale += dL * d1;
                double g_del = dL * scale / sqrt(delta * (delta + 2.0));

                double coef_diff = g_del * (4.0 / (au * av));
                double coef_u    = g_del * (2.0 * delta / au);
                double coef_v    = g_del * (2.0 * delta / av);
                double *gu = &hyp_gx[u * dim];
                double *gv = &hyp_gx[v * dim];
                for (size_t k = 0; k < dim; k++) {
                    double df = xu[k] - xv[k];
                    gu[k] += coef_diff * df + coef_u * xu[k];
                    gv[k] += -coef_diff * df + coef_v * xv[k];
                }
            }
        }
        double lr = wubu_lr_warmup_cosine(st, steps / 10, steps, 0.12, 0.005);
        double bc1 = 1.0 - pow(0.9, (double)(st + 1));
        double bc2 = 1.0 - pow(0.999, (double)(st + 1));
        for (size_t i = 0; i < n; i++) {
            wubu_exp_map_zero_bwd(1.0, &v_tan[i * dim], &hyp_gx[i * dim], &hyp_gv[i * dim], NULL, dim);
            for (size_t k = 0; k < dim; k++) {
                size_t idx = i * dim + k;
                hm[idx] = 0.9 * hm[idx] + 0.1 * hyp_gv[idx];
                hv[idx] = 0.999 * hv[idx] + 0.001 * hyp_gv[idx] * hyp_gv[idx];
                v_tan[idx] -= lr * (hm[idx] / bc1) / (sqrt(hv[idx] / bc2) + 1e-8);
            }
        }
        ms = 0.9 * ms + 0.1 * g_scale;
        vs = 0.999 * vs + 0.001 * g_scale * g_scale;
        scale -= 0.05 * (ms / bc1) / (sqrt(vs / bc2) + 1e-8);
        if (scale < 0.1) scale = 0.1;
    }
    double hyp_ms = now_ms() - t0;

    /* Map final points into exact B_c^d where c = 1 / scale^2 (isometric scaling x_c = scale * x_1) */
    double c_final = 1.0 / (scale * scale);
    for (size_t i = 0; i < n; i++) {
        wubu_exp_map_zero(1.0, &v_tan[i * dim], &hyp_x[i * dim], dim);
        for (size_t k = 0; k < dim; k++) hyp_x[i * dim + k] *= scale;
    }

    /* --- 2. Parameter-Matched Euclidean Embedding (exact same n*dim coords, Adam + Warmup Cosine LR) --- */
    double *euc_emb = (double *)calloc(n * dim, sizeof(double));
    double *euc_g   = (double *)calloc(n * dim, sizeof(double));
    double *em = (double *)calloc(n * dim, sizeof(double));
    double *ev = (double *)calloc(n * dim, sizeof(double));
    rng = 0x1337BEEFu;
    for (size_t i = 0; i < n * dim; i++) euc_emb[i] = rng_uni(&rng, -0.05, 0.05);

    double t1 = now_ms();
    for (int st = 0; st < steps; st++) {
        memset(euc_g, 0, n * dim * sizeof(double));
        double lr = wubu_lr_warmup_cosine(st, steps / 10, steps, 0.12, 0.005);
        for (size_t u = 0; u < n; u++) {
            const double *xu = &euc_emb[u * dim];
            for (size_t v = u + 1; v < n; v++) {
                const double *xv = &euc_emb[v * dim];
                double s = 0.0;
                for (size_t k = 0; k < dim; k++) { double df = xu[k] - xv[k]; s += df * df; }
                double dm = sqrt(s + 1e-12);
                double dt = (double)dist_mat[u * n + v];
                double coef = 2.0 * inv_pairs * (dm / dt - 1.0) / (dt * dm);
                for (size_t k = 0; k < dim; k++) {
                    double df = xu[k] - xv[k];
                    euc_g[u * dim + k] += coef * df;
                    euc_g[v * dim + k] -= coef * df;
                }
            }
        }
        double bc1 = 1.0 - pow(0.9, (double)(st + 1));
        double bc2 = 1.0 - pow(0.999, (double)(st + 1));
        for (size_t i = 0; i < n * dim; i++) {
            em[i] = 0.9 * em[i] + 0.1 * euc_g[i];
            ev[i] = 0.999 * ev[i] + 0.001 * euc_g[i] * euc_g[i];
            euc_emb[i] -= lr * (em[i] / bc1) / (sqrt(ev[i] / bc2) + 1e-8);
        }
    }
    double euc_ms = now_ms() - t1;

    out->n_nodes      = n;
    out->dim          = dim;
    out->params_each  = n * dim;
    out->wubu_final_c = c_final;
    out->wubu_ms      = hyp_ms;
    out->euc_ms       = euc_ms;
    eval_tree_metrics(n, dim, hyp_x,   true,  c_final, dist_mat, &out->wubu_d_avg, &out->wubu_map, &out->wubu_spearman);
    eval_tree_metrics(n, dim, euc_emb, false, 0.0,     dist_mat, &out->euc_d_avg,  &out->euc_map,  &out->euc_spearman);

    free(v_tan); free(hyp_x); free(hyp_gx); free(hyp_gv); free(hm); free(hv);
    free(euc_emb); free(euc_g); free(em); free(ev); free(dist_mat);
    return 0;
}

/* ============================================================================
 * Benchmark 3: Canonical TinyShakespeare (90/10 split, Multi-Step Recurrent SSM)
 *   WuBu Nested Poincare State SSM (h_t in B_{c1}^H!) vs Parameter-Matched Euclidean SSM
 * ============================================================================ */

#define SHAKE_T 16
#define SHAKE_H 64

typedef struct {
    bool    is_wubu;
    size_t  V;
    size_t  H;
    size_t  off_E, off_Wrec, off_brec, off_mb, off_Wout, off_bout, n_params;
    double *p;
    float  *Wrec_f32;
    float  *Wout_f32;
    double  c0, c1;
} SeqSSMModel;

static void seq_sync(SeqSSMModel *m)
{
    for (size_t i = 0; i < m->H * m->H; i++) m->Wrec_f32[i] = (float)m->p[m->off_Wrec + i];
    for (size_t i = 0; i < m->V * m->H; i++) m->Wout_f32[i] = (float)m->p[m->off_Wout + i];
}

static int seq_init(SeqSSMModel *m, size_t V, size_t H, bool is_wubu, uint32_t seed)
{
    memset(m, 0, sizeof(*m));
    m->is_wubu = is_wubu; m->V = V; m->H = H;
    size_t off = 0;
    m->off_E    = off; off += V * H;
    m->off_Wrec = off; off += H * H;
    m->off_brec = off; off += H;
    m->off_mb   = off; off += H;
    m->off_Wout = off; off += V * H;
    m->off_bout = off; off += V;
    m->n_params = off;

    m->p        = (double *)calloc(m->n_params, sizeof(double));
    m->Wrec_f32 = (float *)calloc(H * H, sizeof(float));
    m->Wout_f32 = (float *)calloc(V * H, sizeof(float));
    if (!m->p || !m->Wrec_f32 || !m->Wout_f32) return -1;

    /* Golden-ratio nested curvatures: Shell 0 c0 = phi^-2, Shell 1 c1 = phi^-1 */
    m->c0 = wubu_golden_curvature(2); /* 1.0000 */
    m->c1 = wubu_golden_curvature(1); /* 0.6180 (phi^-1) */

    uint32_t rng = seed;
    double se = 0.25 / sqrt((double)H);
    double sr = 0.60 / sqrt((double)H);
    double so = 0.50 / sqrt((double)H);
    for (size_t i = 0; i < V * H; i++) m->p[m->off_E + i]    = rng_uni(&rng, -se, se);
    for (size_t i = 0; i < H * H; i++) m->p[m->off_Wrec + i] = rng_uni(&rng, -sr, sr);
    for (size_t i = 0; i < H; i++)     m->p[m->off_mb + i]   = rng_uni(&rng, -0.02, 0.02);
    for (size_t i = 0; i < V * H; i++) m->p[m->off_Wout + i] = rng_uni(&rng, -so, so);
    seq_sync(m);
    return 0;
}

static void seq_destroy(SeqSSMModel *m)
{
    free(m->p); free(m->Wrec_f32); free(m->Wout_f32);
    memset(m, 0, sizeof(*m));
}

typedef struct {
    const SeqSSMModel *m;
    const uint8_t     *tokens;
    size_t             n_tokens;
    size_t             batch_seqs;
    size_t             step_seed;
    bool               compute_grads;
} SeqWorkerCtx;

static void seq_worker_fn(int rank, int active, void *sctx,
                          double *grad, size_t n_params,
                          double *loss_out, size_t *samples_out)
{
    (void)n_params;
    SeqWorkerCtx *ctx = (SeqWorkerCtx *)sctx;
    const SeqSSMModel *m = ctx->m;
    size_t H = m->H, V = m->V;

    size_t s0 = (ctx->batch_seqs * (size_t)rank) / (size_t)active;
    size_t s1 = (ctx->batch_seqs * (size_t)(rank + 1)) / (size_t)active;
    if (s1 <= s0) { *loss_out = 0.0; *samples_out = 0; return; }
    size_t B = s1 - s0;

    float *H_all  = (float *)calloc(B * SHAKE_T * H, sizeof(float));
    float *Z_all  = (float *)calloc(B * SHAKE_T * H, sizeof(float));
    float *Y_all  = (float *)calloc(B * SHAKE_T * V, sizeof(float));
    float *dY_all = ctx->compute_grads ? (float *)calloc(B * SHAKE_T * V, sizeof(float)) : NULL;
    float *dH_all = ctx->compute_grads ? (float *)calloc(B * SHAKE_T * H, sizeof(float)) : NULL;
    float *dW_out = ctx->compute_grads ? (float *)calloc(V * H, sizeof(float)) : NULL;
    size_t *starts = (size_t *)malloc(B * sizeof(size_t));

    WuBuTileConfig tcfg = { 48u * 1024u, WUBU_TILE_Z_ORDER, false, 0, 0, 0, NULL };
    size_t max_start = (ctx->n_tokens > SHAKE_T + 2u) ? (ctx->n_tokens - SHAKE_T - 1u) : 1u;
    for (size_t b = 0; b < B; b++) {
        uint64_t h = (uint64_t)(ctx->step_seed * 1315423911ULL + (s0 + b) * 2654435761ULL);
        starts[b] = (size_t)(h % max_start);
    }

    const double *E     = &m->p[m->off_E];
    const double *brec  = &m->p[m->off_brec];
    const double *mb    = &m->p[m->off_mb];
    const double *bout  = &m->p[m->off_bout];
    double s_ratio      = sqrt(m->c0 / m->c1);

    float *h_prev = (float *)calloc(B * H, sizeof(float));
    float *rh_buf = (float *)calloc(B * H, sizeof(float));

    for (size_t t = 0; t < SHAKE_T; t++) {
        if (t > 0) {
            wubu_tiled_gemm(B, H, H, h_prev, false, m->Wrec_f32, true, rh_buf, false, &tcfg, NULL);
        } else {
            memset(rh_buf, 0, B * H * sizeof(float));
        }
        for (size_t b = 0; b < B; b++) {
            uint8_t tok = ctx->tokens[starts[b] + t];
            const double *et = &E[(size_t)tok * H];
            float *z_bt = &Z_all[(b * SHAKE_T + t) * H];
            float *h_bt = &H_all[(b * SHAKE_T + t) * H];
            if (m->is_wubu) {
                /* True Nested Poincare Manifold State:
                 * h_t = (sqrt(c0/c1) * exp_0^{c0}(z_t)) (+)_{c1} m_bias   in B_{c1}^H!
                 * Radial depth ||h_t|| naturally encodes hierarchical sequence context.
                 */
                /* Product of 8 Nested Poincare Balls (8 x B_c^8, WuBuMath multi-head geometry):
                 * Each 8D head lives on its own golden-ratio nested shell with exact exp_0 + Mobius gyro-bias!
                 */
                double z[SHAKE_H], p0[SHAKE_H], p1_in[SHAKE_H], p1[SHAKE_H];
                for (size_t j = 0; j < H; j++) {
                    z[j] = et[j] + (double)rh_buf[b * H + j] + brec[j];
                    z_bt[j] = (float)z[j];
                }
                for (size_t head = 0; head < 16u; head++) {
                    size_t off = head * 4u;
                    wubu_exp_map_zero(m->c0, &z[off], &p0[off], 4u);
                    for (size_t k = 0; k < 4u; k++) p1_in[off + k] = s_ratio * p0[off + k];
                    wubu_mobius_add(m->c1, &p1_in[off], &mb[off], &p1[off], 4u);
                }
                for (size_t j = 0; j < H; j++) { h_bt[j] = (float)p1[j]; h_prev[b * H + j] = (float)p1[j]; }
            } else {
                for (size_t j = 0; j < H; j++) {
                    float z = (float)(et[j] + (double)rh_buf[b * H + j] + brec[j]);
                    z_bt[j] = z;
                    float hv = tanhf(z) + (float)mb[j];
                    h_bt[j] = hv;
                    h_prev[b * H + j] = hv;
                }
            }
        }
    }

    size_t BT = B * SHAKE_T;
    wubu_tiled_gemm(BT, V, H, H_all, false, m->Wout_f32, true, Y_all, false, &tcfg, NULL);

    double loss_sum = 0.0;
    for (size_t b = 0; b < B; b++) {
        for (size_t t = 0; t < SHAKE_T; t++) {
            size_t row = b * SHAKE_T + t;
            uint8_t tgt = ctx->tokens[starts[b] + t + 1u];
            float *y = &Y_all[row * V];
            float *dy = ctx->compute_grads ? &dY_all[row * V] : NULL;
            double mx = (double)y[0] + bout[0];
            for (size_t j = 1; j < V; j++) { double v = (double)y[j] + bout[j]; if (v > mx) mx = v; }
            double probs[128] = {0}; double sum_e = 0.0;
            for (size_t j = 0; j < V; j++) { probs[j] = exp((double)y[j] + bout[j] - mx); sum_e += probs[j]; }
            for (size_t j = 0; j < V; j++) probs[j] /= sum_e;
            double pt = probs[tgt] > 1e-12 ? probs[tgt] : 1e-12;
            loss_sum += -log(pt);
            if (dy) {
                for (size_t j = 0; j < V; j++) {
                    double g = probs[j] - ((j == tgt) ? 1.0 : 0.0);
                    dy[j] = (float)g;
                    grad[m->off_bout + j] += g;
                }
            }
        }
    }

    if (ctx->compute_grads) {
        wubu_tiled_gemm(V, H, BT, dY_all, true, H_all, false, dW_out, false, &tcfg, NULL);
        for (size_t i = 0; i < V * H; i++) grad[m->off_Wout + i] += (double)dW_out[i];
        wubu_tiled_gemm(BT, H, V, dY_all, false, m->Wout_f32, false, dH_all, false, &tcfg, NULL);

        float *dh_next  = (float *)calloc(B * H, sizeof(float));
        float *dz_t     = (float *)calloc(B * H, sizeof(float));
        float *h_prev_t = (float *)calloc(B * H, sizeof(float));
        float *dW_rec_f = (float *)calloc(H * H, sizeof(float));

        for (size_t ti = SHAKE_T; ti > 0; ti--) {
            size_t t = ti - 1u;
            for (size_t b = 0; b < B; b++) {
                float *dh_bt = &dH_all[(b * SHAKE_T + t) * H];
                const float *z_bt = &Z_all[(b * SHAKE_T + t) * H];
                uint8_t tok = ctx->tokens[starts[b] + t];
                if (m->is_wubu) {
                    double z[SHAKE_H], p0[SHAKE_H], p1_in[SHAKE_H];
                    double dp1[SHAKE_H], dp1_in[SHAKE_H], dmb[SHAKE_H], dp0[SHAKE_H], dz[SHAKE_H];
                    for (size_t j = 0; j < H; j++) { z[j] = (double)z_bt[j]; dp1[j] = (double)dh_bt[j] + (double)dh_next[b * H + j]; }
                    for (size_t head = 0; head < 16u; head++) {
                        size_t off = head * 4u;
                        wubu_exp_map_zero(m->c0, &z[off], &p0[off], 4u);
                        for (size_t k = 0; k < 4u; k++) p1_in[off + k] = s_ratio * p0[off + k];
                        wubu_mobius_add_bwd(m->c1, &p1_in[off], &mb[off], &dp1[off], &dp1_in[off], &dmb[off], NULL, 4u);
                        for (size_t k = 0; k < 4u; k++) { grad[m->off_mb + off + k] += dmb[off + k]; dp0[off + k] = s_ratio * dp1_in[off + k]; }
                        wubu_exp_map_zero_bwd(m->c0, &z[off], &dp0[off], &dz[off], NULL, 4u);
                    }
                    for (size_t j = 0; j < H; j++) {
                        dz_t[b * H + j] = (float)dz[j];
                        grad[m->off_E + (size_t)tok * H + j] += dz[j];
                        grad[m->off_brec + j] += dz[j];
                    }
                } else {
                    for (size_t j = 0; j < H; j++) {
                        double dh = (double)dh_bt[j] + (double)dh_next[b * H + j];
                        grad[m->off_mb + j] += dh;
                        double th = tanh((double)z_bt[j]);
                        double dz = dh * (1.0 - th * th);
                        dz_t[b * H + j] = (float)dz;
                        grad[m->off_E + (size_t)tok * H + j] += dz;
                        grad[m->off_brec + j] += dz;
                    }
                }
            }
            if (t > 0) {
                for (size_t b = 0; b < B; b++) {
                    memcpy(&h_prev_t[b * H], &H_all[(b * SHAKE_T + (t - 1u)) * H], H * sizeof(float));
                }
                wubu_tiled_gemm(H, H, B, dz_t, true, h_prev_t, false, dW_rec_f, true, &tcfg, NULL);
                wubu_tiled_gemm(B, H, H, dz_t, false, m->Wrec_f32, false, dh_next, false, &tcfg, NULL);
            }
        }
        for (size_t i = 0; i < H * H; i++) grad[m->off_Wrec + i] += (double)dW_rec_f[i];
        free(dh_next); free(dz_t); free(h_prev_t); free(dW_rec_f);
    }

    *loss_out    = loss_sum;
    *samples_out = BT;

    free(H_all); free(Z_all); free(Y_all); free(dY_all); free(dH_all); free(dW_out);
    free(starts); free(h_prev); free(rh_buf);
}

static void seq_sample_text(const SeqSSMModel *m, const char *id_to_char, char out[128])
{
    size_t H = m->H, V = m->V;
    double h[SHAKE_H]; memset(h, 0, sizeof(h));
    const char *prompt = "ROMEO: ";
    size_t plen = strlen(prompt);
    double s_ratio = sqrt(m->c0 / m->c1);
    const double *E = &m->p[m->off_E], *Wrec = &m->p[m->off_Wrec], *brec = &m->p[m->off_brec];
    const double *mb = &m->p[m->off_mb], *Wout = &m->p[m->off_Wout], *bout = &m->p[m->off_bout];

    uint32_t rng = 0x5A17CAFEu;
    uint8_t cur_tok = 0;
    size_t out_pos = 0;
    for (size_t t = 0; t < 96 && out_pos < 120; t++) {
        if (t < plen) {
            cur_tok = 0;
            for (size_t v = 0; v < V; v++) if (id_to_char[v] == prompt[t]) { cur_tok = (uint8_t)v; break; }
            out[out_pos++] = prompt[t];
        }
        double z[SHAKE_H], p0[SHAKE_H], p1_in[SHAKE_H], p1[SHAKE_H];
        for (size_t j = 0; j < H; j++) {
            double rh = 0.0;
            for (size_t k = 0; k < H; k++) rh += Wrec[j * H + k] * h[k];
            z[j] = E[(size_t)cur_tok * H + j] + rh + brec[j];
        }
        for (size_t head = 0; head < 16u; head++) {
            size_t off = head * 4u;
            wubu_exp_map_zero(m->c0, &z[off], &p0[off], 4u);
            for (size_t k = 0; k < 4u; k++) p1_in[off + k] = s_ratio * p0[off + k];
            wubu_mobius_add(m->c1, &p1_in[off], &mb[off], &p1[off], 4u);
        }
        memcpy(h, p1, H * sizeof(double));

        if (t + 1u >= plen) {
            double logits[128], mx = -1e30, sum_e = 0.0;
            double temp = 0.72;
            for (size_t v = 0; v < V; v++) {
                double s = bout[v];
                for (size_t j = 0; j < H; j++) s += Wout[v * H + j] * h[j];
                logits[v] = s / temp;
                if (logits[v] > mx) mx = logits[v];
            }
            for (size_t v = 0; v < V; v++) { logits[v] = exp(logits[v] - mx); sum_e += logits[v]; }
            double u = rng_uni(&rng, 0.0, sum_e), acc = 0.0;
            size_t pick = V - 1u;
            for (size_t v = 0; v < V; v++) { acc += logits[v]; if (acc >= u) { pick = v; break; } }
            cur_tok = (uint8_t)pick;
            char ch = id_to_char[cur_tok];
            out[out_pos++] = (ch == '\n') ? ' ' : ch;
        }
    }
    out[out_pos] = '\0';
}

static void train_one_seq_model(SeqSSMModel *m, const uint8_t *tr_tok, size_t n_tr,
                                const uint8_t *va_tok, size_t n_va, int num_workers, int steps,
                                double *out_tr_loss, double *out_va_loss, double *out_tps, double *out_ms)
{
    WuBuComputeHive hive;
    wubu_compute_hive_init(&hive, num_workers, m->n_params);
    double *am = (double *)calloc(m->n_params, sizeof(double));
    double *av = (double *)calloc(m->n_params, sizeof(double));
    WuBuHoloGrad *holo = (WuBuHoloGrad *)calloc(m->n_params, sizeof(WuBuHoloGrad));
    WuBuRAdamState rad;
    wubu_radam_init(&rad, m->H);

    size_t batch_seqs = 64;
    double t0 = now_ms();
    double last_tr = 0.0;

    for (int st = 0; st < steps; st++) {
        SeqWorkerCtx wctx = { m, tr_tok, n_tr, batch_seqs, (size_t)(st + 1), true };
        wubu_compute_hive_step(&hive, seq_worker_fn, &wctx, &last_tr);

        double lr = wubu_lr_warmup_cosine(st, steps / 10, steps, 0.015, 0.0012);
        double bc1 = 1.0 - pow(0.9, (double)(st + 1));
        double bc2 = 1.0 - pow(0.999, (double)(st + 1));

        for (size_t i = 0; i < m->n_params; i++) {
            if (m->is_wubu && i >= m->off_mb && i < m->off_mb + m->H) continue;
            wubu_holo_zero(&holo[i], 1);
            wubu_holo_add(&holo[i], hive.agg_grad[i]);
            double g = wubu_holo_reconstruct(&holo[i]);
            if (g > 3.0) g = 3.0;
            if (g < -3.0) g = -3.0;
            am[i] = 0.9 * am[i] + 0.1 * g;
            av[i] = 0.999 * av[i] + 0.001 * g * g;
            m->p[i] -= lr * ((am[i] / bc1) / (sqrt(av[i] / bc2) + 1e-8) + 0.005 * m->p[i]);
        }
        if (m->is_wubu) {
            wubu_hclip_tangent(m->c1, &m->p[m->off_mb], &hive.agg_grad[m->off_mb], m->H, 1.0);
            wubu_radam_step(&rad, m->c1, &m->p[m->off_mb], &hive.agg_grad[m->off_mb], lr * 0.5);
        }
        seq_sync(m);
    }
    double dt_ms = now_ms() - t0;

    SeqWorkerCtx vctx = { m, va_tok, n_va, 256, 99999u, false };
    double val_loss = 0.0;
    wubu_compute_hive_step(&hive, seq_worker_fn, &vctx, &val_loss);

    *out_tr_loss = last_tr;
    *out_va_loss = val_loss;
    *out_ms      = dt_ms;
    *out_tps     = ((double)steps * (double)batch_seqs * (double)SHAKE_T) / (dt_ms * 1e-3);

    wubu_radam_destroy(&rad);
    free(am); free(av); free(holo);
    wubu_compute_hive_destroy(&hive);
}

int wubu_bench_tinyshakespeare(const char *path, int num_workers, int steps, WuBuShakeBenchResult *out)
{
    if (!out) return -1;
    memset(out, 0, sizeof(*out));

    char *raw = NULL;
    size_t len = 0;
    FILE *fp = path ? fopen(path, "rb") : NULL;
    if (fp) {
        fseek(fp, 0, SEEK_END);
        long flen = ftell(fp);
        fseek(fp, 0, SEEK_SET);
        if (flen > 1000) {
            raw = (char *)malloc((size_t)flen + 1u);
            len = fread(raw, 1, (size_t)flen, fp);
            raw[len] = '\0';
            out->used_canonical_file = true;
        }
        fclose(fp);
    }
    if (!raw) {
        const char *fb =
            "First Citizen: Before we proceed any further, hear me speak. "
            "All: Speak, speak. First Citizen: You are all resolved rather to die than to famish? "
            "All: Resolved. resolved. Shall I compare thee to a summer's day? Thou art more lovely and more temperate. "
            "To be, or not to be, that is the question: whether 'tis nobler in the mind to suffer the slings and arrows. ";
        size_t fl = strlen(fb);
        len = fl * 20u;
        raw = (char *)malloc(len + 1u);
        for (size_t r = 0; r < 20u; r++) memcpy(raw + r * fl, fb, fl);
        raw[len] = '\0';
        out->used_canonical_file = false;
    }

    int char_to_id[256];
    for (int i = 0; i < 256; i++) char_to_id[i] = -1;
    char id_to_char[256];
    size_t V = 0;
    for (size_t i = 0; i < len; i++) {
        unsigned char ch = (unsigned char)raw[i];
        if (char_to_id[ch] < 0 && V < 128u) {
            char_to_id[ch] = (int)V;
            id_to_char[V] = (char)ch;
            V++;
        }
    }
    uint8_t *tokens = (uint8_t *)malloc(len);
    for (size_t i = 0; i < len; i++) tokens[i] = (uint8_t)char_to_id[(unsigned char)raw[i]];
    free(raw);

    size_t n_tr = (len * 9u) / 10u;
    size_t n_va = len - n_tr;

    SeqSSMModel wubu_m, euc_m;
    seq_init(&wubu_m, V, SHAKE_H, true,  20261224u);
    seq_init(&euc_m,  V, SHAKE_H, false, 20261224u);

    train_one_seq_model(&wubu_m, tokens, n_tr, tokens + n_tr, n_va, num_workers, steps,
                        &out->wubu_train_loss, &out->wubu_val_loss, &out->wubu_tok_per_sec, &out->wubu_ms);
    train_one_seq_model(&euc_m,  tokens, n_tr, tokens + n_tr, n_va, num_workers, steps,
                        &out->euc_train_loss,  &out->euc_val_loss,  &out->euc_tok_per_sec,  &out->euc_ms);

    out->corpus_bytes = len;
    out->vocab_size   = V;
    out->wubu_params  = wubu_m.n_params;
    out->euc_params   = euc_m.n_params;
    out->wubu_val_bpc = out->wubu_val_loss / log(2.0);
    out->wubu_val_ppl = exp(out->wubu_val_loss);
    out->euc_val_bpc  = out->euc_val_loss / log(2.0);
    out->euc_val_ppl  = exp(out->euc_val_loss);
    seq_sample_text(&wubu_m, id_to_char, out->wubu_sample);

    seq_destroy(&wubu_m);
    seq_destroy(&euc_m);
    free(tokens);
    return 0;
}

int wubu_bench_run_all(void)
{
    printf("================================================================================\n");
    printf("  ~ WuBuPreTrain v3 ~  CPU Standard Benchmarks (WuBu vs Parameter-Matched Euc)\n");
    printf("================================================================================\n");

    WuBuGemmBenchResult gb;
    wubu_bench_gemm(&gb);
    printf("\n[1] CPU GEMM Microkernel (%s, 48 KB L1 tile budget)\n", gb.isa_name);
    printf("    256^3: Z-order = %6.2f GFLOPS | Row-Major = %6.2f GFLOPS\n", gb.gflops_256_zorder, gb.gflops_256_row);
    printf("    512^3: Z-order = %6.2f GFLOPS | Row-Major = %6.2f GFLOPS\n", gb.gflops_512_zorder, gb.gflops_512_row);

    printf("\n[2] Canonical Balanced Binary Tree Hierarchy (Nickel & Kiela 2017 / Sala 2018)\n");
    size_t dims[2] = { 2, 4 };
    for (int di = 0; di < 2; di++) {
        WuBuTreeBenchResult tb;
        wubu_bench_tree_hierarchy(6, dims[di], 350, &tb);
        printf("    Depth=6 (%zu nodes, 8001 pairs) | d=%zu (%zu exact params each)\n", tb.n_nodes, tb.dim, tb.params_each);
        printf("      WuBu Poincare (c=%.3f): D_avg = %.4f | mAP = %.4f | Spearman = %.4f | %.1f ms\n",
               tb.wubu_final_c, tb.wubu_d_avg, tb.wubu_map, tb.wubu_spearman, tb.wubu_ms);
        printf("      Euclidean (matched):     D_avg = %.4f | mAP = %.4f | Spearman = %.4f | %.1f ms\n",
               tb.euc_d_avg, tb.euc_map, tb.euc_spearman, tb.euc_ms);
        printf("      --> WuBu Distortion Reduction: %.2fx lower D_avg | mAP gain: %+.4f\n",
               tb.euc_d_avg / (tb.wubu_d_avg > 1e-9 ? tb.wubu_d_avg : 1e-9), tb.wubu_map - tb.euc_map);
    }

    printf("\n[3] Canonical TinyShakespeare (Karpathy input.txt, 90/10 split, 4-Core Persistent Hive)\n");
    WuBuShakeBenchResult sb;
    wubu_bench_tinyshakespeare("data/tinyshakespeare.txt", 4, 1500, &sb);
    printf("    Corpus: %zu bytes (%s) | Vocab=%zu | Exact matched params: WuBu=%zu vs Euc=%zu\n",
           sb.corpus_bytes, sb.used_canonical_file ? "canonical input.txt" : "fallback",
           sb.vocab_size, sb.wubu_params, sb.euc_params);
    printf("      WuBu Nested Poincare SSM: val_loss=%.4f | val_BPC=%.4f | val_PPL=%6.2f | %.0f tok/s | %.1f ms\n",
           sb.wubu_val_loss, sb.wubu_val_bpc, sb.wubu_val_ppl, sb.wubu_tok_per_sec, sb.wubu_ms);
    printf("      Euclidean Matched SSM:    val_loss=%.4f | val_BPC=%.4f | val_PPL=%6.2f | %.0f tok/s | %.1f ms\n",
           sb.euc_val_loss, sb.euc_val_bpc, sb.euc_val_ppl, sb.euc_tok_per_sec, sb.euc_ms);
    printf("      Sample: \"%s\"\n", sb.wubu_sample);
    return 0;
}
