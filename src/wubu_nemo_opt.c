/*
 * wubu_nemo_opt.c -- NVIDIA-NeMo SLERM Lane 1: Riemannian Muon / Newton-Schulz
 * tangent-space orthogonalization, Automodel atomic shell sharding, Run
 * manifest, warm-start `.wubu` named-tensor state, and the live training
 * driver used by `wubu_fast --nemo-opt`.
 *
 * Pure C11.  All geometry comes from the shared Poincare-ball primitives in
 * wubu_riemann_opt.c; no manifold constant or optimizer hyperparameter is
 * baked in here.
 */
#include "wubu_nemo_opt.h"

#include <float.h>
#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "wubu_opt.h"

/* ======================================================================== */
/* Small numeric + IO helpers                                               */
/* ======================================================================== */

static int nemo_finite_vec(const double *v, size_t n)
{
    for (size_t i = 0; i < n; i++)
        if (!isfinite(v[i])) return 0;
    return 1;
}

static double nemo_norm2(const double *v, size_t n)
{
    double s = 0.0;
    for (size_t i = 0; i < n; i++) s += v[i] * v[i];
    return s;
}

#define NEMO_FNV_OFFSET 14695981039346656037ULL
#define NEMO_FNV_PRIME  1099511628211ULL

static uint64_t nemo_fnv_update(uint64_t h, const void *data, size_t len)
{
    const unsigned char *p = (const unsigned char *)data;
    for (size_t i = 0; i < len; i++) {
        h ^= (uint64_t)p[i];
        h *= NEMO_FNV_PRIME;
    }
    return h;
}

uint64_t wubu_nemo_fnv1a64(const void *data, size_t len)
{
    return nemo_fnv_update(NEMO_FNV_OFFSET, data, len);
}

/* Growable string builder with hard bounds.  Every JSON/tensor path uses it
 * so truncated output is always detected instead of silently produced. */
typedef struct {
    char  *buf;
    size_t cap;
    size_t len;
    int    overflow;
} NemoJson;

static void nemo_json_init(NemoJson *j, char *buf, size_t cap)
{
    j->buf = buf;
    j->cap = cap;
    j->len = 0;
    j->overflow = 0;
    if (buf && cap > 0) buf[0] = '\0';
}

static void nemo_json_printf(NemoJson *j, const char *fmt, ...)
    __attribute__((format(printf, 2, 3)));

static void nemo_json_printf(NemoJson *j, const char *fmt, ...)
{
    if (j->overflow || !j->buf || j->cap == 0) return;
    va_list ap;
    va_start(ap, fmt);
    int need = vsnprintf(j->buf + j->len, j->cap - j->len, fmt, ap);
    va_end(ap);
    if (need < 0) { j->overflow = 1; return; }
    if ((size_t)need >= j->cap - j->len) {
        j->overflow = 1;
        j->buf[j->cap - 1] = '\0';
        return;
    }
    j->len += (size_t)need;
}

static int nemo_atomic_write(const char *path, const char *data, size_t len)
{
    if (!path || !path[0] || !data) return -1;
    size_t plen = strlen(path);
    char *tmp = (char *)malloc(plen + 8u);
    if (!tmp) return -2;
    memcpy(tmp, path, plen);
    memcpy(tmp + plen, ".tmp", 5u);
    FILE *f = fopen(tmp, "wb");
    if (!f) { free(tmp); return -3; }
    int rc = 0;
    if (len > 0 && fwrite(data, 1u, len, f) != len) rc = -4;
    if (fclose(f) != 0 && rc == 0) rc = -5;
    if (rc == 0 && rename(tmp, path) != 0) rc = -6;
    if (rc != 0) remove(tmp);
    free(tmp);
    return rc;
}

/* ======================================================================== */
/* Newton-Schulz polar orthogonalization (tangent-space origin map)          */
/* ======================================================================== */

int wubu_nemo_newton_schulz(double *G, size_t rows, size_t cols,
                            int steps, double a, double b, double c, double eps)
{
    if (!G || rows == 0u || cols == 0u) return -1;
    if (rows > SIZE_MAX / cols) return -1;
    size_t mn = rows * cols;
    if (!nemo_finite_vec(G, mn)) return -3;
    if (!isfinite(a) || !isfinite(b) || !isfinite(c) || !isfinite(eps) || !(eps > 0.0))
        return -1;
    if (steps <= 0) return 0;

    double nrm = sqrt(nemo_norm2(G, mn));
    if (!isfinite(nrm)) return -3;
    /* `eps` is a pure divide-by-zero floor: once the Frobenius norm clears
     * it, normalize by the true norm so the polar map stays scale-invariant.
     * Adding eps into the denominator instead (the old prelude) pushed
     * small-norm inputs far below the Newton-Schulz singularity band and
     * silently produced a non-orthogonal matrix (NeMo Emerging-Optimizers
     * issue #229).  Below the floor the input is a documented no-op. */
    if (!(nrm > eps)) return 0;
    double inv_norm = 1.0 / nrm;

    /* Work on the smaller Gram orientation so the m x m products stay tiny. */
    const int transposed = (rows > cols);
    const size_t m = transposed ? cols : rows;
    const size_t n = transposed ? rows : cols;
    if (m > SIZE_MAX / m || n > SIZE_MAX / n) return -1;
    const size_t mm = m * m;
    if (mn > SIZE_MAX / 2u || mm > SIZE_MAX / 3u) return -1;
    if (2u * mn > SIZE_MAX - 3u * mm) return -1;
    size_t total = 2u * mn + 3u * mm;
    if (total > SIZE_MAX / sizeof(double)) return -1;

    double *buf = (double *)malloc(total * sizeof(double));
    if (!buf) return -2;
    double *X  = buf;
    double *Xn = X + mn;
    double *A  = Xn + mn;
    double *A2 = A + mm;
    double *B  = A2 + mm;

    if (transposed) {
        for (size_t r = 0; r < rows; r++)
            for (size_t k = 0; k < cols; k++)
                X[k * rows + r] = G[r * cols + k] * inv_norm;
    } else {
        for (size_t i = 0; i < mn; i++) X[i] = G[i] * inv_norm;
    }

    for (int it = 0; it < steps; it++) {
        for (size_t i = 0; i < m; i++) {
            for (size_t k = 0; k < m; k++) {
                double s = 0.0;
                for (size_t p = 0; p < n; p++) s += X[i * n + p] * X[k * n + p];
                A[i * m + k] = s;
            }
        }
        for (size_t i = 0; i < m; i++) {
            for (size_t k = 0; k < m; k++) {
                double s = 0.0;
                for (size_t p = 0; p < m; p++) s += A[i * m + p] * A[p * m + k];
                A2[i * m + k] = s;
            }
        }
        for (size_t i = 0; i < mm; i++) B[i] = b * A[i] + c * A2[i];
        for (size_t i = 0; i < m; i++) {
            for (size_t j = 0; j < n; j++) {
                double s = a * X[i * n + j];
                for (size_t k = 0; k < m; k++) s += B[i * m + k] * X[k * n + j];
                Xn[i * n + j] = s;
            }
        }
        double *swap = X;
        X = Xn;
        Xn = swap;
    }

    if (!nemo_finite_vec(X, mn)) {
        free(buf);
        return -3;
    }
    if (transposed) {
        for (size_t r = 0; r < rows; r++)
            for (size_t k = 0; k < cols; k++)
                G[r * cols + k] = X[k * rows + r];
    } else {
        memcpy(G, X, mn * sizeof(double));
    }
    free(buf);
    return 0;
}

double wubu_nemo_ortho_residual(const double *U, size_t rows, size_t cols)
{
    if (!U || rows == 0u || cols == 0u) return 0.0;
    if (rows > SIZE_MAX / cols || cols > SIZE_MAX / cols || rows > SIZE_MAX / rows)
        return 0.0;
    const int tall = (rows >= cols);
    const size_t m = tall ? cols : rows;
    const size_t k = tall ? rows : cols;
    double acc = 0.0;
    for (size_t i = 0; i < m; i++) {
        for (size_t j = 0; j < m; j++) {
            double s = 0.0;
            if (tall) {
                for (size_t r = 0; r < k; r++) s += U[r * cols + i] * U[r * cols + j];
            } else {
                for (size_t q = 0; q < k; q++) s += U[i * cols + q] * U[j * cols + q];
            }
            double t = s - ((i == j) ? 1.0 : 0.0);
            acc += t * t;
        }
    }
    return isfinite(acc) ? sqrt(acc) : DBL_MAX;
}

double wubu_nemo_spectral_norm(const double *G, size_t rows, size_t cols, int iters)
{
    if (!G || rows == 0u || cols == 0u) return 0.0;
    if (rows > SIZE_MAX / cols) return 0.0;
    if (!nemo_finite_vec(G, rows * cols)) return 0.0;
    if (iters <= 0) iters = 1;
    double *u = (double *)calloc(rows, sizeof(double));
    double *v = (double *)calloc(cols, sizeof(double));
    if (!u || !v) { free(u); free(v); return 0.0; }
    for (size_t j = 0; j < cols; j++) v[j] = 1.0 / (double)(j + 1u);
    double vn = sqrt(nemo_norm2(v, cols));
    if (vn > 0.0) for (size_t j = 0; j < cols; j++) v[j] /= vn;
    else v[0] = 1.0;
    double sigma = 0.0;
    for (int it = 0; it < iters; it++) {
        double un = 0.0;
        for (size_t r = 0; r < rows; r++) {
            double s = 0.0;
            for (size_t j = 0; j < cols; j++) s += G[r * cols + j] * v[j];
            u[r] = s;
            un += s * s;
        }
        sigma = sqrt(un);
        if (!isfinite(sigma) || sigma < 1e-15) break;
        for (size_t r = 0; r < rows; r++) u[r] /= sigma;
        double w2 = 0.0;
        for (size_t j = 0; j < cols; j++) {
            double s = 0.0;
            for (size_t r = 0; r < rows; r++) s += G[r * cols + j] * u[r];
            v[j] = s;
            w2 += s * s;
        }
        double wn = sqrt(w2);
        if (!isfinite(wn) || wn < 1e-15) break;
        for (size_t j = 0; j < cols; j++) v[j] /= wn;
        sigma = wn;
    }
    free(u);
    free(v);
    return isfinite(sigma) ? sigma : DBL_MAX;
}

/* ======================================================================== */
/* Riemannian Muon step                                                     */
/* ======================================================================== */

void wubu_nemo_muon_cfg_default(WuBuNemoMuonCfg *cfg)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->beta1             = 0.95;
    cfg->eps               = 1e-8;
    cfg->max_tangent_norm  = 1.0;
    cfg->ball_margin       = 0.12;
    cfg->ball_closure_max  = 0.85;
    cfg->spectral_scale    = 1.0;
    cfg->ns_steps          = 12;
    cfg->ns_a              = 1.5;
    cfg->ns_b              = -0.5;
    cfg->ns_c              = 0.0;
    cfg->ns_eps            = 1e-15;
    cfg->use_holo          = 1;
    cfg->holo_winding_keep = 1.0;
    cfg->weight_decay      = 0.0;
    cfg->spectral_norm_iters = 8;
}

int wubu_nemo_muon_init(WuBuNemoMuon *st, const WuBuNemoMuonCfg *cfg,
                        size_t rows, size_t cols)
{
    if (!st || !cfg || rows == 0u || cols == 0u) return -1;
    if (rows > SIZE_MAX / cols) return -1;
    size_t n = rows * cols;
    if (n > SIZE_MAX / sizeof(double)) return -1;
    if (!isfinite(cfg->beta1) || cfg->beta1 < 0.0 || cfg->beta1 >= 1.0) return -1;
    if (!isfinite(cfg->eps) || !(cfg->eps > 0.0)) return -1;
    if (!isfinite(cfg->max_tangent_norm)) return -1;
    if (!isfinite(cfg->ball_margin) || cfg->ball_margin < 0.0 ||
        cfg->ball_margin >= 1.0) return -1;
    if (!isfinite(cfg->ball_closure_max) || !(cfg->ball_closure_max > 0.0) ||
        !(cfg->ball_closure_max < 1.0)) return -1;
    if (!isfinite(cfg->spectral_scale) || !isfinite(cfg->ns_a) ||
        !isfinite(cfg->ns_b) || !isfinite(cfg->ns_c) ||
        !isfinite(cfg->ns_eps) || !(cfg->ns_eps > 0.0)) return -1;
    if (!isfinite(cfg->holo_winding_keep) || cfg->holo_winding_keep < 0.0 ||
        cfg->holo_winding_keep > 1.0) return -1;
    if (!isfinite(cfg->weight_decay) || cfg->weight_decay < 0.0) return -1;

    memset(st, 0, sizeof(*st));
    st->rows = rows;
    st->cols = cols;
    st->n = n;
    st->cfg = *cfg;
    st->mom  = (double *)calloc(n, sizeof(double));
    st->prev = (double *)calloc(n, sizeof(double));
    if (!st->mom || !st->prev) {
        wubu_nemo_muon_destroy(st);
        return -2;
    }
    return 0;
}

void wubu_nemo_muon_destroy(WuBuNemoMuon *st)
{
    if (!st) return;
    free(st->mom);
    free(st->prev);
    memset(st, 0, sizeof(*st));
}

int wubu_nemo_validate_interior(double c, const double *x, size_t d,
                                double closure_max)
{
    if (!x || d == 0u) return -1;
    if (!isfinite(c) || !(c > 0.0)) return -1;
    if (!isfinite(closure_max) || !(closure_max > 0.0) || !(closure_max < 1.0)) return -1;
    if (!nemo_finite_vec(x, d)) return -3;
    double bn2 = c * nemo_norm2(x, d);
    if (!isfinite(bn2)) return -3;
    return (bn2 < closure_max) ? 0 : -4;
}

static int nemo_muon_step_impl(WuBuNemoMuon *st, double c, double *X,
                               const double *euc_grad, double lr,
                               WuBuNemoStepDiag *diag)
{
    if (!st || !X || !euc_grad || !st->mom || !st->prev) return -1;
    if (!isfinite(c) || !(c > 0.0)) return -1;
    if (!isfinite(lr) || !(lr > 0.0)) return -1;
    if (st->rows == 0u || st->cols == 0u || st->rows > SIZE_MAX / st->cols) return -1;
    const size_t n = st->rows * st->cols;
    if (st->n != n) return -1;
    if (n > SIZE_MAX / (10u * sizeof(double))) return -1;
    if (!nemo_finite_vec(X, n) || !nemo_finite_vec(euc_grad, n) ||
        !nemo_finite_vec(st->mom, n) || !nemo_finite_vec(st->prev, n)) return -3;

    double *buf = (double *)malloc(10u * n * sizeof(double));
    if (!buf) return -2;
    double *x_old   = buf;
    double *g_euc   = x_old + n;
    double *g_riem  = g_euc + n;
    double *m_tr    = g_riem + n;
    double *nest    = m_tr + n;
    double *work    = nest + n;
    double *step    = work + n;
    double *x_new   = step + n;
    double *prev_new = x_new + n;
    double *zero    = prev_new + n;

    memcpy(x_old, X, n * sizeof(double));
    double margin = st->cfg.ball_margin;
    if (!(margin > 0.0)) margin = DBL_EPSILON;
    wubu_riem_project(c, x_old, n, margin);
    memset(zero, 0, n * sizeof(double));

    memcpy(g_euc, euc_grad, n * sizeof(double));

    int64_t holo_q = 0;
    if (st->cfg.use_holo) {
        double keep = st->cfg.holo_winding_keep;
        for (size_t i = 0; i < n; i++) {
            int64_t q = 0;
            double r = 0.0;
            wubu_holo_decompose(g_euc[i], &q, &r);
            holo_q += q;
            g_euc[i] = (double)q * WUBU_2PI * keep + r;
        }
    }

    /* Conformal hyperbolic clip on the Euclidean gradient (wubu_hclip_tangent). */
    (void)wubu_hclip_tangent(c, x_old, g_euc, n, st->cfg.max_tangent_norm);

    /* Project to the Riemannian tangent space: g_R = g_E / lambda_c(x)^2. */
    double lam = wubu_riem_conformal(c, x_old, n);
    if (!(lam > 0.0) || !isfinite(lam)) { free(buf); return -3; }
    double inv_lam2 = 1.0 / (lam * lam);
    for (size_t i = 0; i < n; i++) g_riem[i] = g_euc[i] * inv_lam2;
    (void)wubu_riem_clip_tangent(c, x_old, g_riem, n, st->cfg.max_tangent_norm);
    if (!nemo_finite_vec(g_riem, n)) { free(buf); return -3; }

    /* Nesterov momentum, parallel-transported from the previous point. */
    if (st->has_prev) {
        wubu_riem_parallel_transport(c, st->prev, x_old, st->mom, m_tr, n);
    } else {
        memset(m_tr, 0, n * sizeof(double));
    }
    const double beta = st->cfg.beta1;
    for (size_t i = 0; i < n; i++)
        nest[i] = beta * m_tr[i] + (1.0 - beta) * g_riem[i];
    for (size_t i = 0; i < n; i++)
        work[i] = g_riem[i] + beta * nest[i];
    if (!nemo_finite_vec(nest, n) || !nemo_finite_vec(work, n)) { free(buf); return -3; }

    /* Parallel transport the Nesterov direction into the origin tangent space. */
    wubu_riem_parallel_transport(c, x_old, zero, work, step, n);
    if (!nemo_finite_vec(step, n)) { free(buf); return -3; }

    /* Newton-Schulz polar orthogonalization of the (rows x cols) tangent matrix. */
    int ns_rc = wubu_nemo_newton_schulz(step, st->rows, st->cols, st->cfg.ns_steps,
                                        st->cfg.ns_a, st->cfg.ns_b, st->cfg.ns_c,
                                        st->cfg.ns_eps);
    if (ns_rc != 0) { free(buf); return (ns_rc == -2) ? -2 : -5; }
    double resid = wubu_nemo_ortho_residual(step, st->rows, st->cols);

    double spec = wubu_nemo_spectral_norm(step, st->rows, st->cols,
                                          st->cfg.spectral_norm_iters);
    double scale = lr * st->cfg.spectral_scale;
    if (isfinite(spec) && spec > 1e-12) scale /= spec;
    if (!isfinite(scale)) { free(buf); return -3; }
    for (size_t i = 0; i < n; i++) step[i] = -scale * step[i];

    /* Pull the orthogonalized tangent update back to T_x B_c^n. */
    wubu_riem_parallel_transport(c, zero, x_old, step, work, n);
    if (!nemo_finite_vec(work, n)) { free(buf); return -3; }

    double tin = wubu_riem_tangent_norm(c, x_old, g_riem, n);
    double tout = wubu_riem_clip_tangent(c, x_old, work, n, st->cfg.max_tangent_norm);

    wubu_riem_exp_map(c, x_old, work, x_new, n);
    wubu_riem_project(c, x_new, n, margin);
    if (!nemo_finite_vec(x_new, n)) { free(buf); return -3; }
    double bn2 = c * nemo_norm2(x_new, n);
    if (!isfinite(bn2)) { free(buf); return -3; }
    if (!(bn2 < st->cfg.ball_closure_max)) {
        /* Reject loudly: never mutate X or the optimizer state on escape. */
        free(buf);
        return -4;
    }

    /* Transport the updated momentum to the new point. */
    wubu_riem_parallel_transport(c, x_old, x_new, nest, prev_new, n);
    if (!nemo_finite_vec(prev_new, n)) { free(buf); return -3; }

    if (st->cfg.weight_decay > 0.0) {
        wubu_riem_decoupled_weight_decay(c, x_new, n, lr, st->cfg.weight_decay);
        bn2 = c * nemo_norm2(x_new, n);
        if (!isfinite(bn2) || !(bn2 < st->cfg.ball_closure_max)) {
            free(buf);
            return -4;
        }
    }

    memcpy(X, x_new, n * sizeof(double));
    memcpy(st->mom, prev_new, n * sizeof(double));
    memcpy(st->prev, x_new, n * sizeof(double));
    st->c_prev = c;
    st->has_prev = 1;
    st->steps++;
    st->last_ortho_residual = resid;
    st->last_max_bn2 = bn2;
    st->last_tangent_norm = tout;

    if (diag) {
        diag->ortho_residual = resid;
        diag->tangent_norm_in = tin;
        diag->tangent_norm_out = tout;
        diag->max_bn2 = bn2;
        diag->holo_winding = holo_q;
    }
    free(buf);
    return 0;
}

int wubu_nemo_muon_step(WuBuNemoMuon *st, double c, double *X,
                        const double *euc_grad, double lr,
                        WuBuNemoStepDiag *diag)
{
    return nemo_muon_step_impl(st, c, X, euc_grad, lr, diag);
}

/* ======================================================================== */
/* Automodel atomic shell sharding                                          */
/* ======================================================================== */

void wubu_nemo_automodel_cfg_default(WuBuNemoAutoModelCfg *cfg)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->n_shards = 4u;
    cfg->n_shells = 4u;
    cfg->seed     = 42ULL;
    cfg->c_min    = 1e-3;
    cfg->c_ratio  = 2.0;
    cfg->c_max    = 4.0;
}

int wubu_nemo_automodel_init(WuBuNemoAutoModel *am,
                             const WuBuNemoAutoModelCfg *cfg)
{
    if (!am || !cfg) return -1;
    if (cfg->n_shards == 0u || cfg->n_shells == 0u) return -1;
    if (!isfinite(cfg->c_min) || !(cfg->c_min > 0.0)) return -1;
    if (!isfinite(cfg->c_ratio) || !(cfg->c_ratio > 0.0)) return -1;
    if (!isfinite(cfg->c_max) || cfg->c_max < cfg->c_min) return -1;
    memset(am, 0, sizeof(*am));
    am->cfg = *cfg;
    am->cap = cfg->n_shards * 4u;
    if (am->cap < 8u) am->cap = 8u;
    am->shards = (WuBuNemoShard *)calloc(am->cap, sizeof(WuBuNemoShard));
    if (!am->shards) return -2;
    return 0;
}

void wubu_nemo_automodel_free(WuBuNemoAutoModel *am)
{
    if (!am) return;
    free(am->shards);
    memset(am, 0, sizeof(*am));
}

static double nemo_shell_curvature(const WuBuNemoAutoModelCfg *cfg, uint32_t shell)
{
    double c = cfg->c_min * pow(cfg->c_ratio, (double)shell);
    if (!isfinite(c) || c > cfg->c_max) c = cfg->c_max;
    if (c < cfg->c_min) c = cfg->c_min;
    return c;
}

int wubu_nemo_automodel_assign(WuBuNemoAutoModel *am, const char *name,
                               uint32_t rows, uint32_t cols)
{
    if (!am || !am->shards || !name || !name[0] || rows == 0u || cols == 0u) return -1;
    if (strlen(name) >= sizeof(am->shards[0].name)) return -1;
    for (size_t i = 0; i < am->count; i++) {
        if (strcmp(am->shards[i].name, name) == 0) return -5;
    }
    if (am->count == am->cap) {
        size_t ncap = (am->cap == 0u) ? 8u : am->cap * 2u;
        if (ncap > SIZE_MAX / sizeof(WuBuNemoShard)) return -2;
        WuBuNemoShard *ns = (WuBuNemoShard *)realloc(am->shards, ncap * sizeof(WuBuNemoShard));
        if (!ns) return -2;
        am->shards = ns;
        am->cap = ncap;
    }

    char key[160];
    int klen = snprintf(key, sizeof(key), "%llu|%s",
                        (unsigned long long)am->cfg.seed, name);
    if (klen <= 0 || (size_t)klen >= sizeof(key)) return -1;
    uint64_t h = wubu_nemo_fnv1a64(key, (size_t)klen);
    uint32_t shard = (uint32_t)(h % (uint64_t)am->cfg.n_shards);
    uint32_t shell = (uint32_t)(h % (uint64_t)am->cfg.n_shells);

    WuBuNemoShard *s = &am->shards[am->count];
    memset(s, 0, sizeof(*s));
    memcpy(s->name, name, strlen(name) + 1u);
    s->rows = rows;
    s->cols = cols;
    s->shard = shard;
    s->shell = shell;
    s->curvature = nemo_shell_curvature(&am->cfg, shell);
    s->n_elems = (uint64_t)rows * (uint64_t)cols;
    s->checksum = wubu_nemo_fnv1a64(name, strlen(name));
    am->count++;
    return 0;
}

static int nemo_shard_cmp(const void *a, const void *b)
{
    const WuBuNemoShard *sa = (const WuBuNemoShard *)a;
    const WuBuNemoShard *sb = (const WuBuNemoShard *)b;
    int c = strcmp(sa->name, sb->name);
    if (c != 0) return c;
    if (sa->shard < sb->shard) return -1;
    if (sa->shard > sb->shard) return 1;
    return 0;
}

static int nemo_escape_name(NemoJson *j, const char *s)
{
    nemo_json_printf(j, "\"");
    for (const char *p = s; *p; p++) {
        unsigned char ch = (unsigned char)*p;
        if (ch == '"' || ch == '\\') nemo_json_printf(j, "\\%c", (char)ch);
        else if (ch < 0x20u) nemo_json_printf(j, "\\u%04x", (unsigned)ch);
        else nemo_json_printf(j, "%c", (char)ch);
    }
    nemo_json_printf(j, "\"");
    return j->overflow ? -1 : 0;
}

int wubu_nemo_automodel_manifest_json(const WuBuNemoAutoModel *am,
                                      char *buf, size_t cap)
{
    if (!am || !buf || cap == 0u) return -1;
    WuBuNemoShard *sorted = NULL;
    if (am->count > 0u) {
        if (am->count > SIZE_MAX / sizeof(WuBuNemoShard)) return -1;
        sorted = (WuBuNemoShard *)malloc(am->count * sizeof(WuBuNemoShard));
        if (!sorted) return -2;
        memcpy(sorted, am->shards, am->count * sizeof(WuBuNemoShard));
        qsort(sorted, am->count, sizeof(WuBuNemoShard), nemo_shard_cmp);
    }

    NemoJson j;
    nemo_json_init(&j, buf, cap);
    nemo_json_printf(&j, "{\"schema\":\"wubu.nemo.automodel_manifest/1\",");
    nemo_json_printf(&j, "\"seed\":%llu,", (unsigned long long)am->cfg.seed);
    nemo_json_printf(&j, "\"n_shards\":%zu,", am->cfg.n_shards);
    nemo_json_printf(&j, "\"n_shells\":%zu,", am->cfg.n_shells);
    nemo_json_printf(&j, "\"c_min\":%.17g,", am->cfg.c_min);
    nemo_json_printf(&j, "\"c_ratio\":%.17g,", am->cfg.c_ratio);
    nemo_json_printf(&j, "\"c_max\":%.17g,", am->cfg.c_max);
    nemo_json_printf(&j, "\"tensors\":[");
    for (size_t i = 0; i < am->count; i++) {
        if (i) nemo_json_printf(&j, ",");
        nemo_json_printf(&j, "{\"name\":");
        nemo_escape_name(&j, sorted[i].name);
        nemo_json_printf(&j, ",\"rows\":%u,\"cols\":%u", sorted[i].rows, sorted[i].cols);
        nemo_json_printf(&j, ",\"shard\":%u,\"shell\":%u",
                         sorted[i].shard, sorted[i].shell);
        nemo_json_printf(&j, ",\"curvature\":%.17g", sorted[i].curvature);
        nemo_json_printf(&j, ",\"n_elems\":%llu,\"checksum\":%llu}",
                         (unsigned long long)sorted[i].n_elems,
                         (unsigned long long)sorted[i].checksum);
    }
    nemo_json_printf(&j, "]}\n");
    free(sorted);
    if (j.overflow) return -1;
    return (int)j.len;
}

int wubu_nemo_automodel_write_manifest(const WuBuNemoAutoModel *am,
                                       const char *path)
{
    if (!am || !path || !path[0]) return -1;
    size_t cap = 512u + am->count * 320u;
    if (cap < 1024u) cap = 1024u;
    char *buf = (char *)malloc(cap);
    if (!buf) return -2;
    int len = wubu_nemo_automodel_manifest_json(am, buf, cap);
    int rc;
    if (len < 0) rc = -1;
    else rc = nemo_atomic_write(path, buf, (size_t)len);
    free(buf);
    return rc;
}

/* ======================================================================== */
/* Run manifest                                                             */
/* ======================================================================== */

void wubu_nemo_run_manifest_clear(WuBuNemoRunManifest *rm)
{
    if (!rm) return;
    memset(rm, 0, sizeof(*rm));
}

int wubu_nemo_run_manifest_json(const WuBuNemoRunManifest *rm, char *buf, size_t cap)
{
    if (!rm || !buf || cap == 0u) return -1;
    NemoJson j;
    nemo_json_init(&j, buf, cap);
    nemo_json_printf(&j, "{\"schema\":\"wubu.nemo.run_manifest/1\",");
    nemo_json_printf(&j, "\"seed\":%llu,", (unsigned long long)rm->seed);
    nemo_json_printf(&j, "\"step\":%llu,", (unsigned long long)rm->step);
    nemo_json_printf(&j, "\"total_steps\":%llu,", (unsigned long long)rm->total_steps);
    nemo_json_printf(&j, "\"tokens_seen\":%llu,", (unsigned long long)rm->tokens_seen);
    nemo_json_printf(&j, "\"model_fingerprint\":%llu,",
                     (unsigned long long)rm->model_fingerprint);
    nemo_json_printf(&j, "\"corpus_fingerprint\":%llu,",
                     (unsigned long long)rm->corpus_fingerprint);
    nemo_json_printf(&j, "\"optimizer\":");
    nemo_escape_name(&j, rm->optimizer);
    nemo_json_printf(&j, ",\"scaler\":");
    nemo_escape_name(&j, rm->scaler);
    nemo_json_printf(&j, ",\"lr_max\":%.17g,\"lr_min\":%.17g,\"curvature\":%.17g,",
                     rm->lr_max, rm->lr_min, rm->curvature);
    nemo_json_printf(&j, "\"batch_size\":%u,\"n_shards\":%u}\n",
                     rm->batch_size, rm->n_shards);
    if (j.overflow) return -1;
    return (int)j.len;
}

int wubu_nemo_run_manifest_write(const WuBuNemoRunManifest *rm, const char *path)
{
    if (!rm || !path || !path[0]) return -1;
    char buf[1024];
    int len = wubu_nemo_run_manifest_json(rm, buf, sizeof(buf));
    if (len < 0) return -1;
    return nemo_atomic_write(path, buf, (size_t)len);
}

/* ======================================================================== */
/* `.wubu` named-tensor optimizer state                                     */
/* ======================================================================== */

static const char kNemoStateMagic[8] = { 'W','U','B','U','N','E','M','O' };

static void nemo_put_u32(unsigned char *p, uint32_t v)
{
    for (int i = 0; i < 4; i++) p[i] = (unsigned char)((v >> (8 * i)) & 0xFFu);
}

static void nemo_put_u64(unsigned char *p, uint64_t v)
{
    for (int i = 0; i < 8; i++) p[i] = (unsigned char)((v >> (8 * i)) & 0xFFu);
}

static void nemo_put_f64(unsigned char *p, double v)
{
    uint64_t bits = 0;
    memcpy(&bits, &v, sizeof(bits));
    nemo_put_u64(p, bits);
}

static uint32_t nemo_get_u32(const unsigned char *p)
{
    uint32_t v = 0;
    for (int i = 0; i < 4; i++) v |= (uint32_t)p[i] << (8 * i);
    return v;
}

static uint64_t nemo_get_u64(const unsigned char *p)
{
    uint64_t v = 0;
    for (int i = 0; i < 8; i++) v |= (uint64_t)p[i] << (8 * i);
    return v;
}

static double nemo_get_f64(const unsigned char *p)
{
    uint64_t bits = nemo_get_u64(p);
    double v = 0.0;
    memcpy(&v, &bits, sizeof(v));
    return v;
}

int wubu_nemo_state_save(const char *path, const WuBuNemoOptMeta *meta,
                         const WuBuNemoNamedTensor *tensors, size_t n_tensors)
{
    if (!path || !path[0] || !meta) return -1;
    if (n_tensors > 65535u) return -1;
    if (n_tensors > 0u && !tensors) return -1;

    const char *tmp_suffix = ".tmp";
    size_t plen = strlen(path);
    char *tmp = (char *)malloc(plen + strlen(tmp_suffix) + 1u);
    if (!tmp) return -2;
    memcpy(tmp, path, plen);
    memcpy(tmp + plen, tmp_suffix, strlen(tmp_suffix) + 1u);

    FILE *f = fopen(tmp, "wb");
    if (!f) { free(tmp); return -3; }

    uint64_t h = NEMO_FNV_OFFSET;
    int rc = 0;
    fwrite(kNemoStateMagic, 1u, 8u, f);
    h = nemo_fnv_update(h, kNemoStateMagic, 8u);

    unsigned char hdr[64];
    nemo_put_u64(hdr + 0, meta->seed);
    nemo_put_u64(hdr + 8, meta->step);
    nemo_put_f64(hdr + 16, meta->beta1);
    nemo_put_f64(hdr + 24, meta->lr);
    nemo_put_f64(hdr + 32, meta->ball_closure_max);
    nemo_put_f64(hdr + 40, meta->spectral_scale);
    nemo_put_u32(hdr + 48, (uint32_t)n_tensors);
    nemo_put_u32(hdr + 52, 0u);
    nemo_put_f64(hdr + 56, meta->curvature);
    if (fwrite(hdr, 1u, sizeof(hdr), f) != sizeof(hdr)) rc = -4;
    h = nemo_fnv_update(h, hdr, sizeof(hdr));

    for (size_t i = 0; rc == 0 && i < n_tensors; i++) {
        const WuBuNemoNamedTensor *t = &tensors[i];
        size_t nlen = 0u;
        while (nlen < sizeof(t->name) && t->name[nlen] != '\0') nlen++;
        if (nlen == 0u || nlen >= sizeof(t->name)) { rc = -1; break; }
        uint64_t n_elems = t->n_elems;
        if (n_elems == 0u) n_elems = t->shape[0] * t->shape[1];
        if (!t->data || n_elems == 0u) { rc = -1; break; }
        if (n_elems > SIZE_MAX / sizeof(double)) { rc = -1; break; }

        unsigned char th[128];
        memset(th, 0, sizeof(th));
        memcpy(th, t->name, nlen);
        nemo_put_u32(th + 64, t->rank);
        nemo_put_u32(th + 68, 0u);
        nemo_put_u64(th + 72, t->shape[0]);
        nemo_put_u64(th + 80, t->shape[1]);
        nemo_put_u64(th + 88, n_elems);
        nemo_put_u64(th + 96, wubu_nemo_fnv1a64(t->data, (size_t)n_elems * sizeof(double)));
        if (fwrite(th, 1u, sizeof(th), f) != sizeof(th)) { rc = -4; break; }
        h = nemo_fnv_update(h, th, sizeof(th));

        size_t bytes = (size_t)n_elems * sizeof(double);
        if (fwrite(t->data, 1u, bytes, f) != bytes) { rc = -4; break; }
        h = nemo_fnv_update(h, t->data, bytes);
    }

    if (rc == 0) {
        unsigned char tail[8];
        nemo_put_u64(tail, h);
        if (fwrite(tail, 1u, sizeof(tail), f) != sizeof(tail)) rc = -4;
    }
    if (fclose(f) != 0 && rc == 0) rc = -5;
    if (rc == 0 && rename(tmp, path) != 0) rc = -6;
    if (rc != 0) remove(tmp);
    free(tmp);
    return rc;
}

static size_t nemo_find_tensor(const WuBuNemoNamedTensor *tensors, size_t n,
                               const char *name)
{
    for (size_t i = 0; i < n; i++)
        if (strcmp(tensors[i].name, name) == 0) return i;
    return SIZE_MAX;
}

int wubu_nemo_state_load(const char *path, WuBuNemoOptMeta *meta,
                         WuBuNemoNamedTensor *tensors, size_t n_tensors)
{
    if (!path || !path[0] || !meta) return -1;
    if (n_tensors > 0u && !tensors) return -1;
    FILE *f = fopen(path, "rb");
    if (!f) return -3;

    char magic[8];
    if (fread(magic, 1u, 8u, f) != 8u) { fclose(f); return -4; }
    if (memcmp(magic, kNemoStateMagic, 8u) != 0) { fclose(f); return -5; }
    uint64_t h = nemo_fnv_update(NEMO_FNV_OFFSET, magic, 8u);

    unsigned char hdr[64];
    if (fread(hdr, 1u, sizeof(hdr), f) != sizeof(hdr)) { fclose(f); return -4; }
    h = nemo_fnv_update(h, hdr, sizeof(hdr));
    meta->seed = nemo_get_u64(hdr + 0);
    meta->step = nemo_get_u64(hdr + 8);
    meta->beta1 = nemo_get_f64(hdr + 16);
    meta->lr = nemo_get_f64(hdr + 24);
    meta->ball_closure_max = nemo_get_f64(hdr + 32);
    meta->spectral_scale = nemo_get_f64(hdr + 40);
    meta->n_tensors = nemo_get_u32(hdr + 48);
    meta->reserved = 0u;
    meta->curvature = nemo_get_f64(hdr + 56);
    if (meta->n_tensors > n_tensors) { fclose(f); return -6; }

    int rc = 0;
    for (uint32_t i = 0; i < meta->n_tensors && rc == 0; i++) {
        unsigned char th[128];
        if (fread(th, 1u, sizeof(th), f) != sizeof(th)) { rc = -4; break; }
        h = nemo_fnv_update(h, th, sizeof(th));
        char name[65];
        memcpy(name, th, 64);
        name[64] = '\0';
        uint32_t rank = nemo_get_u32(th + 64);
        uint64_t shape0 = nemo_get_u64(th + 72);
        uint64_t shape1 = nemo_get_u64(th + 80);
        uint64_t n_elems = nemo_get_u64(th + 88);
        uint64_t chk = nemo_get_u64(th + 96);

        size_t idx = nemo_find_tensor(tensors, n_tensors, name);
        if (idx == SIZE_MAX || !tensors[idx].data || tensors[idx].n_elems != n_elems) {
            rc = -7;
            break;
        }
        size_t bytes = (size_t)n_elems * sizeof(double);
        if (fread(tensors[idx].data, 1u, bytes, f) != bytes) { rc = -4; break; }
        h = nemo_fnv_update(h, tensors[idx].data, bytes);
        uint64_t got = wubu_nemo_fnv1a64(tensors[idx].data, bytes);
        if (got != chk) { rc = -8; break; }
        tensors[idx].rank = rank;
        tensors[idx].shape[0] = shape0;
        tensors[idx].shape[1] = shape1;
    }

    if (rc == 0) {
        unsigned char tail[8];
        if (fread(tail, 1u, sizeof(tail), f) != sizeof(tail)) rc = -4;
        else if (nemo_get_u64(tail) != h) rc = -9;
    }
    fclose(f);
    return rc;
}

void wubu_nemo_named_tensor_free(WuBuNemoNamedTensor *t)
{
    if (!t) return;
    free(t->data);
    memset(t, 0, sizeof(*t));
}

int wubu_nemo_muon_state_save(const char *path, const WuBuNemoMuon *st,
                              uint64_t seed, double lr)
{
    if (!path || !st || !st->mom || !st->prev) return -1;
    WuBuNemoOptMeta meta;
    memset(&meta, 0, sizeof(meta));
    meta.seed = seed;
    meta.step = st->steps;
    meta.beta1 = st->cfg.beta1;
    meta.lr = lr;
    meta.ball_closure_max = st->cfg.ball_closure_max;
    meta.spectral_scale = st->cfg.spectral_scale;
    meta.curvature = st->c_prev;
    meta.n_tensors = 2u;

    WuBuNemoNamedTensor names[2];
    memset(names, 0, sizeof(names));
    memcpy(names[0].name, "muon.mom", 9u);
    names[0].n_elems = st->n;
    names[0].shape[0] = st->rows;
    names[0].shape[1] = st->cols;
    names[0].rank = 2u;
    names[0].data = st->mom;
    memcpy(names[1].name, "muon.point", 11u);
    names[1].n_elems = st->n;
    names[1].shape[0] = st->rows;
    names[1].shape[1] = st->cols;
    names[1].rank = 2u;
    names[1].data = st->prev;
    return wubu_nemo_state_save(path, &meta, names, 2u);
}

int wubu_nemo_muon_state_load(const char *path, WuBuNemoMuon *st,
                              const WuBuNemoMuonCfg *cfg,
                              uint64_t *seed_out, double *lr_out)
{
    if (!path || !st || !cfg) return -1;
    WuBuNemoNamedTensor scratch[2];
    memset(scratch, 0, sizeof(scratch));
    memcpy(scratch[0].name, "muon.mom", 9u);
    memcpy(scratch[1].name, "muon.point", 11u);

    /* First pass: read header + tensor shape table by loading into scratch names. */
    WuBuNemoOptMeta meta;
    memset(&meta, 0, sizeof(meta));
    FILE *f = fopen(path, "rb");
    if (!f) return -3;
    char magic[8];
    unsigned char hdr[64];
    if (fread(magic, 1u, 8u, f) != 8u || memcmp(magic, kNemoStateMagic, 8u) != 0 ||
        fread(hdr, 1u, sizeof(hdr), f) != sizeof(hdr)) {
        fclose(f);
        return -5;
    }
    uint32_t nt = nemo_get_u32(hdr + 48);
    fclose(f);
    if (nt != 2u) return -6;

    /* Discover shapes from the stored tensor headers. */
    f = fopen(path, "rb");
    if (!f) return -3;
    if (fread(magic, 1u, 8u, f) != 8u) { fclose(f); return -4; }
    unsigned char skip[64];
    if (fread(skip, 1u, sizeof(skip), f) != sizeof(skip)) { fclose(f); return -4; }
    size_t rows = 0u, cols = 0u;
    for (int i = 0; i < 2; i++) {
        unsigned char th[128];
        if (fread(th, 1u, sizeof(th), f) != sizeof(th)) { fclose(f); return -4; }
        uint64_t s0 = nemo_get_u64(th + 72);
        uint64_t s1 = nemo_get_u64(th + 80);
        uint64_t ne = nemo_get_u64(th + 88);
        if (i == 0) { rows = (size_t)s0; cols = (size_t)s1; }
        if (s0 != (uint64_t)rows || s1 != (uint64_t)cols ||
            ne != (uint64_t)rows * (uint64_t)cols) { fclose(f); return -7; }
        if (fseek(f, (long)(ne * sizeof(double)), SEEK_CUR) != 0) { fclose(f); return -4; }
    }
    fclose(f);
    if (rows == 0u || cols == 0u) return -7;

    int rc = wubu_nemo_muon_init(st, cfg, rows, cols);
    if (rc != 0) return rc;
    scratch[0].data = st->mom;
    scratch[0].n_elems = st->n;
    scratch[1].data = st->prev;
    scratch[1].n_elems = st->n;

    rc = wubu_nemo_state_load(path, &meta, scratch, 2u);
    if (rc != 0) {
        wubu_nemo_muon_destroy(st);
        return rc;
    }
    st->steps = meta.step;
    st->c_prev = meta.curvature;
    st->has_prev = (st->steps > 0u) ? 1 : 0;
    if (seed_out) *seed_out = meta.seed;
    if (lr_out) *lr_out = meta.lr;
    return 0;
}

/* ======================================================================== */
/* Compute-matched model training driver                                    */
/* ======================================================================== */

void wubu_nemo_train_cfg_default(WuBuNemoTrainCfg *cfg)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->steps         = 40;
    cfg->batch_size    = 4;
    cfg->eval_batches  = 8;
    cfg->seed          = 42ULL;
    cfg->lr_max        = 3e-3;
    cfg->lr_min        = 3e-4;
    cfg->weight_decay  = 0.01;
    cfg->grad_clip     = 1.0;
    cfg->adam_beta1    = 0.9;
    cfg->adam_beta2    = 0.95;
    cfg->adam_eps      = 1e-8;
    cfg->curvature     = 0.02;
    cfg->mode          = WUBU_NEMO_MODE_RIEMANN_MUON;
    wubu_nemo_muon_cfg_default(&cfg->muon);
}

static uint64_t nemo_rng_next(uint64_t *state)
{
    uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static size_t nemo_phys_layers(const WuBuConfig *cfg)
{
    if (cfg->share_every2 != 0u) return ((size_t)cfg->n_layers + 1u) / 2u;
    return (size_t)cfg->n_layers;
}

double wubu_nemo_derive_curvature(const WuBuModel *m, double target_bn2)
{
    if (!m || !m->params || !isfinite(target_bn2) || !(target_bn2 > 0.0) ||
        !(target_bn2 < 1.0)) return 0.0;
    const size_t L = nemo_phys_layers(&m->cfg);
    const size_t D = m->cfg.d_model;
    const size_t F = m->cfg.d_ff;
    const size_t block_off[6] = {
        m->lo_w_in, m->lo_w_decay, m->lo_w_out,
        m->lo_w_gate, m->lo_w_up, m->lo_w_down
    };
    const size_t block_sz[6] = { D * D, D * D, D * D, F * D, F * D, D * F };
    double max_n2 = 0.0;
    for (size_t l = 0; l < L; l++) {
        const size_t base = m->off_layers + l * m->layer_stride;
        for (int k = 0; k < 6; k++) {
            if (base + block_off[k] + block_sz[k] > m->n_params) continue;
            double s = 0.0;
            for (size_t i = 0; i < block_sz[k]; i++) {
                double v = (double)m->params[base + block_off[k] + i];
                s += v * v;
            }
            if (s > max_n2) max_n2 = s;
        }
    }
    if (!(max_n2 > 0.0) || !isfinite(max_n2)) return 0.0;
    double c = target_bn2 / max_n2;
    return (isfinite(c) && c > 0.0) ? c : 0.0;
}

typedef struct {
    size_t off;
    size_t rows;
    size_t cols;
    WuBuNemoMuon muon;
    int managed;
} NemoBlock;

static void nemo_block_init(NemoBlock *b, size_t off, size_t rows, size_t cols)
{
    b->off = off;
    b->rows = rows;
    b->cols = cols;
    b->managed = 0;
    memset(&b->muon, 0, sizeof(b->muon));
}

static void nemo_adam_range(float *params, double *adam_m, double *adam_v,
                            const double *grad, const uint8_t *skip,
                            size_t begin, size_t end, size_t n_params,
                            double lr, double beta1, double beta2, double eps,
                            double weight_decay, double inv_bc1, double inv_bc2)
{
    if (begin > n_params) return;
    if (end > n_params) end = n_params;
    for (size_t i = begin; i < end; i++) {
        if (skip && skip[i]) continue;
        double g = grad[i];
        if (!isfinite(g)) continue;
        double m = beta1 * adam_m[i] + (1.0 - beta1) * g;
        double v = beta2 * adam_v[i] + (1.0 - beta2) * g * g;
        adam_m[i] = m;
        adam_v[i] = v;
        double mhat = m * inv_bc1;
        double vhat = v * inv_bc2;
        double upd = mhat / (sqrt(vhat) + eps);
        double p = (double)params[i];
        if (weight_decay > 0.0) p *= (1.0 - lr * weight_decay);
        p -= lr * upd;
        if (!isfinite(p)) p = (double)params[i];
        params[i] = (float)p;
    }
}

int wubu_nemo_train_model(WuBuModel *m,
                          const uint8_t *train, size_t train_len,
                          const uint8_t *val, size_t val_len,
                          const WuBuNemoTrainCfg *cfg,
                          WuBuNemoTrainStats *out)
{
    if (!m || !train || train_len < 2u || !val || val_len < 2u || !cfg) return -1;
    if (m->n_params == 0u || !m->params) return -1;
    if (cfg->steps <= 0 || cfg->batch_size <= 0) return -1;
    if (!isfinite(cfg->lr_max) || !(cfg->lr_max > 0.0)) return -1;
    if (!isfinite(cfg->lr_min) || cfg->lr_min < 0.0) return -1;
    if (!isfinite(cfg->curvature) || !(cfg->curvature > 0.0)) return -1;
    if (cfg->mode != WUBU_NEMO_MODE_RIEMANN_MUON && cfg->mode != WUBU_NEMO_MODE_ADAM)
        return -1;

    const size_t n_params = m->n_params;
    const uint32_t T = m->cfg.ctx_len;
    if (T < 2u || train_len < (size_t)T + 2u) return -1;

    const size_t L_phys = nemo_phys_layers(&m->cfg);
    const size_t D = (size_t)m->cfg.d_model;
    const size_t F = (size_t)m->cfg.d_ff;
    const size_t n_blocks = L_phys * 6u;
    NemoBlock *blocks = (NemoBlock *)calloc(n_blocks, sizeof(NemoBlock));
    double *grad = (double *)calloc(n_params, sizeof(double));
    double *adam_m = (double *)calloc(n_params, sizeof(double));
    double *adam_v = (double *)calloc(n_params, sizeof(double));
    uint8_t *skip = (uint8_t *)calloc(n_params, 1u);
    double *Xbuf = (double *)malloc((D * D > F * D ? D * D : F * D) * sizeof(double));
    double *Gbuf = (double *)malloc((D * D > F * D ? D * D : F * D) * sizeof(double));
    if (!blocks || !grad || !adam_m || !adam_v || !skip || !Xbuf || !Gbuf) {
        free(blocks); free(grad); free(adam_m); free(adam_v);
        free(skip); free(Xbuf); free(Gbuf);
        return -2;
    }

    const size_t block_off[6] = {
        m->lo_w_in, m->lo_w_decay, m->lo_w_out,
        m->lo_w_gate, m->lo_w_up, m->lo_w_down
    };
    int build_ok = 1;
    for (size_t l = 0; l < L_phys && build_ok; l++) {
        const size_t base = m->off_layers + l * m->layer_stride;
        for (int k = 0; k < 6; k++) {
            size_t rows, cols;
            switch (k) {
                case 0: case 1: case 2: rows = D; cols = D; break;
                case 3: case 4:       rows = F; cols = D; break;
                default:              rows = D; cols = F; break;
            }
            NemoBlock *b = &blocks[l * 6u + (size_t)k];
            nemo_block_init(b, base + block_off[k], rows, cols);
            if (b->off + rows * cols > n_params) { build_ok = 0; break; }
            for (size_t i = 0; i < rows * cols; i++) skip[b->off + i] = 1u;
            if (cfg->mode == WUBU_NEMO_MODE_RIEMANN_MUON) {
                if (wubu_nemo_muon_init(&b->muon, &cfg->muon, rows, cols) != 0) {
                    build_ok = 0;
                    break;
                }
                b->managed = 1;
            }
        }
    }
    if (!build_ok) {
        for (size_t i = 0; i < n_blocks; i++)
            if (blocks[i].managed) wubu_nemo_muon_destroy(&blocks[i].muon);
        free(blocks); free(grad); free(adam_m); free(adam_v);
        free(skip); free(Xbuf); free(Gbuf);
        return -3;
    }
    if (cfg->mode == WUBU_NEMO_MODE_ADAM) {
        /* Euclidean baseline touches the full parameter vector. */
        free(skip);
        skip = NULL;
    }

    WuBuNemoTrainStats stats;
    memset(&stats, 0, sizeof(stats));

    WuBuEvalStats ev;
    memset(&ev, 0, sizeof(ev));
    double init_bpc = 0.0;
    if (wubu_eval_bytes_ex(m, val, val_len, cfg->eval_batches, 0u, 0u, &ev) == 0)
        init_bpc = ev.bpc;
    stats.init_bpc = init_bpc;
    stats.init_loss = ev.loss;

    uint64_t rng = (cfg->seed != 0u) ? cfg->seed : 0x9E3779B97F4A7C15ULL;
    const uint64_t t0 = (uint64_t)clock();
    double max_bn2_block = 0.0;
    uint64_t tokens = 0u;
    int skipped = 0;

    for (int step = 0; step < cfg->steps; step++) {
        double lr = cfg->lr_min;
        if (cfg->steps > 1) {
            double frac = (double)step / (double)(cfg->steps - 1);
            double cosine = 0.5 * (1.0 + cos(WUBU_PI * frac));
            lr = cfg->lr_min + (cfg->lr_max - cfg->lr_min) * cosine;
        } else {
            lr = cfg->lr_max;
        }
        double beta1 = isfinite(cfg->adam_beta1) ? cfg->adam_beta1 : 0.9;
        double beta2 = isfinite(cfg->adam_beta2) ? cfg->adam_beta2 : 0.95;
        double eps = isfinite(cfg->adam_eps) ? cfg->adam_eps : 1e-8;
        if (beta1 <= 0.0 || beta1 >= 1.0) beta1 = 0.9;
        if (beta2 <= 0.0 || beta2 >= 1.0) beta2 = 0.95;
        double inv_bc1 = 1.0 / (1.0 - pow(beta1, (double)(step + 1)));
        double inv_bc2 = 1.0 / (1.0 - pow(beta2, (double)(step + 1)));

        memset(grad, 0, n_params * sizeof(double));
        double batch_loss = 0.0;
        int samples = 0;
        const size_t max_off = train_len - (size_t)T - 1u;
        for (int b = 0; b < cfg->batch_size; b++) {
            size_t off = (size_t)(nemo_rng_next(&rng) % (uint64_t)(max_off + 1u));
            double loss = wubu_seq_forward_backward(m, train + off, (size_t)T, grad, NULL);
            if (!isfinite(loss)) { skipped++; continue; }
            batch_loss += loss;
            samples++;
            tokens += (uint64_t)T;
        }
        if (samples == 0) continue;
        double inv_samples = 1.0 / (double)samples;
        for (size_t i = 0; i < n_params; i++) grad[i] *= inv_samples;
        (void)batch_loss;

        if (cfg->mode == WUBU_NEMO_MODE_RIEMANN_MUON) {
            for (size_t b = 0; b < n_blocks; b++) {
                NemoBlock *blk = &blocks[b];
                if (!blk->managed) continue;
                const size_t n = blk->rows * blk->cols;
                for (size_t i = 0; i < n; i++) {
                    Xbuf[i] = (double)m->params[blk->off + i];
                    Gbuf[i] = grad[blk->off + i];
                }
                WuBuNemoStepDiag diag;
                memset(&diag, 0, sizeof(diag));
                int rc = wubu_nemo_muon_step(&blk->muon, cfg->curvature, Xbuf, Gbuf,
                                             lr, &diag);
                if (rc == 0) {
                    for (size_t i = 0; i < n; i++)
                        m->params[blk->off + i] = (float)Xbuf[i];
                    if (diag.max_bn2 > max_bn2_block) max_bn2_block = diag.max_bn2;
                } else if (rc == -4 || rc == -3) {
                    skipped++;
                }
            }
        }

        nemo_adam_range(m->params, adam_m, adam_v, grad, skip,
                        0u, n_params, n_params, lr, beta1, beta2, eps,
                        cfg->weight_decay, inv_bc1, inv_bc2);
    }

    memset(&ev, 0, sizeof(ev));
    double final_bpc = 0.0;
    if (wubu_eval_bytes_ex(m, val, val_len, cfg->eval_batches, 0u, 0u, &ev) == 0)
        final_bpc = ev.bpc;
    stats.final_bpc = final_bpc;
    stats.final_loss = ev.loss;
    stats.max_bn2 = max_bn2_block;
    stats.tokens = tokens;
    stats.steps = (uint64_t)cfg->steps;
    stats.skipped_steps = skipped;
    {
        uint64_t t1 = (uint64_t)clock();
        stats.elapsed_sec = (double)(t1 - t0) / (double)CLOCKS_PER_SEC;
    }

    for (size_t i = 0; i < n_blocks; i++)
        if (blocks[i].managed) wubu_nemo_muon_destroy(&blocks[i].muon);
    free(blocks);
    free(grad);
    free(adam_m);
    free(adam_v);
    free(skip);
    free(Xbuf);
    free(Gbuf);

    if (out) *out = stats;
    return 0;
}
