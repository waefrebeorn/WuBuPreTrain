/*
 * test_aether_sync_broadcast.c -- Regression test for DiLoCo fast-weight
 * broadcast in wubu_aether_sync.
 *
 * DiLoCo/SNOO requires every worker to restart each outer round from the
 * current shared checkpoint so the pseudo-gradient measures only that round's
 * local trajectory.  If replicas keep accumulated drift across rounds, the
 * tangent delta mixes old displacements with the new local descent and the
 * outer Nesterov buffer is fed a stale direction.  The checks below are
 * strict numeric invariants (no tolerance loosening) on the distance between
 * each pool replica and the shared checkpoint after an outer step.
 */
#include "wubu_aether_sync.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, fmt, ...) do { \
    if (cond) { g_pass++; } \
    else { \
        g_fail++; \
        fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, \
                ##__VA_ARGS__); \
    } \
} while (0)

typedef struct {
    const double *target;
} QuadCtx;

static int quad_grad(const double *w, size_t dim, void *ctx, double *grad_out)
{
    const QuadCtx *qc = (const QuadCtx *)ctx;
    if (!qc || !qc->target || !grad_out) return -1;
    for (size_t i = 0u; i < dim; i++) grad_out[i] = w[i] - qc->target[i];
    return 0;
}

static void fill_cfg(WuBuAetherSyncCfg *cfg, size_t pools, uint32_t dim,
                     size_t inner_steps)
{
    memset(cfg, 0, sizeof(*cfg));
    cfg->n_pools = pools;
    cfg->dim = dim;
    cfg->inner_steps = inner_steps;
    cfg->n_tokens_per_step = 16u;
    cfg->curvature = 1.0;
    cfg->max_bn2 = 0.80;
    cfg->inner_lr = 0.20;
    cfg->outer_lr = 0.90;
    cfg->momentum = 0.35;
    cfg->staleness_decay = 0.10;
    cfg->consensus_blend = 0.25;
    cfg->max_tangent_norm = 4.0;
    cfg->local_noise = 0.05;
    cfg->speed_spread = 2.0;
    cfg->donor_lr = 0.5;
    cfg->donor_forget_tol = 1.0;
    cfg->donor_steps = 2u;
    cfg->eps = 1e-9;
    cfg->bpc_scale = 1000.0;
    cfg->value_bytes = sizeof(double);
    cfg->seed = 424242ull;
}

static double max_pool_shared_dist(const WuBuAetherSyncState *st)
{
    double worst = 0.0;
    for (size_t p = 0u; p < st->n_pools; p++) {
        if (!st->pools[p].online) continue;
        double d = wubu_absorb_dist(st->pools[p].local, st->shared, st->dim,
                                    st->curvature, 1e-9);
        if (!(d >= 0.0) || !isfinite(d)) return INFINITY;
        if (d > worst) worst = d;
    }
    return worst;
}

static double max_abs_vec(const double *x, size_t dim)
{
    double worst = 0.0;
    for (size_t i = 0u; i < dim; i++) {
        double a = fabs(x[i]);
        if (a > worst) worst = a;
    }
    return worst;
}

/* Independent reference: H local steps starting from `shared`. */
static int reference_local(const WuBuAetherSyncCfg *cfg, const double *shared,
                           const double *target, double *out)
{
    size_t dim = (size_t)cfg->dim;
    double *local = (double *)malloc(dim * sizeof(double));
    double *grad = (double *)malloc(dim * sizeof(double));
    double *tan = (double *)malloc(dim * sizeof(double));
    double *step = (double *)malloc(dim * sizeof(double));
    double *next = (double *)malloc(dim * sizeof(double));
    if (!local || !grad || !tan || !step || !next) {
        free(local); free(grad); free(tan); free(step); free(next);
        return -1;
    }
    memcpy(local, shared, dim * sizeof(double));
    double ratio = sqrt(cfg->max_bn2);
    for (size_t s = 0u; s < cfg->inner_steps; s++) {
        for (size_t j = 0u; j < dim; j++) grad[j] = local[j] - target[j];
        (void)wubu_riem_riemannian_grad(cfg->curvature, local, grad, tan, dim);
        (void)wubu_riem_clip_tangent(cfg->curvature, local, tan, dim,
                                     cfg->max_tangent_norm);
        for (size_t j = 0u; j < dim; j++) step[j] = -cfg->inner_lr * tan[j];
        wubu_riem_exp_map(cfg->curvature, local, step, next, dim);
        if (wubu_absorb_clamp(next, cfg->dim, cfg->curvature, ratio,
                              cfg->eps) != 0) {
            free(local); free(grad); free(tan); free(step); free(next);
            return -1;
        }
        memcpy(local, next, dim * sizeof(double));
    }
    memcpy(out, local, dim * sizeof(double));
    free(local); free(grad); free(tan); free(step); free(next);
    return 0;
}

int main(void)
{
    const size_t n_pools = 3u;
    const uint32_t dim = 12u;
    WuBuAetherSyncCfg cfg;
    fill_cfg(&cfg, n_pools, dim, 4u);
    size_t d = (size_t)dim;

    double start[12];
    double targets[3][12];
    for (size_t j = 0u; j < d; j++) {
        start[j] = 0.01 * (double)((int)(j % 5u) - 2);
        for (size_t p = 0u; p < n_pools; p++) {
            targets[p][j] = 0.05 * (double)((int)((p + j) % 7u) - 3);
        }
    }

    WuBuAetherSyncState st;
    memset(&st, 0, sizeof(st));
    if (wubu_aether_sync_init(&st, start, &cfg, NULL, NULL) != 0) {
        fprintf(stderr, "FAIL: wubu_aether_sync_init\n");
        return 1;
    }

    for (size_t p = 0u; p < n_pools; p++) {
        QuadCtx qc = { targets[p] };
        CHECK(wubu_aether_sync_run_local(&st, &cfg, p, quad_grad, &qc) == 0,
              "round 1 pool %zu local step", p);
    }
    WuBuAetherRoundReport rep;
    CHECK(wubu_aether_sync_outer_step(&st, &cfg, &rep) == 0 && rep.advanced,
          "round 1 outer step advanced");
    double drift_r1 = max_pool_shared_dist(&st);
    CHECK(drift_r1 <= 1e-12,
          "round 1 fast-weight broadcast: max pool-to-shared distance %.3e",
          drift_r1);
    CHECK(st.round == 1u && st.accepted_updates == 1u &&
          st.stalled_rounds == 0u, "round 1 counters");

    for (size_t p = 0u; p < n_pools; p++) {
        CHECK(!st.pools[p].fresh, "pool %zu fresh cleared after outer step", p);
        CHECK(max_abs_vec(st.pools[p].pseudo_grad, d) == 0.0,
              "pool %zu pseudo-grad cleared on broadcast", p);
        CHECK(st.pools[p].delta_norm == 0.0,
              "pool %zu delta_norm cleared on broadcast", p);
    }

    double shared_mid[12];
    memcpy(shared_mid, st.shared, d * sizeof(double));

    /* Round 2: pool 0 must start from the shared checkpoint. */
    double expected[12];
    if (reference_local(&cfg, shared_mid, targets[0], expected) != 0) {
        fprintf(stderr, "FAIL: reference_local\n");
        wubu_aether_sync_free(&st);
        return 1;
    }
    QuadCtx qc0 = { targets[0] };
    CHECK(wubu_aether_sync_run_local(&st, &cfg, 0u, quad_grad, &qc0) == 0,
          "round 2 pool 0 local step");
    double local_err = 0.0;
    for (size_t j = 0u; j < d; j++) {
        double e = fabs(st.pools[0].local[j] - expected[j]);
        if (e > local_err) local_err = e;
    }
    CHECK(local_err <= 1e-12,
          "round 2 local trajectory starts from broadcast shared (max err %.3e)",
          local_err);

    /* Tangent norm of the pseudo-gradient must equal the geodesic distance. */
    double tnorm = wubu_riem_tangent_norm(st.curvature, st.shared,
                                          st.pools[0].pseudo_grad, d);
    double gdist = wubu_absorb_dist(st.shared, st.pools[0].local, st.dim,
                                    st.curvature, cfg.eps);
    CHECK(isfinite(tnorm) && isfinite(gdist) && fabs(tnorm - gdist) <= 1e-9,
          "pseudo-grad tangent norm %.9f matches geodesic distance %.9f",
          tnorm, gdist);

    for (size_t p = 1u; p < n_pools; p++) {
        QuadCtx qc = { targets[p] };
        CHECK(wubu_aether_sync_run_local(&st, &cfg, p, quad_grad, &qc) == 0,
              "round 2 pool %zu local step", p);
    }
    CHECK(wubu_aether_sync_outer_step(&st, &cfg, &rep) == 0 && rep.advanced,
          "round 2 outer step advanced");
    double drift_r2 = max_pool_shared_dist(&st);
    CHECK(drift_r2 <= 1e-12,
          "round 2 fast-weight broadcast: max pool-to-shared distance %.3e",
          drift_r2);

    /* Offline pool keeps its replica (not overwritten) and resumes cleanly. */
    double offline_local[12];
    memcpy(offline_local, st.pools[1].local, d * sizeof(double));
    CHECK(wubu_aether_sync_set_pool_online(&st, 1u, false) == 0,
          "pool 1 goes offline");
    for (size_t p = 0u; p < n_pools; p++) {
        if (!st.pools[p].online) continue;
        QuadCtx qc = { targets[p] };
        CHECK(wubu_aether_sync_run_local(&st, &cfg, p, quad_grad, &qc) == 0,
              "round 3 pool %zu local step", p);
    }
    CHECK(wubu_aether_sync_outer_step(&st, &cfg, &rep) == 0 && rep.advanced &&
          rep.active_pools == n_pools - 1u, "round 3 outer step with drop");
    CHECK(memcmp(st.pools[1].local, offline_local, d * sizeof(double)) == 0,
          "offline pool replica untouched");
    CHECK(wubu_aether_sync_resume_pool(&st, 1u) == 0, "pool 1 resumes");
    double resume_dist = wubu_absorb_dist(st.pools[1].local, st.shared, st.dim,
                                          st.curvature, cfg.eps);
    CHECK(resume_dist <= 1e-12,
          "resumed pool starts at shared (distance %.3e)", resume_dist);
    CHECK(st.pools[1].staleness == 0.0 && !st.pools[1].fresh,
          "resumed pool state clean");

    printf("aether_sync_broadcast: drift_r1=%.3e drift_r2=%.3e "
           "local_err=%.3e resume_dist=%.3e\n",
           drift_r1, drift_r2, local_err, resume_dist);
    printf("=== Summary: %d passed, %d failed ===\n", g_pass, g_fail);
    wubu_aether_sync_free(&st);
    return g_fail == 0 ? 0 : 1;
}
