/*
 * test_aether_sync.c -- Unit tests + planted failing fixtures + deterministic
 * Gate AE report for the multi-pool AetherHub DiLoCo/Plato sync module.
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
        fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
    } \
} while (0)

typedef struct {
    size_t pools;
    size_t inner_steps;
    size_t rounds;
    size_t donors;
    uint32_t dim;
    uint64_t seed;
    double curvature;
    double max_bn2;
    double inner_lr;
    double outer_lr;
    double momentum;
    double staleness_decay;
    double consensus_blend;
    double max_tangent_norm;
    double local_noise;
    double speed_spread;
    double donor_lr;
    double donor_forget_tol;
    size_t donor_steps;
    double eps;
    double bpc_scale;
    double target_scale;
    double start_scale;
    size_t n_tokens_per_step;
    size_t value_bytes;
} TestCfg;

typedef struct {
    const double *target;
    bool produce_nan;
} QuadCtx;

static uint64_t rng_step(uint64_t *state)
{
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static double rng_unit(uint64_t *state)
{
    return (double)(rng_step(state) >> 11) * (1.0 / 9007199254740992.0);
}

static double rng_sym(uint64_t *state, double amp)
{
    return amp * (2.0 * rng_unit(state) - 1.0);
}

static int quad_grad(const double *w, size_t dim, void *ctx, double *grad_out)
{
    const QuadCtx *qc = (const QuadCtx *)ctx;
    if (!qc || !qc->target) return -1;
    for (size_t i = 0u; i < dim; i++) {
        grad_out[i] = qc->produce_nan ? (double)NAN : (w[i] - qc->target[i]);
    }
    return 0;
}

static double heldout_bpc(const double *x, const double *target, size_t dim,
                          double scale)
{
    double mse = 0.0;
    for (size_t i = 0u; i < dim; i++) {
        double d = x[i] - target[i];
        mse += d * d;
    }
    if (dim > 0u) mse /= (double)dim;
    return log2(1.0 + scale * mse);
}

static void fill_cfg(TestCfg *tc, WuBuAetherSyncCfg *cfg)
{
    memset(cfg, 0, sizeof(*cfg));
    cfg->n_pools = tc->pools;
    cfg->dim = tc->dim;
    cfg->inner_steps = tc->inner_steps;
    cfg->n_tokens_per_step = tc->n_tokens_per_step;
    cfg->curvature = tc->curvature;
    cfg->max_bn2 = tc->max_bn2;
    cfg->inner_lr = tc->inner_lr;
    cfg->outer_lr = tc->outer_lr;
    cfg->momentum = tc->momentum;
    cfg->staleness_decay = tc->staleness_decay;
    cfg->consensus_blend = tc->consensus_blend;
    cfg->max_tangent_norm = tc->max_tangent_norm;
    cfg->local_noise = tc->local_noise;
    cfg->speed_spread = tc->speed_spread;
    cfg->donor_lr = tc->donor_lr;
    cfg->donor_forget_tol = tc->donor_forget_tol;
    cfg->donor_steps = tc->donor_steps;
    cfg->eps = tc->eps;
    cfg->bpc_scale = tc->bpc_scale;
    cfg->value_bytes = tc->value_bytes;
    cfg->runtime_rows = 0u;
    cfg->runtime_dim = 0u;
    cfg->runtime_write_back = false;
    cfg->seed = tc->seed;
}

static void make_targets(const TestCfg *tc, double *global_target,
                         double *pool_targets, double *start)
{
    uint64_t rs = tc->seed ^ 0xa5a5a5a5ULL;
    size_t dim = (size_t)tc->dim;
    for (size_t j = 0u; j < dim; j++) {
        global_target[j] = rng_sym(&rs, tc->target_scale);
        start[j] = rng_sym(&rs, tc->start_scale);
    }
    for (size_t p = 0u; p < tc->pools; p++) {
        for (size_t j = 0u; j < dim; j++) {
            pool_targets[p * dim + j] =
                global_target[j] + rng_sym(&rs, tc->local_noise);
        }
    }
}

static int run_diloco(const TestCfg *tc, const WuBuAetherSyncCfg *cfg,
                      const double *start, const double *pool_targets,
                      const double *weights, const double *speeds,
                      const double *global_target, double *out_shared,
                      double *out_bpc, double *out_max_bn2,
                      size_t *out_stalled, size_t *out_dropped)
{
    WuBuAetherSyncState st;
    if (wubu_aether_sync_init(&st, start, cfg, weights, speeds) != 0) return -1;
    size_t dim = (size_t)tc->dim;
    double max_bn2 = 0.0;
    for (size_t r = 0u; r < tc->rounds; r++) {
        for (size_t p = 0u; p < tc->pools; p++) {
            QuadCtx qc;
            qc.target = pool_targets + p * dim;
            qc.produce_nan = false;
            if (wubu_aether_sync_run_local(&st, cfg, p, quad_grad, &qc) != 0) {
                wubu_aether_sync_free(&st);
                return -1;
            }
        }
        WuBuAetherRoundReport rep;
        if (wubu_aether_sync_outer_step(&st, cfg, &rep) != 0) {
            wubu_aether_sync_free(&st);
            return -1;
        }
        if (!rep.advanced) {
            wubu_aether_sync_free(&st);
            return -1;
        }
        if (rep.max_bn2 > max_bn2) max_bn2 = rep.max_bn2;
    }
    memcpy(out_shared, st.shared, dim * sizeof(double));
    *out_bpc = heldout_bpc(st.shared, global_target, dim, tc->bpc_scale);
    *out_max_bn2 = max_bn2;
    if (out_stalled) *out_stalled = st.stalled_rounds;
    if (out_dropped) *out_dropped = st.dropped_events;
    wubu_aether_sync_free(&st);
    return 0;
}

static int run_sync_control(const TestCfg *tc, const WuBuAetherSyncCfg *cfg,
                            const double *start, const double *pool_targets,
                            const double *global_target, double *out_shared,
                            double *out_bpc)
{
    size_t dim = (size_t)tc->dim;
    double *shared = (double *)malloc(dim * sizeof(double));
    double *grad = (double *)malloc(dim * sizeof(double));
    double *tang = (double *)malloc(dim * sizeof(double));
    double *step = (double *)malloc(dim * sizeof(double));
    double *next = (double *)malloc(dim * sizeof(double));
    if (!shared || !grad || !tang || !step || !next) {
        free(shared); free(grad); free(tang); free(step); free(next);
        return -1;
    }
    memcpy(shared, start, dim * sizeof(double));
    double ratio = sqrt(cfg->max_bn2);
    for (size_t r = 0u; r < tc->rounds; r++) {
        for (size_t s = 0u; s < tc->inner_steps; s++) {
            for (size_t j = 0u; j < dim; j++) grad[j] = 0.0;
            for (size_t p = 0u; p < tc->pools; p++) {
                for (size_t j = 0u; j < dim; j++) {
                    grad[j] += shared[j] - pool_targets[p * dim + j];
                }
            }
            for (size_t j = 0u; j < dim; j++) grad[j] /= (double)tc->pools;
            (void)wubu_riem_riemannian_grad(cfg->curvature, shared, grad,
                                            tang, dim);
            (void)wubu_riem_clip_tangent(cfg->curvature, shared, tang, dim,
                                         cfg->max_tangent_norm);
            for (size_t j = 0u; j < dim; j++) step[j] = -cfg->inner_lr * tang[j];
            wubu_riem_exp_map(cfg->curvature, shared, step, next, dim);
            if (wubu_absorb_clamp(next, cfg->dim, cfg->curvature, ratio,
                                  cfg->eps) != 0) {
                free(shared); free(grad); free(tang); free(step); free(next);
                return -1;
            }
            memcpy(shared, next, dim * sizeof(double));
        }
    }
    memcpy(out_shared, shared, dim * sizeof(double));
    *out_bpc = heldout_bpc(shared, global_target, dim, tc->bpc_scale);
    free(shared); free(grad); free(tang); free(step); free(next);
    return 0;
}

static int run_drop_join(const TestCfg *tc, const WuBuAetherSyncCfg *cfg,
                         const double *start, const double *pool_targets,
                         size_t *out_dropped_rounds, size_t *out_resumed,
                         size_t *out_stalled)
{
    WuBuAetherSyncState st;
    if (wubu_aether_sync_init(&st, start, cfg, NULL, NULL) != 0) return -1;
    size_t dim = (size_t)tc->dim;
    size_t drop_idx = tc->pools / 2u;

    QuadCtx qc0;
    qc0.target = pool_targets;
    qc0.produce_nan = false;
    if (wubu_aether_sync_run_local(&st, cfg, 0u, quad_grad, &qc0) != 0) {
        wubu_aether_sync_free(&st);
        return -1;
    }
    WuBuAetherRoundReport rep;
    if (wubu_aether_sync_outer_step(&st, cfg, &rep) != 0 || !rep.advanced) {
        wubu_aether_sync_free(&st);
        return -1;
    }

    if (wubu_aether_sync_set_pool_online(&st, drop_idx, false) != 0) {
        wubu_aether_sync_free(&st);
        return -1;
    }
    for (size_t p = 0u; p < tc->pools; p++) {
        if (st.pools[p].online) {
            QuadCtx qc;
            qc.target = pool_targets + p * dim;
            qc.produce_nan = false;
            if (wubu_aether_sync_run_local(&st, cfg, p, quad_grad, &qc) != 0) {
                wubu_aether_sync_free(&st);
                return -1;
            }
        }
    }
    if (wubu_aether_sync_outer_step(&st, cfg, &rep) != 0 || !rep.advanced) {
        wubu_aether_sync_free(&st);
        return -1;
    }
    *out_dropped_rounds = rep.active_pools == tc->pools - 1u ? 1u : 0u;
    *out_stalled = st.stalled_rounds;

    if (wubu_aether_sync_resume_pool(&st, drop_idx) != 0) {
        wubu_aether_sync_free(&st);
        return -1;
    }
    bool clean = st.pools[drop_idx].online &&
                 st.pools[drop_idx].staleness == 0.0 &&
                 memcmp(st.pools[drop_idx].local, st.shared,
                        dim * sizeof(double)) == 0;
    *out_resumed = clean ? 1u : 0u;

    for (size_t p = 0u; p < tc->pools; p++) {
        QuadCtx qc;
        qc.target = pool_targets + p * dim;
        qc.produce_nan = false;
        if (wubu_aether_sync_run_local(&st, cfg, p, quad_grad, &qc) != 0) {
            wubu_aether_sync_free(&st);
            return -1;
        }
    }
    if (wubu_aether_sync_outer_step(&st, cfg, &rep) != 0 || !rep.advanced) {
        wubu_aether_sync_free(&st);
        return -1;
    }
    if (rep.active_pools != tc->pools) *out_resumed = 0u;
    wubu_aether_sync_free(&st);
    return 0;
}

static int run_absorption(const TestCfg *tc, const WuBuAetherSyncCfg *cfg,
                          const double *start, const double *pool_targets,
                          const double *global_target, double *out_before,
                          double *out_after, double *out_max_bn2,
                          size_t *out_donors)
{
    size_t dim = (size_t)tc->dim;
    double *shared = (double *)malloc(dim * sizeof(double));
    double *donors = (double *)malloc(tc->donors * dim * sizeof(double));
    if (!shared || !donors) {
        free(shared);
        free(donors);
        return -1;
    }

    /* Start from a one-round DiLoCo checkpoint (noisy but trained). */
    WuBuAetherSyncState st;
    if (wubu_aether_sync_init(&st, start, cfg, NULL, NULL) != 0) {
        free(shared); free(donors);
        return -1;
    }
    for (size_t p = 0u; p < tc->pools; p++) {
        QuadCtx qc;
        qc.target = pool_targets + p * dim;
        qc.produce_nan = false;
        if (wubu_aether_sync_run_local(&st, cfg, p, quad_grad, &qc) != 0) {
            wubu_aether_sync_free(&st);
            free(shared); free(donors);
            return -1;
        }
    }
    WuBuAetherRoundReport rep;
    if (wubu_aether_sync_outer_step(&st, cfg, &rep) != 0) {
        wubu_aether_sync_free(&st);
        free(shared); free(donors);
        return -1;
    }
    memcpy(shared, st.shared, dim * sizeof(double));
    wubu_aether_sync_free(&st);
    *out_before = heldout_bpc(shared, global_target, dim, tc->bpc_scale);

    uint64_t rs = cfg->seed ^ 0x5eedd0a0ULL;
    double donor_noise = cfg->local_noise * 0.25;
    for (size_t d = 0u; d < tc->donors; d++) {
        for (size_t j = 0u; j < dim; j++) {
            donors[d * dim + j] =
                global_target[j] + rng_sym(&rs, donor_noise);
        }
    }
    WuBuAetherAbsorbReport ar;
    if (wubu_aether_absorb_donors(shared, cfg->dim, donors, tc->donors, cfg,
                                  &ar) != 0) {
        free(shared); free(donors);
        return -1;
    }
    *out_after = heldout_bpc(shared, global_target, dim, tc->bpc_scale);
    *out_max_bn2 = ar.max_bn2;
    *out_donors = ar.donors;
    free(shared);
    free(donors);
    return 0;
}

static void test_planted_fixtures(const TestCfg *tc,
                                  const WuBuAetherSyncCfg *cfg,
                                  bool *out_invalid_rejected,
                                  bool *out_out_of_ball,
                                  bool *out_nan_rejected,
                                  bool *out_offline_rejected,
                                  bool *out_comms_rejected)
{
    bool invalid = true;
    WuBuAetherSyncState st;
    memset(&st, 0, sizeof(st));
    double vec[4] = { 0.1, 0.2, 0.3, 0.4 };
    WuBuAetherSyncCfg bad = *cfg;
    bad.dim = 0u;
    invalid = invalid && (wubu_aether_sync_init(&st, vec, &bad, NULL, NULL) != 0);
    invalid = invalid && (wubu_aether_sync_init(&st, NULL, cfg, NULL, NULL) != 0);
    *out_invalid_rejected = invalid;

    double big[4] = { 100.0, -200.0, 50.0, 80.0 };
    double ratio = sqrt(cfg->max_bn2);
    bool clamped = (wubu_absorb_clamp(big, 4u, cfg->curvature, ratio,
                                      cfg->eps) == 0);
    double bn2 = wubu_aether_sync_bn2(big, 4u, cfg->curvature);
    *out_out_of_ball = clamped && bn2 >= 0.0 && bn2 <= cfg->max_bn2 + 1e-12;

    bool nan_rejected = false;
    size_t dim = (size_t)tc->dim;
    double *target = (double *)calloc(dim, sizeof(double));
    double *start = (double *)calloc(dim, sizeof(double));
    if (target && start && wubu_aether_sync_init(&st, start, cfg, NULL, NULL) == 0) {
        QuadCtx qc;
        qc.target = target;
        qc.produce_nan = true;
        nan_rejected = (wubu_aether_sync_run_local(&st, cfg, 0u, quad_grad, &qc) != 0);
        wubu_aether_sync_free(&st);
    }
    free(target);
    free(start);
    *out_nan_rejected = nan_rejected;

    bool offline_rejected = false;
    double *start2 = (double *)calloc(dim, sizeof(double));
    double *target2 = (double *)calloc(dim, sizeof(double));
    if (start2 && target2 &&
        wubu_aether_sync_init(&st, start2, cfg, NULL, NULL) == 0) {
        QuadCtx qc;
        qc.target = target2;
        qc.produce_nan = false;
        if (wubu_aether_sync_set_pool_online(&st, 0u, false) == 0) {
            offline_rejected =
                (wubu_aether_sync_run_local(&st, cfg, 0u, quad_grad, &qc) != 0);
        }
        wubu_aether_sync_free(&st);
    }
    free(start2);
    free(target2);
    *out_offline_rejected = offline_rejected;

    double dpt = 0.0, spt = 0.0;
    bool comms_ok = (wubu_aether_sync_comms(cfg, 0u, &dpt, &spt) != 0) &&
                    (wubu_aether_sync_comms(cfg, tc->pools + 1u, &dpt, &spt) != 0);
    *out_comms_rejected = comms_ok;
}

static void emit_json(FILE *f, const TestCfg *tc, double comms_reduction,
                      double diloco_bytes, double sync_bytes, double diloco_bpc,
                      double sync_bpc, double bpc_parity, double equal_bpc,
                      double hetero_bpc, double hetero_gap, double absorb_before,
                      double absorb_after, double absorb_delta,
                      double absorb_max_bn2, size_t absorb_donors,
                      size_t dropped_rounds, size_t resumed, size_t stalled,
                      double max_bn2, bool fixtures_ok,
                      const bool fx[5])
{
    fprintf(f, "{");
    fprintf(f, "\"schema\":\"wubu.aether_sync_gate_report/1\",");
    fprintf(f, "\"config\":{");
    fprintf(f, "\"pools\":%zu,\"inner_steps\":%zu,\"rounds\":%zu,\"donors\":%zu,",
            tc->pools, tc->inner_steps, tc->rounds, tc->donors);
    fprintf(f, "\"dim\":%u,\"curvature\":%.10g,\"max_bn2\":%.10g,\"seed\":%llu},",
            tc->dim, tc->curvature, tc->max_bn2,
            (unsigned long long)tc->seed);
    fprintf(f, "\"metrics\":{");
    fprintf(f, "\"pools\":%zu,\"inner_steps\":%zu,", tc->pools, tc->inner_steps);
    fprintf(f, "\"comms_reduction\":%.10g,", comms_reduction);
    fprintf(f, "\"diloco_bytes_per_token\":%.10g,", diloco_bytes);
    fprintf(f, "\"sync_bytes_per_token\":%.10g,", sync_bytes);
    fprintf(f, "\"diloco_bpc\":%.10g,\"sync_bpc\":%.10g,", diloco_bpc, sync_bpc);
    fprintf(f, "\"bpc_parity\":%.10g,", bpc_parity);
    fprintf(f, "\"equal_speed_bpc\":%.10g,\"hetero_bpc\":%.10g,",
            equal_bpc, hetero_bpc);
    fprintf(f, "\"hetero_gap\":%.10g,", hetero_gap);
    fprintf(f, "\"absorb_bpc_before\":%.10g,", absorb_before);
    fprintf(f, "\"absorb_bpc_after\":%.10g,", absorb_after);
    fprintf(f, "\"absorb_bpc_delta\":%.10g,", absorb_delta);
    fprintf(f, "\"absorb_max_bn2\":%.10g,", absorb_max_bn2);
    fprintf(f, "\"absorb_donors\":%zu,", absorb_donors);
    fprintf(f, "\"dropped_rounds\":%zu,\"resumed_pools\":%zu,",
            dropped_rounds, resumed);
    fprintf(f, "\"stalled_rounds\":%zu,", stalled);
    fprintf(f, "\"max_bn2\":%.10g,", max_bn2);
    fprintf(f, "\"finite\":%s},", fixtures_ok ? "true" : "false");
    fprintf(f, "\"fixtures\":{");
    fprintf(f, "\"invalid_args_rejected\":%s,", fx[0] ? "true" : "false");
    fprintf(f, "\"out_of_ball_rejected\":%s,", fx[1] ? "true" : "false");
    fprintf(f, "\"nan_objective_rejected\":%s,", fx[2] ? "true" : "false");
    fprintf(f, "\"offline_pool_rejected\":%s,", fx[3] ? "true" : "false");
    fprintf(f, "\"invalid_comms_rejected\":%s", fx[4] ? "true" : "false");
    fprintf(f, "}}");
}

int main(int argc, char **argv)
{
    TestCfg tc;
    memset(&tc, 0, sizeof(tc));
    tc.pools = 8u;
    tc.inner_steps = 100u;
    tc.rounds = 6u;
    tc.donors = 3u;
    tc.dim = 24u;
    tc.seed = 20261226ULL;
    tc.curvature = 1.0;
    tc.max_bn2 = 0.80;
    tc.inner_lr = 0.45;
    tc.outer_lr = 1.0;
    tc.momentum = 0.35;
    tc.staleness_decay = 0.10;
    tc.consensus_blend = 0.35;
    tc.max_tangent_norm = 4.0;
    tc.local_noise = 0.05;
    tc.speed_spread = 4.0;
    tc.donor_lr = 0.5;
    tc.donor_forget_tol = 1.0;
    tc.donor_steps = 4u;
    tc.eps = 1e-9;
    tc.bpc_scale = 1000.0;
    tc.target_scale = 0.20;
    tc.start_scale = 0.01;
    tc.n_tokens_per_step = 64u;
    tc.value_bytes = sizeof(double);

    const char *json_out = NULL;
    int gate_mode = 0;
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        const char *v = (i + 1 < argc) ? argv[i + 1] : NULL;
        if (strcmp(a, "--gate") == 0) {
            gate_mode = 1;
        } else if (strcmp(a, "--json-out") == 0 && v) {
            json_out = v; i++;
        } else if (strcmp(a, "--pools") == 0 && v) {
            tc.pools = (size_t)strtoul(v, NULL, 10); i++;
        } else if (strcmp(a, "--inner-steps") == 0 && v) {
            tc.inner_steps = (size_t)strtoul(v, NULL, 10); i++;
        } else if (strcmp(a, "--rounds") == 0 && v) {
            tc.rounds = (size_t)strtoul(v, NULL, 10); i++;
        } else if (strcmp(a, "--donors") == 0 && v) {
            tc.donors = (size_t)strtoul(v, NULL, 10); i++;
        } else if (strcmp(a, "--dim") == 0 && v) {
            tc.dim = (uint32_t)strtoul(v, NULL, 10); i++;
        } else if (strcmp(a, "--seed") == 0 && v) {
            tc.seed = (uint64_t)strtoull(v, NULL, 10); i++;
        } else if (strcmp(a, "--max-bn2") == 0 && v) {
            tc.max_bn2 = strtod(v, NULL); i++;
        } else if (strcmp(a, "--curvature") == 0 && v) {
            tc.curvature = strtod(v, NULL); i++;
        } else if (strcmp(a, "--speed-spread") == 0 && v) {
            tc.speed_spread = strtod(v, NULL); i++;
        } else if (strcmp(a, "--inner-lr") == 0 && v) {
            tc.inner_lr = strtod(v, NULL); i++;
        } else if (strcmp(a, "--outer-lr") == 0 && v) {
            tc.outer_lr = strtod(v, NULL); i++;
        } else if (strcmp(a, "--momentum") == 0 && v) {
            tc.momentum = strtod(v, NULL); i++;
        } else if (strcmp(a, "--local-noise") == 0 && v) {
            tc.local_noise = strtod(v, NULL); i++;
        } else if (strcmp(a, "--target-scale") == 0 && v) {
            tc.target_scale = strtod(v, NULL); i++;
        } else if (strcmp(a, "--start-scale") == 0 && v) {
            tc.start_scale = strtod(v, NULL); i++;
        } else if (strcmp(a, "--bpc-scale") == 0 && v) {
            tc.bpc_scale = strtod(v, NULL); i++;
        }
    }
    if (tc.pools < 2u) tc.pools = 2u;
    if (tc.dim < 4u) tc.dim = 4u;
    if (tc.rounds < 1u) tc.rounds = 1u;
    if (tc.donors < 1u) tc.donors = 1u;

    WuBuAetherSyncCfg cfg;
    fill_cfg(&tc, &cfg);

    size_t dim = (size_t)tc.dim;
    double *global_target = (double *)calloc(dim, sizeof(double));
    double *pool_targets = (double *)calloc(tc.pools * dim, sizeof(double));
    double *start = (double *)calloc(dim, sizeof(double));
    double *weights = (double *)calloc(tc.pools, sizeof(double));
    double *equal_speeds = (double *)calloc(tc.pools, sizeof(double));
    double *hetero_speeds = (double *)calloc(tc.pools, sizeof(double));
    double *shared_out = (double *)calloc(dim, sizeof(double));
    double *sync_out = (double *)calloc(dim, sizeof(double));
    double *equal_out = (double *)calloc(dim, sizeof(double));
    double *hetero_out = (double *)calloc(dim, sizeof(double));
    bool alloc_ok = global_target && pool_targets && start && weights &&
                    equal_speeds && hetero_speeds && shared_out && sync_out &&
                    equal_out && hetero_out;
    CHECK(alloc_ok, "allocation for sync fixtures");

    double comms_reduction = 0.0, diloco_bytes = 0.0, sync_bytes = 0.0;
    double diloco_bpc = 0.0, sync_bpc = 0.0, bpc_parity = 0.0;
    double equal_bpc = 0.0, hetero_bpc = 0.0, hetero_gap = 0.0;
    double absorb_before = 0.0, absorb_after = 0.0, absorb_delta = 0.0;
    double absorb_max_bn2 = 0.0, max_bn2 = 0.0;
    size_t absorb_donors = 0u, dropped_rounds = 0u, resumed = 0u, stalled = 0u;
    bool fixtures_ok = false;
    bool fx[5] = { false, false, false, false, false };

    if (alloc_ok) {
        make_targets(&tc, global_target, pool_targets, start);
        for (size_t p = 0u; p < tc.pools; p++) {
            weights[p] = 1.0;
            equal_speeds[p] = 1.0;
            double t = (tc.pools > 1u)
                ? (double)p / (double)(tc.pools - 1u) : 0.0;
            hetero_speeds[p] = 1.0 - (1.0 - 1.0 / tc.speed_spread) * t;
        }

        if (wubu_aether_sync_comms(&cfg, tc.pools, &diloco_bytes,
                                   &sync_bytes) == 0 && diloco_bytes > 0.0) {
            comms_reduction = sync_bytes / diloco_bytes;
        }

        if (run_diloco(&tc, &cfg, start, pool_targets, weights, equal_speeds,
                       global_target, shared_out, &diloco_bpc, &max_bn2,
                       &stalled, NULL) != 0) {
            CHECK(false, "DiLoCo run succeeded");
        }
        if (run_sync_control(&tc, &cfg, start, pool_targets, global_target,
                             sync_out, &sync_bpc) != 0) {
            CHECK(false, "synchronous control run succeeded");
        }
        bpc_parity = fabs(diloco_bpc - sync_bpc);

        double dummy_bn2 = 0.0;
        size_t dummy_stalled = 0u;
        if (run_diloco(&tc, &cfg, start, pool_targets, weights, equal_speeds,
                       global_target, equal_out, &equal_bpc, &dummy_bn2,
                       &dummy_stalled, NULL) != 0) {
            CHECK(false, "equal-speed hetero control run succeeded");
        }
        if (run_diloco(&tc, &cfg, start, pool_targets, weights, hetero_speeds,
                       global_target, hetero_out, &hetero_bpc, &dummy_bn2,
                       &dummy_stalled, NULL) != 0) {
            CHECK(false, "heterogeneous-speed run succeeded");
        }
        hetero_gap = fabs(hetero_bpc - equal_bpc);

        if (run_drop_join(&tc, &cfg, start, pool_targets, &dropped_rounds,
                          &resumed, &stalled) != 0) {
            CHECK(false, "drop/join scenario succeeded");
        } else {
            CHECK(dropped_rounds == 1u, "dropped pool excluded mid-round");
            CHECK(resumed == 1u, "resumed pool re-entered cleanly");
            CHECK(stalled == 0u, "dropped pool did not stall the outer step");
        }

        if (run_absorption(&tc, &cfg, start, pool_targets, global_target,
                           &absorb_before, &absorb_after, &absorb_max_bn2,
                           &absorb_donors) != 0) {
            CHECK(false, "Plato donor absorption succeeded");
        }
        absorb_delta = absorb_after - absorb_before;
        CHECK(absorb_donors == tc.donors, "all donor checkpoints absorbed");
        CHECK(absorb_max_bn2 <= cfg.max_bn2 + 1e-12,
              "absorbed checkpoint stays inside ball (%.6f <= %.6f)",
              absorb_max_bn2, cfg.max_bn2);

        test_planted_fixtures(&tc, &cfg, &fx[0], &fx[1], &fx[2], &fx[3], &fx[4]);
        fixtures_ok = fx[0] && fx[1] && fx[2] && fx[3] && fx[4];
        CHECK(fx[0], "planted fixture: invalid args rejected");
        CHECK(fx[1], "planted fixture: out-of-ball vector clamped");
        CHECK(fx[2], "planted fixture: NaN objective rejected");
        CHECK(fx[3], "planted fixture: offline pool excluded");
        CHECK(fx[4], "planted fixture: invalid comms config rejected");

        CHECK(comms_reduction > 1.0, "comms reduction measured (%g)", comms_reduction);
        CHECK(isfinite(diloco_bpc) && isfinite(sync_bpc),
              "held-out BPC finite (%g, %g)", diloco_bpc, sync_bpc);
        CHECK(isfinite(hetero_gap), "heterogeneity gap finite (%g)", hetero_gap);
        CHECK(isfinite(absorb_delta), "absorption BPC delta finite (%g)",
              absorb_delta);
        CHECK(max_bn2 <= cfg.max_bn2 + 1e-12,
              "DiLoCo checkpoint stays inside ball (%.6f <= %.6f)",
              max_bn2, cfg.max_bn2);

        printf("=== WuBu AetherHub sync test suite ===\n");
        printf("comms_reduction=%.6f diloco_bpc=%.8f sync_bpc=%.8f parity=%.8f\n",
               comms_reduction, diloco_bpc, sync_bpc, bpc_parity);
        printf("hetero_gap=%.8f absorb_delta=%+.8f absorb_max_bn2=%.6f max_bn2=%.6f\n",
               hetero_gap, absorb_delta, absorb_max_bn2, max_bn2);
        printf("dropped_rounds=%zu resumed_pools=%zu stalled_rounds=%zu\n",
               dropped_rounds, resumed, stalled);

        FILE *jf = stdout;
        if (gate_mode || json_out) {
            printf("AETHER_SYNC_GATE_JSON ");
        }
        if (json_out) {
            jf = fopen(json_out, "w");
            if (!jf) {
                fprintf(stderr, "FAIL: cannot write %s\n", json_out);
                g_fail++;
                jf = NULL;
            }
        }
        if (jf) {
            emit_json(jf, &tc, comms_reduction, diloco_bytes, sync_bytes,
                      diloco_bpc, sync_bpc, bpc_parity, equal_bpc, hetero_bpc,
                      hetero_gap, absorb_before, absorb_after, absorb_delta,
                      absorb_max_bn2, absorb_donors, dropped_rounds, resumed,
                      stalled, max_bn2, fixtures_ok, fx);
            if (jf == stdout) printf("\n");
            if (jf != stdout) fclose(jf);
        }
    }

    free(global_target);
    free(pool_targets);
    free(start);
    free(weights);
    free(equal_speeds);
    free(hetero_speeds);
    free(shared_out);
    free(sync_out);
    free(equal_out);
    free(hetero_out);

    printf("=== Summary: %d passed, %d failed ===\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}