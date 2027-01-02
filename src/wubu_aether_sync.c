/*
 * wubu_aether_sync.c -- Multi-pool AetherHub synchronization with Nesterov
 * outer momentum and geodesic absorption into a shared Poincare ball.
 */
#include "wubu_aether_sync.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static bool aether_finite(double v)
{
    return isfinite(v);
}

bool wubu_aether_sync_vec_finite(const double *x, size_t dim)
{
    if (!x || dim == 0u) return false;
    for (size_t i = 0u; i < dim; i++) {
        if (!aether_finite(x[i])) return false;
    }
    return true;
}

static double aether_norm(const double *x, size_t dim)
{
    double acc = 0.0;
    for (size_t i = 0u; i < dim; i++) acc += x[i] * x[i];
    return sqrt(acc);
}

double wubu_aether_sync_bn2(const double *x, uint32_t dim, double curvature)
{
    if (!x || dim == 0u || !(curvature > 0.0)) return -1.0;
    double acc = 0.0;
    for (uint32_t i = 0u; i < dim; i++) {
        if (!aether_finite(x[i])) return -1.0;
        acc += x[i] * x[i];
    }
    return curvature * acc;
}

static bool aether_cfg_valid(const WuBuAetherSyncCfg *cfg)
{
    if (!cfg) return false;
    if (cfg->n_pools == 0u || cfg->dim == 0u) return false;
    if (cfg->inner_steps == 0u || cfg->n_tokens_per_step == 0u) return false;
    if (!aether_finite(cfg->curvature) || !(cfg->curvature > 0.0)) return false;
    if (!aether_finite(cfg->max_bn2) ||
        !(cfg->max_bn2 > 0.0) || !(cfg->max_bn2 < 1.0)) return false;
    if (!aether_finite(cfg->inner_lr) || !(cfg->inner_lr > 0.0)) return false;
    if (!aether_finite(cfg->outer_lr) || !(cfg->outer_lr > 0.0)) return false;
    if (!aether_finite(cfg->momentum) ||
        cfg->momentum < 0.0 || cfg->momentum >= 1.0) return false;
    if (!aether_finite(cfg->staleness_decay) || cfg->staleness_decay < 0.0)
        return false;
    if (!aether_finite(cfg->consensus_blend) ||
        cfg->consensus_blend < 0.0 || cfg->consensus_blend > 1.0) return false;
    if (!aether_finite(cfg->max_tangent_norm) ||
        !(cfg->max_tangent_norm > 0.0)) return false;
    if (!aether_finite(cfg->local_noise) || cfg->local_noise < 0.0) return false;
    if (!aether_finite(cfg->speed_spread) || !(cfg->speed_spread >= 1.0))
        return false;
    if (!aether_finite(cfg->donor_lr) || !(cfg->donor_lr > 0.0)) return false;
    if (!aether_finite(cfg->donor_forget_tol) || cfg->donor_forget_tol < 0.0)
        return false;
    if (cfg->donor_steps == 0u) return false;
    if (!aether_finite(cfg->eps) || !(cfg->eps > 0.0) || !(cfg->eps < 1.0))
        return false;
    if (!aether_finite(cfg->bpc_scale) || !(cfg->bpc_scale > 0.0)) return false;
    if (cfg->value_bytes == 0u) return false;
    return true;
}

int wubu_aether_sync_init(WuBuAetherSyncState *st,
                          const double *shared,
                          const WuBuAetherSyncCfg *cfg,
                          const double *pool_weights,
                          const double *pool_speeds)
{
    if (!st || !shared || !aether_cfg_valid(cfg) ||
        !wubu_aether_sync_vec_finite(shared, (size_t)cfg->dim)) return -1;
    memset(st, 0, sizeof(*st));
    size_t dim = (size_t)cfg->dim;
    double ratio = sqrt(cfg->max_bn2);
    if (!(ratio > 0.0) || !(ratio < 1.0)) return -1;

    st->shared = (double *)malloc(dim * sizeof(double));
    st->velocity = (double *)calloc(dim, sizeof(double));
    st->grad_buf = (double *)calloc(dim, sizeof(double));
    st->tangent_buf = (double *)calloc(dim, sizeof(double));
    st->step_buf = (double *)calloc(dim, sizeof(double));
    st->next_buf = (double *)calloc(dim, sizeof(double));
    st->pools = (WuBuAetherPool *)calloc(cfg->n_pools, sizeof(WuBuAetherPool));
    if (!st->shared || !st->velocity || !st->grad_buf || !st->tangent_buf ||
        !st->step_buf || !st->next_buf || !st->pools) {
        wubu_aether_sync_free(st);
        return -1;
    }
    memcpy(st->shared, shared, dim * sizeof(double));
    if (wubu_absorb_clamp(st->shared, cfg->dim, cfg->curvature, ratio,
                          cfg->eps) != 0) {
        wubu_aether_sync_free(st);
        return -1;
    }

    st->dim = cfg->dim;
    st->curvature = cfg->curvature;
    st->n_pools = cfg->n_pools;
    st->max_speed = 0.0;
    for (size_t p = 0u; p < cfg->n_pools; p++) {
        WuBuAetherPool *pool = &st->pools[p];
        pool->id = p;
        pool->weight = pool_weights ? pool_weights[p] : 1.0;
        pool->speed_scale = pool_speeds ? pool_speeds[p] : 1.0;
        if (!aether_finite(pool->weight) || !(pool->weight > 0.0) ||
            !aether_finite(pool->speed_scale) || !(pool->speed_scale > 0.0)) {
            wubu_aether_sync_free(st);
            return -1;
        }
        pool->local = (double *)malloc(dim * sizeof(double));
        pool->pseudo_grad = (double *)calloc(dim, sizeof(double));
        if (!pool->local || !pool->pseudo_grad) {
            wubu_aether_sync_free(st);
            return -1;
        }
        memcpy(pool->local, st->shared, dim * sizeof(double));
        pool->online = true;
        pool->fresh = false;
        pool->staleness = 0.0;
        if (pool->speed_scale > st->max_speed) st->max_speed = pool->speed_scale;
    }
    st->max_bn2_seen = wubu_aether_sync_bn2(st->shared, cfg->dim, cfg->curvature);
    if (st->max_bn2_seen < 0.0) {
        wubu_aether_sync_free(st);
        return -1;
    }
    st->initialized = true;
    return 0;
}

void wubu_aether_sync_free(WuBuAetherSyncState *st)
{
    if (!st) return;
    if (st->pools) {
        for (size_t p = 0u; p < st->n_pools; p++) {
            free(st->pools[p].local);
            free(st->pools[p].pseudo_grad);
        }
        free(st->pools);
    }
    free(st->shared);
    free(st->velocity);
    free(st->grad_buf);
    free(st->tangent_buf);
    free(st->step_buf);
    free(st->next_buf);
    memset(st, 0, sizeof(*st));
}

static int aether_reset_pool(WuBuAetherSyncState *st, size_t pool_idx)
{
    if (!st || !st->initialized || pool_idx >= st->n_pools) return -1;
    WuBuAetherPool *pool = &st->pools[pool_idx];
    size_t dim = (size_t)st->dim;
    memcpy(pool->local, st->shared, dim * sizeof(double));
    memset(pool->pseudo_grad, 0, dim * sizeof(double));
    pool->delta_norm = 0.0;
    pool->staleness = 0.0;
    pool->fresh = false;
    pool->local_steps = 0u;
    return 0;
}

/* DiLoCo fast-weight broadcast: every online replica restarts the next round
 * from the shared checkpoint, so the pseudo-gradient measures only the
 * current round's local trajectory and never accumulated earlier drift. */
static void aether_broadcast_shared(WuBuAetherSyncState *st)
{
    size_t dim = (size_t)st->dim;
    for (size_t p = 0u; p < st->n_pools; p++) {
        WuBuAetherPool *pool = &st->pools[p];
        if (!pool->online) continue;
        memcpy(pool->local, st->shared, dim * sizeof(double));
        memset(pool->pseudo_grad, 0, dim * sizeof(double));
        pool->delta_norm = 0.0;
        pool->fresh = false;
    }
}

int wubu_aether_sync_set_pool_online(WuBuAetherSyncState *st,
                                     size_t pool_idx, bool online)
{
    if (!st || !st->initialized || pool_idx >= st->n_pools) return -1;
    WuBuAetherPool *pool = &st->pools[pool_idx];
    if (!online) {
        if (pool->online) st->dropped_events++;
        pool->online = false;
        pool->fresh = false;
        return 0;
    }
    pool->online = true;
    return aether_reset_pool(st, pool_idx);
}

int wubu_aether_sync_resume_pool(WuBuAetherSyncState *st, size_t pool_idx)
{
    return wubu_aether_sync_set_pool_online(st, pool_idx, true);
}

static size_t aether_pool_steps(const WuBuAetherSyncState *st,
                                const WuBuAetherSyncCfg *cfg,
                                const WuBuAetherPool *pool)
{
    double ratio = 1.0;
    if (st->max_speed > 0.0 && pool->speed_scale < st->max_speed) {
        ratio = pool->speed_scale / st->max_speed;
    }
    double scaled = (double)cfg->inner_steps * ratio;
    if (!(scaled >= 1.0)) return 1u;
    size_t steps = (size_t)ceil(scaled);
    if (steps > cfg->inner_steps) steps = cfg->inner_steps;
    if (steps == 0u) steps = 1u;
    return steps;
}

int wubu_aether_sync_run_local(WuBuAetherSyncState *st,
                               const WuBuAetherSyncCfg *cfg,
                               size_t pool_idx,
                               WuBuAetherLocalGradFn fn,
                               void *ctx)
{
    if (!st || !cfg || !st->initialized || !fn ||
        pool_idx >= st->n_pools) return -1;
    WuBuAetherPool *pool = &st->pools[pool_idx];
    if (!pool->online) return -1;
    size_t dim = (size_t)st->dim;
    double c = cfg->curvature;
    double ratio = sqrt(cfg->max_bn2);
    size_t steps = aether_pool_steps(st, cfg, pool);
    if (steps == 0u) steps = 1u;

    for (size_t s = 0u; s < steps; s++) {
        if (fn(pool->local, dim, ctx, st->grad_buf) != 0) return -1;
        if (!wubu_aether_sync_vec_finite(st->grad_buf, dim)) return -1;
        (void)wubu_riem_riemannian_grad(c, pool->local, st->grad_buf,
                                        st->tangent_buf, dim);
        if (!wubu_aether_sync_vec_finite(st->tangent_buf, dim)) return -1;
        (void)wubu_riem_clip_tangent(c, pool->local, st->tangent_buf, dim,
                                     cfg->max_tangent_norm);
        for (size_t j = 0u; j < dim; j++) {
            st->step_buf[j] = -cfg->inner_lr * st->tangent_buf[j];
        }
        wubu_riem_exp_map(c, pool->local, st->step_buf, st->next_buf, dim);
        if (wubu_absorb_clamp(st->next_buf, cfg->dim, c, ratio,
                              cfg->eps) != 0) return -1;
        memcpy(pool->local, st->next_buf, dim * sizeof(double));
    }

    wubu_riem_log_map(c, st->shared, pool->local, pool->pseudo_grad, dim);
    if (!wubu_aether_sync_vec_finite(pool->pseudo_grad, dim)) return -1;
    pool->delta_norm = wubu_absorb_dist(st->shared, pool->local, cfg->dim,
                                        c, cfg->eps);
    if (!(pool->delta_norm >= 0.0)) return -1;
    pool->fresh = true;
    pool->local_steps += (uint64_t)steps;
    return 0;
}

int wubu_aether_sync_outer_step(WuBuAetherSyncState *st,
                                const WuBuAetherSyncCfg *cfg,
                                WuBuAetherRoundReport *report)
{
    if (!st || !cfg || !st->initialized) return -1;
    size_t dim = (size_t)st->dim;
    double c = cfg->curvature;
    double ratio = sqrt(cfg->max_bn2);

    if (report) memset(report, 0, sizeof(*report));

    size_t active = 0u;
    size_t dropped = 0u;
    double weight_sum = 0.0;
    double delta_sum = 0.0;
    for (size_t j = 0u; j < dim; j++) st->next_buf[j] = 0.0;

    for (size_t p = 0u; p < st->n_pools; p++) {
        WuBuAetherPool *pool = &st->pools[p];
        if (!pool->online) {
            dropped++;
            pool->fresh = false;
            pool->staleness += 1.0;
            continue;
        }
        if (!pool->fresh) {
            pool->staleness += 1.0;
            continue;
        }
        double denom = 1.0 + cfg->staleness_decay * pool->staleness;
        if (!(denom > cfg->eps)) denom = cfg->eps;
        double w_eff = pool->weight / denom;
        if (!aether_finite(w_eff) || !(w_eff > 0.0)) continue;
        for (size_t j = 0u; j < dim; j++) {
            st->next_buf[j] += w_eff * pool->pseudo_grad[j];
        }
        weight_sum += w_eff;
        delta_sum += pool->delta_norm;
        active++;
    }

    if (active == 0u || !(weight_sum > cfg->eps)) {
        aether_broadcast_shared(st);
        st->stalled_rounds++;
        st->round++;
        if (report) {
            report->dropped_pools = dropped;
            report->advanced = false;
        }
        return 0;
    }

    for (size_t j = 0u; j < dim; j++) st->next_buf[j] /= weight_sum;
    for (size_t j = 0u; j < dim; j++) {
        st->velocity[j] = cfg->momentum * st->velocity[j] + st->next_buf[j];
    }
    for (size_t j = 0u; j < dim; j++) {
        double nesterov = st->next_buf[j] + cfg->momentum * st->velocity[j];
        st->step_buf[j] = (1.0 - cfg->consensus_blend) *
                          cfg->outer_lr * nesterov;
    }

    const double **pts = (const double **)malloc(active * sizeof(double *));
    double *wts = (double *)malloc(active * sizeof(double));
    if (!pts || !wts) {
        free(pts);
        free(wts);
        return -1;
    }
    size_t k = 0u;
    double wsum_consensus = 0.0;
    for (size_t p = 0u; p < st->n_pools; p++) {
        WuBuAetherPool *pool = &st->pools[p];
        if (!pool->online || !pool->fresh) continue;
        double denom = 1.0 + cfg->staleness_decay * pool->staleness;
        if (!(denom > cfg->eps)) denom = cfg->eps;
        pts[k] = pool->local;
        wts[k] = pool->weight / denom;
        wsum_consensus += wts[k];
        k++;
    }
    if (st->curvature > 0.0 && k > 0u && wsum_consensus > cfg->eps &&
        cfg->consensus_blend > 0.0) {
        int em_rc = wubu_riem_einstein_midpoint(c, pts, wts, k, st->grad_buf, dim);
        if (em_rc == 0 && wubu_aether_sync_vec_finite(st->grad_buf, dim)) {
            wubu_riem_log_map(c, st->shared, st->grad_buf, st->tangent_buf, dim);
            if (wubu_aether_sync_vec_finite(st->tangent_buf, dim)) {
                for (size_t j = 0u; j < dim; j++) {
                    st->step_buf[j] += cfg->consensus_blend * st->tangent_buf[j];
                }
            }
        }
    }
    free(pts);
    free(wts);

    double update_norm = aether_norm(st->step_buf, dim);
    wubu_riem_exp_map(c, st->shared, st->step_buf, st->next_buf, dim);
    if (wubu_absorb_clamp(st->next_buf, cfg->dim, c, ratio,
                          cfg->eps) != 0) return -1;
    if (!wubu_aether_sync_vec_finite(st->next_buf, dim)) return -1;
    memcpy(st->shared, st->next_buf, dim * sizeof(double));

    for (size_t p = 0u; p < st->n_pools; p++) {
        WuBuAetherPool *pool = &st->pools[p];
        if (pool->online && pool->fresh) pool->staleness = 0.0;
    }
    aether_broadcast_shared(st);

    double bn2 = wubu_aether_sync_bn2(st->shared, cfg->dim, c);
    if (bn2 < 0.0) return -1;
    if (bn2 > st->max_bn2_seen) st->max_bn2_seen = bn2;
    st->accepted_updates++;
    st->round++;

    if (report) {
        report->active_pools = active;
        report->dropped_pools = dropped;
        report->effective_weight_sum = weight_sum;
        report->mean_geodesic_delta = delta_sum / (double)active;
        report->momentum_norm = aether_norm(st->velocity, dim);
        report->update_norm = update_norm;
        report->max_bn2 = bn2;
        report->advanced = true;
    }
    return 0;
}

int wubu_aether_sync_comms(const WuBuAetherSyncCfg *cfg, size_t active_pools,
                           double *diloco_bytes_per_token,
                           double *sync_bytes_per_token)
{
    if (!cfg || !diloco_bytes_per_token || !sync_bytes_per_token) return -1;
    if (cfg->n_pools == 0u || active_pools == 0u || cfg->dim == 0u ||
        cfg->inner_steps == 0u || cfg->n_tokens_per_step == 0u ||
        cfg->value_bytes == 0u) return -1;
    if (active_pools > cfg->n_pools) return -1;

    double tokens = (double)active_pools * (double)cfg->inner_steps *
                    (double)cfg->n_tokens_per_step;
    double param_bytes = (double)cfg->dim * (double)cfg->value_bytes;
    double diloco = ((double)active_pools + 1.0) * param_bytes;
    double sync = (double)active_pools * (double)cfg->inner_steps * 2.0 *
                  param_bytes;
    *diloco_bytes_per_token = diloco / tokens;
    *sync_bytes_per_token = sync / tokens;
    if (!aether_finite(*diloco_bytes_per_token) ||
        !aether_finite(*sync_bytes_per_token)) return -1;
    return 0;
}

int wubu_aether_absorb_donors(double *shared, uint32_t dim,
                              const double *donors, size_t n_donors,
                              const WuBuAetherSyncCfg *cfg,
                              WuBuAetherAbsorbReport *report)
{
    if (report) memset(report, 0, sizeof(*report));
    if (!shared || !donors || n_donors == 0u || !cfg || dim == 0u ||
        cfg->donor_steps == 0u) return -1;
    size_t nd = (size_t)n_donors * (size_t)dim;
    if (nd / (size_t)dim != n_donors) return -1;
    if (!wubu_aether_sync_vec_finite(shared, (size_t)dim) ||
        !wubu_aether_sync_vec_finite(donors, nd)) return -1;
    if (!aether_finite(cfg->curvature) || !(cfg->curvature > 0.0) ||
        !aether_finite(cfg->max_bn2) ||
        !(cfg->max_bn2 > 0.0) || !(cfg->max_bn2 < 1.0) ||
        !aether_finite(cfg->donor_lr) || !(cfg->donor_lr > 0.0) ||
        !aether_finite(cfg->donor_forget_tol) || cfg->donor_forget_tol < 0.0 ||
        !aether_finite(cfg->eps) || !(cfg->eps > 0.0) || !(cfg->eps < 1.0))
        return -1;

    double ratio = sqrt(cfg->max_bn2);
    double c = cfg->curvature;
    double *before = (double *)malloc((size_t)dim * sizeof(double));
    if (!before) return -1;
    memcpy(before, shared, (size_t)dim * sizeof(double));

    WuBuAbsorbGraftCfg gcfg;
    memset(&gcfg, 0, sizeof(gcfg));
    gcfg.c_start = c;
    gcfg.c_end = c;
    gcfg.warmup_steps = 0u;
    gcfg.total_steps = n_donors * cfg->donor_steps;
    gcfg.replay_fraction = 1.0;
    gcfg.lr = cfg->donor_lr;
    gcfg.forget_tol = cfg->donor_forget_tol;
    gcfg.max_norm_ratio = ratio;
    gcfg.eps = cfg->eps;
    gcfg.seed = cfg->seed;

    WuBuAbsorbGraftState gst;
    memset(&gst, 0, sizeof(gst));
    if (wubu_absorb_graft_init(&gst, 1u, dim, shared, shared, &gcfg) != 0) {
        free(before);
        return -1;
    }

    double dist_before = 0.0;
    for (size_t i = 0u; i < n_donors; i++) {
        double d = wubu_absorb_dist(shared, donors + i * (size_t)dim, dim, c,
                                    cfg->eps);
        if (!(d >= 0.0)) {
            wubu_absorb_graft_free(&gst);
            free(before);
            return -1;
        }
        dist_before += d;
    }

    size_t accepted = 0u, rejected = 0u;
    for (size_t i = 0u; i < n_donors; i++) {
        const double *target = donors + i * (size_t)dim;
        for (size_t s = 0u; s < cfg->donor_steps; s++) {
            bool ok = false;
            double lb = 0.0, la = 0.0;
            if (wubu_absorb_graft_step(&gst, &gcfg, target, 1u, &ok, &lb,
                                       &la) != 0) {
                wubu_absorb_graft_free(&gst);
                free(before);
                return -1;
            }
            if (ok) accepted++;
            else rejected++;
        }
    }

    memcpy(shared, gst.student, (size_t)dim * sizeof(double));
    if (wubu_absorb_clamp(shared, dim, c, ratio, cfg->eps) != 0) {
        wubu_absorb_graft_free(&gst);
        free(before);
        return -1;
    }
    double dist_after = 0.0;
    for (size_t i = 0u; i < n_donors; i++) {
        double d = wubu_absorb_dist(shared, donors + i * (size_t)dim, dim, c,
                                    cfg->eps);
        if (!(d >= 0.0)) {
            wubu_absorb_graft_free(&gst);
            free(before);
            return -1;
        }
        dist_after += d;
    }

    double shift = wubu_absorb_dist(before, shared, dim, c, cfg->eps);
    double bn2 = wubu_aether_sync_bn2(shared, dim, c);
    bool finite = wubu_aether_sync_vec_finite(shared, (size_t)dim) &&
                  aether_finite(shift) && bn2 >= 0.0;

    if (report) {
        report->donors = n_donors;
        report->accepted_steps = accepted;
        report->rejected_steps = rejected;
        report->mean_donor_distance_before = dist_before / (double)n_donors;
        report->mean_donor_distance_after = dist_after / (double)n_donors;
        report->shared_shift = shift;
        report->max_bn2 = bn2;
        report->finite = finite;
    }
    wubu_absorb_graft_free(&gst);
    free(before);
    return finite ? 0 : -1;
}

int wubu_aether_sync_runtime_absorb(const char *student_ckpt,
                                    const char *teacher_ckpt,
                                    const char *out_ckpt,
                                    const WuBuAetherSyncCfg *cfg,
                                    WuBuAbsorbRuntimeReport *report)
{
    if (!student_ckpt || !teacher_ckpt || !out_ckpt || !cfg) return -1;
    if (!aether_finite(cfg->curvature) || !(cfg->curvature > 0.0) ||
        !aether_finite(cfg->max_bn2) ||
        !(cfg->max_bn2 > 0.0) || !(cfg->max_bn2 < 1.0) ||
        !aether_finite(cfg->eps) || !(cfg->eps > 0.0) || !(cfg->eps < 1.0))
        return -1;
    WuBuAbsorbRuntimeCfg rcfg;
    memset(&rcfg, 0, sizeof(rcfg));
    wubu_absorb_align_default_cfg(&rcfg.align);
    rcfg.align.target_curvature = cfg->curvature;
    rcfg.align.max_norm_ratio = sqrt(cfg->max_bn2);
    rcfg.align.eps = cfg->eps;
    rcfg.n_rows = cfg->runtime_rows;
    rcfg.dim = cfg->runtime_dim;
    rcfg.write_back = cfg->runtime_write_back;
    return wubu_absorb_runtime_hook(student_ckpt, teacher_ckpt, out_ckpt,
                                    &rcfg, report);
}