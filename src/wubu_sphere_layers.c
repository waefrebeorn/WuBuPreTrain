/*
 * wubu_sphere_layers.c -- WuBu nested sphere layers (see header for theory).
 *
 * References:
 *   arXiv:2612.09932  Bergman-ball interacting-particle swarms; real Poincare
 *                     diastasis D_nu = 2 nu log cosh d and equivariant flows.
 *   arXiv:2609.28248  hyperbolix: exact isometries between Poincare ball,
 *                     hyperboloid, and proper velocity models.
 *   arXiv:2606.30634  PipeDream-2BW one-step gradient delay (commit ecdfc19).
 */
#include "wubu_sphere_layers.h"
#include "wubu_ball_linsep.h"
#include "wubu_space.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#define WUBU_SPHERE_PI 3.14159265358979323846

static double sphere_norm2(const double *x, uint32_t dim)
{
    double sum = 0.0;
    for (uint32_t i = 0; i < dim; ++i) sum += x[i] * x[i];
    return sum;
}

static double sphere_closure_limit(double c, double max_bn2)
{
    double limit = max_bn2;
    double ball_limit = (1.0 - 1e-6) / c;
    if (limit > ball_limit) limit = ball_limit;
    if (limit > WUBU_SPHERE_DEFAULT_MAX_BN2) limit = WUBU_SPHERE_DEFAULT_MAX_BN2;
    if (limit < 0.0) limit = 0.0;
    return limit;
}

static double sphere_clamp_closure(double c, double *x, uint32_t dim,
                                   double max_bn2)
{
    double limit = sphere_closure_limit(c, max_bn2);
    double r2 = sphere_norm2(x, dim);
    if (r2 > limit && r2 > 0.0) {
        double scale = sqrt(limit / r2);
        for (uint32_t i = 0; i < dim; ++i) x[i] *= scale;
        r2 = limit;
    }
    return r2;
}

static uint64_t sphere_rng_next(uint64_t *state)
{
    uint64_t x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    return x;
}

static double sphere_rng_signed(uint64_t *state)
{
    double u = (double)(sphere_rng_next(state) >> 11) * (1.0 / 9007199254740992.0);
    return 2.0 * u - 1.0;
}

void wubu_sphere_stack_default_cfg(WuBuSphereStackCfg *cfg, uint32_t dim,
                                   uint32_t n_layers, const double *shell_r2)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->dim = dim;
    cfg->n_layers = n_layers;
    cfg->c = 1.0;
    cfg->max_bn2 = WUBU_SPHERE_DEFAULT_MAX_BN2;
    for (uint32_t l = 0; l < n_layers && l < WUBU_SPHERE_MAX_LAYERS; ++l) {
        cfg->shell_r2[l] = shell_r2 ? shell_r2[l]
                                    : (0.10 + 0.15 * (double)l);
        if (cfg->shell_r2[l] < 1e-4) cfg->shell_r2[l] = 0.10;
        if (cfg->shell_r2[l] >= cfg->max_bn2) {
            cfg->shell_r2[l] = cfg->max_bn2 * 0.9;
        }
    }
    cfg->anim_gain = 0.20;
    cfg->anim_damping = 0.80;
    cfg->anim_step = 0.05;
    cfg->anim_speed = 0.10;
    cfg->shell_beta = 6.0;
    cfg->encode_gain = 0.25;
    cfg->async_lr = 0.20;
    cfg->async_ef = 1.0;
}

int wubu_sphere_stack_init(WuBuSphereStack *stack,
                           const WuBuSphereStackCfg *cfg, uint64_t seed)
{
    if (!stack || !cfg) return -1;
    if (cfg->dim == 0u || cfg->dim > WUBU_SPHERE_MAX_DIM) return -1;
    if (cfg->n_layers == 0u || cfg->n_layers > WUBU_SPHERE_MAX_LAYERS) return -1;
    if (!(cfg->c > 0.0) || !isfinite(cfg->c)) return -1;
    double max_bn2 = cfg->max_bn2 > 0.0 ? cfg->max_bn2
                                        : WUBU_SPHERE_DEFAULT_MAX_BN2;
    if (max_bn2 > WUBU_SPHERE_DEFAULT_MAX_BN2) {
        max_bn2 = WUBU_SPHERE_DEFAULT_MAX_BN2;
    }
    if (!(max_bn2 > 1e-4)) return -1;

    memset(stack, 0, sizeof(*stack));
    stack->cfg = *cfg;
    stack->cfg.max_bn2 = max_bn2;
    if (!(stack->cfg.anim_gain > 0.0)) stack->cfg.anim_gain = 0.20;
    if (!(stack->cfg.anim_damping > 0.0)) stack->cfg.anim_damping = 0.80;
    if (!(stack->cfg.anim_step > 0.0)) stack->cfg.anim_step = 0.05;
    if (!(stack->cfg.anim_speed > 0.0)) stack->cfg.anim_speed = 0.10;
    if (!(stack->cfg.shell_beta > 0.0)) stack->cfg.shell_beta = 6.0;
    if (!(stack->cfg.encode_gain > 0.0)) stack->cfg.encode_gain = 0.25;
    if (!(stack->cfg.async_lr > 0.0)) stack->cfg.async_lr = 0.20;
    if (!(stack->cfg.async_ef > 0.0)) stack->cfg.async_ef = 1.0;

    uint64_t rng = seed ? seed : 0x9E3779B97F4A7C15ULL;
    for (uint32_t l = 0; l < stack->cfg.n_layers; ++l) {
        double r2 = stack->cfg.shell_r2[l];
        if (!(r2 > 0.0) || r2 >= max_bn2 || stack->cfg.c * r2 >= 1.0) return -1;
        double radius = sqrt(r2);
        double angle = 2.0 * WUBU_SPHERE_PI * (double)l /
                       (double)stack->cfg.n_layers;
        if (stack->cfg.dim == 1u) {
            stack->pos[l][0] = (l & 1u) ? -radius : radius;
        } else {
            stack->pos[l][0] = radius * cos(angle);
            stack->pos[l][1] = radius * sin(angle);
            for (uint32_t i = 2u; i < stack->cfg.dim; ++i) {
                stack->pos[l][i] = 0.02 * radius * sphere_rng_signed(&rng);
            }
        }
        stack->phase[l] = angle;
        stack->est_r2[l] = 0.25 * r2;
        stack->obs_r2[l] = r2;
        stack->learn_r2[l] = r2;
        double cur = sphere_norm2(stack->pos[l], stack->cfg.dim);
        if (cur > stack->max_bn2) stack->max_bn2 = cur;
    }
    return 0;
}

int wubu_sphere_stack_animate_layer(WuBuSphereStack *stack, uint32_t layer)
{
    if (!stack || layer >= stack->cfg.n_layers) return -1;
    uint32_t dim = stack->cfg.dim;
    double c = stack->cfg.c;

    stack->phase[layer] += stack->cfg.anim_speed;
    if (stack->phase[layer] > 2.0 * WUBU_SPHERE_PI) {
        stack->phase[layer] -= 2.0 * WUBU_SPHERE_PI;
    }
    double r2 = stack->est_r2[layer];
    if (!(r2 > 1e-8)) r2 = stack->cfg.shell_r2[layer];
    double limit = sphere_closure_limit(c, stack->cfg.max_bn2) * 0.98;
    if (r2 > limit) r2 = limit;
    double radius = sqrt(r2);

    double target[WUBU_SPHERE_MAX_DIM];
    memset(target, 0, sizeof(target));
    double angle = stack->phase[layer];
    if (dim == 1u) {
        target[0] = ((layer + (uint64_t)stack->layer_steps[layer]) & 1u)
                        ? -radius : radius;
    } else {
        target[0] = radius * cos(angle);
        target[1] = radius * sin(angle);
    }

    double tangent[WUBU_SPHERE_MAX_DIM];
    wubu_log_map_x(c, stack->pos[layer], target, tangent, dim);
    for (uint32_t i = 0; i < dim; ++i) {
        stack->vel[layer][i] =
            stack->cfg.anim_damping * stack->vel[layer][i] +
            stack->cfg.anim_gain * tangent[i];
    }
    double disp[WUBU_SPHERE_MAX_DIM];
    for (uint32_t i = 0; i < dim; ++i) {
        disp[i] = stack->cfg.anim_step * stack->vel[layer][i];
    }
    double next[WUBU_SPHERE_MAX_DIM];
    wubu_exp_map_x(c, stack->pos[layer], disp, next, dim);
    double cur = sphere_clamp_closure(c, next, dim, stack->cfg.max_bn2);
    memcpy(stack->pos[layer], next, (size_t)dim * sizeof(double));
    stack->layer_steps[layer]++;
    stack->step_count++;
    if (cur > stack->max_bn2) stack->max_bn2 = cur;
    return 0;
}

int wubu_sphere_stack_encode(const WuBuSphereStack *stack, const double *x,
                             double *out, double *activations)
{
    if (!stack || !x || !out) return -1;
    uint32_t dim = stack->cfg.dim;
    double h[WUBU_SPHERE_MAX_DIM];
    for (uint32_t i = 0; i < dim; ++i) h[i] = x[i];
    sphere_clamp_closure(stack->cfg.c, h, dim, stack->cfg.max_bn2);

    for (uint32_t l = 0; l < stack->cfg.n_layers; ++l) {
        double r2 = sphere_norm2(h, dim);
        double diff = r2 - stack->cfg.shell_r2[l];
        if (activations) {
            activations[l] = exp(-stack->cfg.shell_beta * diff * diff);
        }
        double theta = stack->cfg.encode_gain * stack->phase[l];
        if (dim == 1u) {
            h[0] *= cos(theta);
        } else {
            double c0 = cos(theta);
            double s0 = sin(theta);
            double a = h[0];
            double b = h[1];
            h[0] = c0 * a - s0 * b;
            h[1] = s0 * a + c0 * b;
        }
    }
    sphere_clamp_closure(stack->cfg.c, h, dim, stack->cfg.max_bn2);
    for (uint32_t i = 0; i < dim; ++i) out[i] = h[i];
    return 0;
}

static double stack_local_loss(const WuBuSphereStack *stack, uint32_t layer)
{
    double diff = stack->est_r2[layer] - stack->cfg.shell_r2[layer];
    return 0.5 * diff * diff;
}

int wubu_sphere_stack_async_step(WuBuSphereStack *stack, double *out_loss)
{
    if (!stack) return -1;
    double total = 0.0;
    double limit = sphere_closure_limit(stack->cfg.c, stack->cfg.max_bn2) * 0.98;
    for (uint32_t l = 0; l < stack->cfg.n_layers; ++l) {
        total += stack_local_loss(stack, l);
        double current_grad =
            stack->est_r2[l] - stack->cfg.shell_r2[l];

        /* PipeDream-2BW one-step delay: apply the gradient computed on the
         * previous parameter snapshot, then refill the pending slot. */
        stack->est_r2[l] -= stack->cfg.async_lr * stack->grad_delay[l];
        if (stack->est_r2[l] < 1e-6) stack->est_r2[l] = 1e-6;
        if (stack->est_r2[l] > limit) stack->est_r2[l] = limit;
        stack->grad_delay[l] = stack->grad_pending[l];
        stack->grad_pending[l] = current_grad;

        if (wubu_sphere_stack_animate_layer(stack, l) != 0) return -1;
    }
    if (out_loss) *out_loss = total;
    return 0;
}

int wubu_sphere_stack_sync_step(WuBuSphereStack *stack, double *out_loss)
{
    if (!stack) return -1;
    double total = 0.0;
    double limit = sphere_closure_limit(stack->cfg.c, stack->cfg.max_bn2) * 0.98;
    for (uint32_t l = 0; l < stack->cfg.n_layers; ++l) {
        total += stack_local_loss(stack, l);
        double grad = stack->est_r2[l] - stack->cfg.shell_r2[l];
        stack->est_r2[l] -= stack->cfg.async_lr * grad;
        if (stack->est_r2[l] < 1e-6) stack->est_r2[l] = 1e-6;
        if (stack->est_r2[l] > limit) stack->est_r2[l] = limit;
        if (wubu_sphere_stack_animate_layer(stack, l) != 0) return -1;
    }
    if (out_loss) *out_loss = total;
    return 0;
}

int wubu_sphere_stack_init_from_chain(WuBuSphereStack *stack,
                                      const WuBuNestingChain *chain,
                                      uint32_t dim, double max_bn2,
                                      uint64_t seed)
{
    if (!stack || !chain) return -1;
    if (chain->num_shells == 0u || chain->num_shells > WUBU_SPHERE_MAX_LAYERS) return -1;
    uint32_t n = (uint32_t)chain->num_shells;
    double shell_r2[WUBU_SPHERE_MAX_LAYERS];
    double span = (n > 1u) ? (0.68 - 0.12) / (double)(n - 1u) : 0.0;
    for (uint32_t l = 0; l < n; ++l) {
        shell_r2[l] = 0.12 + span * (double)l;
    }
    WuBuSphereStackCfg cfg;
    wubu_sphere_stack_default_cfg(&cfg, dim, n, shell_r2);
    double c_use = (chain->shells[0].c > 0.0) ? chain->shells[0].c : 1.0;
    if (!isfinite(c_use)) c_use = 1.0;
    if (c_use * shell_r2[n - 1u] >= 0.99) c_use = 0.95 / shell_r2[n - 1u];
    cfg.c = c_use;
    if (max_bn2 > 0.0) cfg.max_bn2 = max_bn2;
    return wubu_sphere_stack_init(stack, &cfg, seed);
}

int wubu_sphere_stack_observe(WuBuSphereStack *stack, const double *layer_r2)
{
    if (!stack || !layer_r2) return -1;
    double limit = sphere_closure_limit(stack->cfg.c, stack->cfg.max_bn2) * 0.98;
    for (uint32_t l = 0; l < stack->cfg.n_layers; ++l) {
        double v = layer_r2[l];
        if (!isfinite(v)) v = stack->cfg.shell_r2[l];
        if (v < 1e-6) v = 1e-6;
        if (v > limit) v = limit;
        stack->obs_r2[l] = v;
    }
    return 0;
}

static int sphere_merge_impl(WuBuSphereStack *stack,
                             WuBuSphereStepReport *report, int async)
{
    if (!stack) return -1;
    double total = 0.0;
    double limit = sphere_closure_limit(stack->cfg.c, stack->cfg.max_bn2) * 0.98;
    if (report) memset(report, 0, sizeof(*report));
    for (uint32_t l = 0; l < stack->cfg.n_layers; ++l) {
        double obs = stack->obs_r2[l];
        if (!(obs > 0.0) || !isfinite(obs)) obs = stack->cfg.shell_r2[l];
        double grad = stack->learn_r2[l] - obs;
        double loss = 0.5 * grad * grad;
        if (report) report->layer_loss[l] = loss;
        total += loss;

        /* PipeDream-2BW one-step delay: apply the gradient from the previous
         * snapshot, then refill the pending slot with the current gradient.
         * Error Feedback (arXiv:2606.30634 eq. 1) adds the stale-gradient
         * residual u_{t-1} - u_{t-2} from the persistent error buffer before
         * the delay slots shift, so the applied update is 2u_{t-1} - u_{t-2}. */
        if (async) {
            double stale = stack->grad_delay[l];
            stack->grad_error[l] = stale - stack->grad_applied[l];
            double corrected =
                stale + stack->cfg.async_ef * stack->grad_error[l];
            stack->learn_r2[l] -= stack->cfg.async_lr * corrected;
            stack->grad_applied[l] = stale;
            stack->grad_delay[l] = stack->grad_pending[l];
            stack->grad_pending[l] = grad;
        } else {
            stack->learn_r2[l] -= stack->cfg.async_lr * grad;
        }
        if (stack->learn_r2[l] < 1e-6) stack->learn_r2[l] = 1e-6;
        if (stack->learn_r2[l] > limit) stack->learn_r2[l] = limit;
        stack->cfg.shell_r2[l] = stack->learn_r2[l];
        if (wubu_sphere_stack_animate_layer(stack, l) != 0) return -1;
    }
    if (report) {
        report->n_layers = stack->cfg.n_layers;
        report->total_loss = total;
        report->max_bn2 = stack->max_bn2;
    }
    return 0;
}

int wubu_sphere_stack_async_merge(WuBuSphereStack *stack,
                                  WuBuSphereStepReport *report)
{
    return sphere_merge_impl(stack, report, 1);
}

int wubu_sphere_stack_sync_merge(WuBuSphereStack *stack,
                                 WuBuSphereStepReport *report)
{
    return sphere_merge_impl(stack, report, 0);
}

static int sphere_recognizer_embed(const WuBuSphereRecognizer *rec,
                                   const double *x, double *out)
{
    if (!rec || !rec->stack || !x || !out) return -1;
    if (wubu_sphere_stack_encode(rec->stack, x, out, NULL) != 0) return -1;
    double limit = sphere_closure_limit(rec->stack->cfg.c,
                                        rec->stack->cfg.max_bn2);
    if (limit > WUBU_BALL_LINSEP_BOUNDARY_RATIO) {
        limit = WUBU_BALL_LINSEP_BOUNDARY_RATIO;
    }
    double r2 = sphere_norm2(out, rec->stack->cfg.dim);
    if (r2 > limit && r2 > 0.0) {
        double scale = sqrt(limit / r2) * 0.999;
        for (uint32_t i = 0u; i < rec->stack->cfg.dim; ++i) out[i] *= scale;
        r2 = sphere_norm2(out, rec->stack->cfg.dim);
    }
    return r2 < WUBU_SPHERE_DEFAULT_MAX_BN2 ? 0 : -1;
}

int wubu_sphere_recognizer_init(WuBuSphereRecognizer *rec,
                                const WuBuSphereStack *stack,
                                uint32_t n_classes, uint32_t n_features,
                                const char *seed)
{
    if (!rec || !stack || n_classes == 0u ||
        n_classes > stack->cfg.n_layers) {
        return -1;
    }
    memset(rec, 0, sizeof(*rec));
    rec->stack = stack;
    rec->n_classes = n_classes;
    if (wubu_ball_linsep_init(&rec->bl, (size_t)stack->cfg.dim,
                              stack->cfg.c, (size_t)n_features,
                              (size_t)n_classes, seed) != 0) {
        memset(rec, 0, sizeof(*rec));
        return -1;
    }
    return 0;
}

void wubu_sphere_recognizer_free(WuBuSphereRecognizer *rec)
{
    if (!rec) return;
    wubu_ball_linsep_free(&rec->bl);
    memset(rec, 0, sizeof(*rec));
}

int wubu_sphere_recognizer_register(WuBuSphereRecognizer *rec,
                                    const double *points, const int *labels,
                                    uint32_t n_samples, double ridge)
{
    if (!rec || !rec->stack || !points || !labels || n_samples == 0u) {
        return -1;
    }
    uint32_t dim = rec->stack->cfg.dim;
    size_t count = (size_t)n_samples * dim;
    double *encoded = (double *)calloc(count, sizeof(double));
    if (!encoded) return -1;
    int rc = 0;
    for (uint32_t s = 0u; s < n_samples; ++s) {
        double *row = encoded + (size_t)s * dim;
        if (sphere_recognizer_embed(rec, points + (size_t)s * dim, row) != 0) {
            rc = -1;
            break;
        }
        double r2 = sphere_norm2(row, dim);
        if (r2 > rec->max_bn2) rec->max_bn2 = r2;
    }
    if (rc == 0) {
        rc = wubu_ball_linsep_fit(&rec->bl, encoded, labels, n_samples, ridge);
    }
    if (rc == 0) rec->registered = n_samples;
    free(encoded);
    return rc;
}

int wubu_sphere_recognizer_classify(WuBuSphereRecognizer *rec,
                                    const double *x, double *feat_out,
                                    double *scores_out)
{
    if (!rec || !rec->stack || !x || rec->registered == 0u) return -1;
    double emb[WUBU_SPHERE_MAX_DIM];
    if (sphere_recognizer_embed(rec, x, emb) != 0) return -1;
    double r2 = sphere_norm2(emb, rec->stack->cfg.dim);
    if (r2 >= WUBU_SPHERE_DEFAULT_MAX_BN2) return -1;
    if (r2 > rec->max_bn2) rec->max_bn2 = r2;
    double feat_check[WUBU_BALL_LINSEP_MAX_FEATURES];
    if (wubu_ball_linsep_features(&rec->bl, emb, feat_check) != 0) return -1;
    int pred = wubu_ball_linsep_classify(&rec->bl, emb, feat_out, scores_out);
    if (pred < 0) return -1;
    rec->classifications++;
    return pred;
}

int wubu_sphere_recognizer_route(WuBuSphereRecognizer *rec, const double *x,
                                 double *feat_out, double *scores_out)
{
    if (!rec || !rec->stack || !x) return -1;
    int pred = wubu_sphere_recognizer_classify(rec, x, feat_out, scores_out);
    if (pred < 0 || (uint32_t)pred >= rec->stack->cfg.n_layers) return -1;
    rec->routes++;
    return pred;
}

void wubu_sphere_swarm_default_cfg(WuBuSphereSwarmCfg *cfg, uint32_t dim,
                                   double c)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->dim = dim;
    cfg->c = c;
    cfg->nu = 2.0;
    cfg->step = 0.05;
    cfg->attraction = 0.5;
    cfg->repulsion = 0.0;
    cfg->origin_prior = 0.0;
    cfg->max_bn2 = WUBU_SPHERE_DEFAULT_MAX_BN2;
    cfg->max_force = 1.0;
}

int wubu_sphere_swarm_init(WuBuSphereSwarm *swarm,
                           const WuBuSphereSwarmCfg *cfg,
                           uint32_t n_particles,
                           const double *initial_positions)
{
    if (!swarm || !cfg || !initial_positions) return -1;
    if (cfg->dim == 0u || cfg->dim > WUBU_SPHERE_MAX_DIM) return -1;
    if (n_particles == 0u || n_particles > WUBU_SPHERE_MAX_PARTICLES) return -1;
    if (!(cfg->c > 0.0) || !isfinite(cfg->c)) return -1;
    size_t count = (size_t)n_particles * (size_t)cfg->dim;
    double *pos = (double *)calloc(count, sizeof(double));
    double *vel = (double *)calloc(count, sizeof(double));
    if (!pos || !vel) {
        free(pos);
        free(vel);
        return -1;
    }
    memset(swarm, 0, sizeof(*swarm));
    swarm->cfg = *cfg;
    if (!(swarm->cfg.max_bn2 > 0.0)) {
        swarm->cfg.max_bn2 = WUBU_SPHERE_DEFAULT_MAX_BN2;
    }
    if (swarm->cfg.max_bn2 > WUBU_SPHERE_DEFAULT_MAX_BN2) {
        swarm->cfg.max_bn2 = WUBU_SPHERE_DEFAULT_MAX_BN2;
    }
    swarm->n_particles = n_particles;
    swarm->pos = pos;
    swarm->vel = vel;
    for (uint32_t i = 0; i < n_particles; ++i) {
        for (uint32_t d = 0; d < cfg->dim; ++d) {
            swarm->pos[(size_t)i * cfg->dim + d] =
                initial_positions[(size_t)i * cfg->dim + d];
        }
        double r2 = sphere_clamp_closure(
            swarm->cfg.c, swarm->pos + (size_t)i * cfg->dim,
            cfg->dim, swarm->cfg.max_bn2);
        if (r2 > swarm->max_bn2) swarm->max_bn2 = r2;
    }
    return 0;
}

void wubu_sphere_swarm_free(WuBuSphereSwarm *swarm)
{
    if (!swarm) return;
    free(swarm->pos);
    free(swarm->vel);
    swarm->pos = NULL;
    swarm->vel = NULL;
    swarm->n_particles = 0u;
}

int wubu_sphere_swarm_step(WuBuSphereSwarm *swarm)
{
    if (!swarm || !swarm->pos) return -1;
    uint32_t n = swarm->n_particles;
    uint32_t dim = swarm->cfg.dim;
    double c = swarm->cfg.c;
    double *next = (double *)calloc((size_t)n * dim, sizeof(double));
    if (!next) return -1;

    double norm_denom = n > 1u ? (double)(n - 1u) : 1.0;
    for (uint32_t i = 0; i < n; ++i) {
        const double *xi = swarm->pos + (size_t)i * dim;
        double force[WUBU_SPHERE_MAX_DIM];
        memset(force, 0, sizeof(force));
        for (uint32_t j = 0; j < n; ++j) {
            if (j == i) continue;
            const double *xj = swarm->pos + (size_t)j * dim;
            double logvec[WUBU_SPHERE_MAX_DIM];
            wubu_log_map_x(c, xi, xj, logvec, dim);
            double logn = sqrt(sphere_norm2(logvec, dim));
            if (logn < 1e-12) continue;
            /* True geodesic distance is invariant; the Euclidean tangent norm
             * is not (it scales with the conformal factor), so use the true
             * distance for the diastasis derivative and normalize only the
             * direction of the log vector. */
            double dist = wubu_poincare_dist(c, xi, xj, dim);
            double dD = 2.0 * swarm->cfg.nu * tanh(dist);
            double lam_x = wubu_conformal_factor(c, xi, dim);
            double coeff = (swarm->cfg.attraction - swarm->cfg.repulsion) *
                           dD / (logn * norm_denom * lam_x);
            for (uint32_t d = 0; d < dim; ++d) {
                force[d] += coeff * logvec[d];
            }
        }
        if (swarm->cfg.origin_prior > 0.0) {
            double log0[WUBU_SPHERE_MAX_DIM];
            wubu_log_map_zero(c, xi, log0, dim);
            for (uint32_t d = 0; d < dim; ++d) {
                force[d] -= swarm->cfg.origin_prior * log0[d];
            }
        }
        double fn = sqrt(sphere_norm2(force, dim));
        double riemann_norm = wubu_conformal_factor(c, xi, dim) * fn;
        if (swarm->cfg.max_force > 0.0 && riemann_norm > swarm->cfg.max_force) {
            double scale = swarm->cfg.max_force / riemann_norm;
            for (uint32_t d = 0; d < dim; ++d) force[d] *= scale;
        }
        double disp[WUBU_SPHERE_MAX_DIM];
        for (uint32_t d = 0; d < dim; ++d) {
            disp[d] = swarm->cfg.step * force[d];
        }
        double out[WUBU_SPHERE_MAX_DIM];
        wubu_exp_map_x(c, xi, disp, out, dim);
        double r2 = sphere_clamp_closure(c, out, dim, swarm->cfg.max_bn2);
        if (r2 > swarm->max_bn2) swarm->max_bn2 = r2;
        for (uint32_t d = 0; d < dim; ++d) {
            next[(size_t)i * dim + d] = out[d];
            swarm->vel[(size_t)i * dim + d] = disp[d] / swarm->cfg.step;
        }
    }
    memcpy(swarm->pos, next, (size_t)n * dim * sizeof(double));
    free(next);
    swarm->steps++;
    return 0;
}

int wubu_sphere_mobius_isometry(double c, const double *a,
                                const double *rot, const double *x,
                                uint32_t dim, double *out)
{
    if (!x || !out || dim == 0u || dim > WUBU_SPHERE_MAX_DIM) return -1;
    double translated[WUBU_SPHERE_MAX_DIM];
    if (a) {
        wubu_mobius_add(c, a, x, translated, dim);
    } else {
        memcpy(translated, x, (size_t)dim * sizeof(double));
    }
    if (rot) {
        for (uint32_t i = 0; i < dim; ++i) {
            double sum = 0.0;
            for (uint32_t j = 0; j < dim; ++j) {
                sum += rot[(size_t)i * dim + j] * translated[j];
            }
            out[i] = sum;
        }
    } else {
        memcpy(out, translated, (size_t)dim * sizeof(double));
    }
    return 0;
}

int wubu_sphere_poincare_to_hyperboloid(double c, const double *x,
                                        uint32_t dim, double *y)
{
    if (!x || !y || dim == 0u || !(c > 0.0)) return -1;
    double r2 = sphere_norm2(x, dim);
    double denom = 1.0 - c * r2;
    if (denom < 1e-12) return -1;
    double sc = sqrt(c);
    y[0] = (1.0 + c * r2) / (sc * denom);
    for (uint32_t i = 0; i < dim; ++i) {
        y[i + 1u] = 2.0 * x[i] / denom;
    }
    return 0;
}

int wubu_sphere_hyperboloid_to_poincare(double c, const double *y,
                                        uint32_t dim, double *x)
{
    if (!y || !x || dim == 0u || !(c > 0.0)) return -1;
    if (!(y[0] > 0.0)) return -1;
    double denom = 1.0 + sqrt(c) * y[0];
    if (!(denom > 1e-12)) return -1;
    for (uint32_t i = 0; i < dim; ++i) {
        x[i] = y[i + 1u] / denom;
    }
    return 0;
}

int wubu_sphere_poincare_to_proper_velocity(double c, const double *x,
                                            uint32_t dim, double *u)
{
    if (!x || !u || dim == 0u || !(c > 0.0)) return -1;
    double r2 = sphere_norm2(x, dim);
    double denom = 1.0 + c * r2;
    if (!(denom > 1e-12)) return -1;
    for (uint32_t i = 0; i < dim; ++i) {
        u[i] = 2.0 * x[i] / denom;
    }
    return 0;
}

int wubu_sphere_proper_velocity_to_poincare(double c, const double *u,
                                            uint32_t dim, double *x)
{
    if (!u || !x || dim == 0u || !(c > 0.0)) return -1;
    double u2 = sphere_norm2(u, dim);
    double arg = 1.0 - c * u2;
    if (!(arg > 1e-12)) return -1;
    double denom = 1.0 + sqrt(arg);
    for (uint32_t i = 0; i < dim; ++i) {
        x[i] = u[i] / denom;
    }
    return 0;
}

double wubu_sphere_hyperboloid_distance(double c, const double *y1,
                                        const double *y2, uint32_t dim)
{
    if (!y1 || !y2 || dim == 0u || !(c > 0.0)) return NAN;
    double spatial = 0.0;
    for (uint32_t i = 0; i < dim; ++i) {
        spatial += y1[i + 1u] * y2[i + 1u];
    }
    double val = c * (y1[0] * y2[0] - spatial);
    if (val < 1.0) val = 1.0;
    return acosh(val) / sqrt(c);
}

int wubu_sphere_euclid_to_poincare(double c, const double *z,
                                   uint32_t dim, double *x)
{
    if (!z || !x || dim == 0u || !(c > 0.0)) return -1;
    double tangent[WUBU_SPHERE_MAX_DIM];
    memcpy(tangent, z, (size_t)dim * sizeof(double));
    wubu_exp_map_zero(c, tangent, x, dim);
    sphere_clamp_closure(c, x, dim, WUBU_SPHERE_DEFAULT_MAX_BN2);
    return 0;
}

int wubu_sphere_euclid_step(WuBuSphereEuclid *e)
{
    if (!e || !e->pos || !e->vel || e->dim == 0u ||
        e->dim > WUBU_SPHERE_MAX_DIM || e->n_particles == 0u) {
        return -1;
    }
    uint32_t n = e->n_particles;
    uint32_t dim = e->dim;
    for (uint32_t i = 0; i < n; ++i) {
        double *pi = e->pos + (size_t)i * dim;
        double *vi = e->vel + (size_t)i * dim;
        double force[WUBU_SPHERE_MAX_DIM];
        memset(force, 0, sizeof(force));
        for (uint32_t j = 0; j < n; ++j) {
            if (j == i) continue;
            const double *pj = e->pos + (size_t)j * dim;
            double d2 = 0.0;
            for (uint32_t d = 0; d < dim; ++d) {
                double diff = pi[d] - pj[d];
                d2 += diff * diff;
            }
            double inv = e->spring / (d2 + 1e-4);
            for (uint32_t d = 0; d < dim; ++d) {
                force[d] += inv * (pi[d] - pj[d]);
            }
        }
        for (uint32_t d = 0; d < dim; ++d) {
            vi[d] = e->damping * vi[d] + e->step * force[d];
            pi[d] += e->step * vi[d];
        }
    }
    return 0;
}
