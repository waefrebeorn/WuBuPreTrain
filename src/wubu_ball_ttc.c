/*
 * wubu_ball_ttc.c -- Hyperbolic test-time compute: Poincare MCTS with
 * UCB1-on-Ball, hyperbolic process-reward verification, geodesic consensus,
 * adaptive compute budgeting, horosphere pruning/backtracking, nested
 * reasoning shells, self-consistency, and iterative refinement.
 *
 * Depends only on libc and libm. All numerics are driven by WuBuBallTtcCfg or
 * caller-owned tensors; no global manifold constants or mutable state exist.
 */
#include "wubu_ball_ttc.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double ttc_smoothstep(double low, double high, double value)
{
    if (!(high > low)) return value >= high ? 1.0 : 0.0;
    double t = (value - low) / (high - low);
    if (t <= 0.0) return 0.0;
    if (t >= 1.0) return 1.0;
    return t * t * (3.0 - 2.0 * t);
}

static double ttc_norm(const double *values, size_t count)
{
    double sum = 0.0;
    for (size_t index = 0; index < count; index++) {
        sum += values[index] * values[index];
    }
    return sqrt(sum);
}

static int ttc_finite(const double *values, size_t count)
{
    if (!values) return 0;
    for (size_t index = 0; index < count; index++) {
        if (!isfinite(values[index])) return 0;
    }
    return 1;
}

static int ttc_clamp_ball(const WuBuBallTtcCfg *cfg, double *ball)
{
    double root = sqrt(cfg->curvature);
    double radius = ttc_norm(ball, cfg->dim);
    if (!(radius > cfg->eps)) return 0;
    double allowed = cfg->max_norm_ratio / root;
    if (radius <= allowed) return 0;
    double scale = allowed / radius;
    for (uint32_t index = 0; index < cfg->dim; index++) ball[index] *= scale;
    return 0;
}

static uint64_t ttc_mix(uint64_t value)
{
    value += 0x9E3779B97F4A7C15ULL;
    value = (value ^ (value >> 30)) * 0xBF58476D1CE4E5B9ULL;
    value = (value ^ (value >> 27)) * 0x94D049BB133111EBULL;
    return value ^ (value >> 31);
}

static double ttc_unit_signed(uint64_t bits)
{
    double unit = (double)(bits >> 11) * (1.0 / 9007199254740992.0);
    return unit * 2.0 - 1.0;
}

void wubu_ball_ttc_default_cfg(WuBuBallTtcCfg *cfg, uint32_t dim)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->dim = dim;
    cfg->curvature = 1.0;
    cfg->curvature_min = 0.5;
    cfg->curvature_max = 1.5;
    cfg->max_norm_ratio = 0.85;
    cfg->eps = 1e-12;

    cfg->max_nodes = 512u;
    cfg->max_depth = 6u;
    cfg->max_children = 8u;
    cfg->branching_factor = 4u;
    cfg->ucb_exploration = 1.0;
    cfg->ucb_geometry_gain = 0.05;
    cfg->prior_weight = 0.1;

    cfg->horosphere_threshold = -2.0;

    cfg->verifier_beta = 1.0;
    cfg->verifier_bias = 0.0;
    cfg->verifier_gain = 1.0;
    cfg->verifier_fd_eps = 1e-6;

    cfg->consensus_step = 1.0;
    cfg->consensus_tolerance = 1e-10;
    cfg->consensus_max_iters = 64u;
    cfg->consensus_vote_weight = 0.5;
    cfg->consensus_geo_weight = 0.5;

    cfg->entropy_temperature = 1.0;
    cfg->budget_base = 4.0;
    cfg->budget_entropy_gain = 4.0;
    cfg->budget_curvature_gain = 4.0;
    cfg->budget_min = 1.0;
    cfg->budget_max = 64.0;

    cfg->refine_step = 0.5;
    cfg->refine_min_step = 1e-8;
    cfg->refine_backtrack = 0.5;
    cfg->refine_tolerance = 1e-9;
    cfg->refine_max_iters = 200u;

    cfg->rollout_depth = 3u;
    cfg->rollout_scale = 0.2;
    cfg->shell_count = 4u;
    cfg->seed = 1u;
}

int wubu_ball_ttc_cfg_validate(const WuBuBallTtcCfg *cfg)
{
    if (!cfg || cfg->dim == 0u) return -1;
    if (!(cfg->curvature > 0.0) || !(cfg->curvature_min > 0.0) ||
        !(cfg->curvature_max > 0.0)) return -1;
    if (!(cfg->curvature_min <= cfg->curvature_max)) return -1;
    if (!(cfg->max_norm_ratio > 0.0 && cfg->max_norm_ratio < 1.0)) return -1;
    if (!(cfg->eps > 0.0)) return -1;
    if (cfg->max_nodes == 0u || cfg->max_depth == 0u ||
        cfg->max_children == 0u) return -1;
    if (cfg->branching_factor == 0u ||
        cfg->branching_factor > cfg->max_children) return -1;
    if (!(cfg->ucb_exploration >= 0.0) ||
        !(cfg->ucb_geometry_gain >= 0.0) ||
        !(cfg->prior_weight >= 0.0)) return -1;
    if (!isfinite(cfg->horosphere_threshold)) return -1;
    if (!(cfg->verifier_beta > 0.0) || !(cfg->verifier_gain > 0.0) ||
        !isfinite(cfg->verifier_bias) || !(cfg->verifier_fd_eps > 0.0)) return -1;
    if (!(cfg->consensus_step > 0.0) || !(cfg->consensus_tolerance > 0.0) ||
        cfg->consensus_max_iters == 0u) return -1;
    if (!(cfg->consensus_vote_weight >= 0.0 &&
          cfg->consensus_vote_weight <= 1.0)) return -1;
    if (!(cfg->consensus_geo_weight >= 0.0 &&
          cfg->consensus_geo_weight <= 1.0)) return -1;
    if (!(cfg->entropy_temperature > 0.0)) return -1;
    if (!(cfg->budget_min >= 1.0) || !(cfg->budget_max >= cfg->budget_min)) return -1;
    if (!isfinite(cfg->budget_base) || !(cfg->budget_entropy_gain >= 0.0) ||
        !(cfg->budget_curvature_gain >= 0.0)) return -1;
    if (!(cfg->refine_step > 0.0) || !(cfg->refine_min_step > 0.0) ||
        !(cfg->refine_backtrack > 0.0 && cfg->refine_backtrack < 1.0) ||
        !(cfg->refine_tolerance > 0.0) || cfg->refine_max_iters == 0u) return -1;
    if (cfg->rollout_depth == 0u || !(cfg->rollout_scale > 0.0)) return -1;
    if (cfg->shell_count == 0u) return -1;
    return 0;
}

int wubu_ball_ttc_exp0(const WuBuBallTtcCfg *cfg,
                       const double *tangent, double *ball)
{
    if (!cfg || !tangent || !ball ||
        wubu_ball_ttc_cfg_validate(cfg) != 0 ||
        !ttc_finite(tangent, cfg->dim)) return -1;
    double root = sqrt(cfg->curvature);
    double norm = ttc_norm(tangent, cfg->dim);
    if (norm <= cfg->eps) {
        for (uint32_t index = 0; index < cfg->dim; index++) ball[index] = 0.0;
        return 0;
    }
    double factor = tanh(0.5 * root * norm) / (root * norm);
    for (uint32_t index = 0; index < cfg->dim; index++) {
        ball[index] = tangent[index] * factor;
    }
    return ttc_clamp_ball(cfg, ball);
}

int wubu_ball_ttc_log0(const WuBuBallTtcCfg *cfg,
                       const double *ball, double *tangent)
{
    if (!cfg || !ball || !tangent ||
        wubu_ball_ttc_cfg_validate(cfg) != 0 ||
        !ttc_finite(ball, cfg->dim)) return -1;
    double root = sqrt(cfg->curvature);
    double norm = ttc_norm(ball, cfg->dim);
    if (norm <= cfg->eps) {
        for (uint32_t index = 0; index < cfg->dim; index++) tangent[index] = 0.0;
        return 0;
    }
    double scaled = root * norm;
    if (scaled >= 1.0) return -1;
    double factor = 2.0 * atanh(scaled) / (root * norm);
    for (uint32_t index = 0; index < cfg->dim; index++) {
        tangent[index] = ball[index] * factor;
    }
    return 0;
}

int wubu_ball_ttc_mobius_add(const WuBuBallTtcCfg *cfg,
                             const double *left, const double *right,
                             double *out)
{
    if (!cfg || !left || !right || !out ||
        wubu_ball_ttc_cfg_validate(cfg) != 0 ||
        !ttc_finite(left, cfg->dim) ||
        !ttc_finite(right, cfg->dim)) return -1;
    double curvature = cfg->curvature;
    double dot = 0.0;
    double left_norm2 = 0.0;
    double right_norm2 = 0.0;
    for (uint32_t index = 0; index < cfg->dim; index++) {
        dot += left[index] * right[index];
        left_norm2 += left[index] * left[index];
        right_norm2 += right[index] * right[index];
    }
    double denominator = 1.0 + 2.0 * curvature * dot +
                         curvature * curvature * left_norm2 * right_norm2;
    if (!(fabs(denominator) > cfg->eps)) return -1;
    double left_scale = 1.0 + 2.0 * curvature * dot +
                        curvature * right_norm2;
    double right_scale = 1.0 - curvature * left_norm2;
    for (uint32_t index = 0; index < cfg->dim; index++) {
        out[index] = (left_scale * left[index] +
                      right_scale * right[index]) / denominator;
    }
    return 0;
}

double wubu_ball_ttc_geodesic_distance(const WuBuBallTtcCfg *cfg,
                                       const double *left,
                                       const double *right)
{
    if (!cfg || !left || !right ||
        wubu_ball_ttc_cfg_validate(cfg) != 0 ||
        !ttc_finite(left, cfg->dim) ||
        !ttc_finite(right, cfg->dim)) return -1.0;
    double curvature = cfg->curvature;
    double difference = 0.0;
    double left_norm2 = 0.0;
    double right_norm2 = 0.0;
    for (uint32_t index = 0; index < cfg->dim; index++) {
        double delta = left[index] - right[index];
        difference += delta * delta;
        left_norm2 += left[index] * left[index];
        right_norm2 += right[index] * right[index];
    }
    double left_inside = 1.0 - curvature * left_norm2;
    double right_inside = 1.0 - curvature * right_norm2;
    if (!(left_inside > cfg->eps) || !(right_inside > cfg->eps)) return -1.0;
    double argument = 1.0 +
        2.0 * curvature * difference / (left_inside * right_inside);
    if (argument < 1.0) argument = 1.0;
    return acosh(argument) / sqrt(curvature);
}

int wubu_ball_ttc_geodesic_step(const WuBuBallTtcCfg *cfg,
                                const double *point, const double *tangent,
                                double *out)
{
    if (!cfg || !point || !tangent || !out ||
        wubu_ball_ttc_cfg_validate(cfg) != 0 ||
        !ttc_finite(point, cfg->dim) ||
        !ttc_finite(tangent, cfg->dim)) return -1;
    size_t count = (size_t)cfg->dim;
    double *local_tangent = (double *)calloc(count, sizeof(double));
    if (!local_tangent) return -1;
    int status = wubu_ball_ttc_exp0(cfg, tangent, local_tangent);
    if (status == 0) {
        status = wubu_ball_ttc_mobius_add(cfg, point, local_tangent, out);
    }
    if (status == 0) ttc_clamp_ball(cfg, out);
    free(local_tangent);
    return status;
}

int wubu_ball_ttc_geodesic_midpoint(const WuBuBallTtcCfg *cfg,
                                    const double *left, const double *right,
                                    double *out)
{
    if (!cfg || !left || !right || !out ||
        wubu_ball_ttc_cfg_validate(cfg) != 0 ||
        !ttc_finite(left, cfg->dim) ||
        !ttc_finite(right, cfg->dim)) return -1;
    size_t count = (size_t)cfg->dim;
    double *work = (double *)calloc(count * 5u, sizeof(double));
    if (!work) return -1;
    double *negative_left = work;
    double *shifted = work + count;
    double *tangent = work + 2u * count;
    double *half_ball = work + 3u * count;
    double *result = work + 4u * count;
    int status = 0;
    for (uint32_t index = 0; index < cfg->dim && status == 0; index++) {
        negative_left[index] = -left[index];
    }
    if (status == 0) {
        status = wubu_ball_ttc_mobius_add(cfg, negative_left, right, shifted);
    }
    if (status == 0) status = wubu_ball_ttc_log0(cfg, shifted, tangent);
    if (status == 0) {
        for (uint32_t index = 0; index < cfg->dim; index++) {
            tangent[index] *= 0.5;
        }
        status = wubu_ball_ttc_exp0(cfg, tangent, half_ball);
    }
    if (status == 0) {
        status = wubu_ball_ttc_mobius_add(cfg, left, half_ball, result);
    }
    if (status == 0) memcpy(out, result, count * sizeof(double));
    free(work);
    return status;
}

double wubu_ball_ttc_conformal_factor(const WuBuBallTtcCfg *cfg,
                                      const double *point)
{
    if (!cfg || !point ||
        wubu_ball_ttc_cfg_validate(cfg) != 0 ||
        !ttc_finite(point, cfg->dim)) return -1.0;
    double norm2 = 0.0;
    for (uint32_t index = 0; index < cfg->dim; index++) {
        norm2 += point[index] * point[index];
    }
    double interior = 1.0 - cfg->curvature * norm2;
    if (!(interior > cfg->eps)) return -1.0;
    return 2.0 / interior;
}

double wubu_ball_ttc_curvature_slack(const WuBuBallTtcCfg *cfg,
                                     const double *point)
{
    if (!cfg || !point ||
        wubu_ball_ttc_cfg_validate(cfg) != 0 ||
        !ttc_finite(point, cfg->dim)) return -1.0;
    double norm = ttc_norm(point, cfg->dim);
    double radial = sqrt(cfg->curvature) * norm / cfg->max_norm_ratio;
    double slack = 1.0 - radial;
    if (slack < 0.0) slack = 0.0;
    if (slack > 1.0) slack = 1.0;
    return slack;
}

double wubu_ball_ttc_horosphere_level(const WuBuBallTtcCfg *cfg,
                                      const double *point,
                                      const double *boundary_dir)
{
    if (!cfg || !point || !boundary_dir ||
        wubu_ball_ttc_cfg_validate(cfg) != 0 ||
        !ttc_finite(point, cfg->dim) ||
        !ttc_finite(boundary_dir, cfg->dim)) return 0.0;
    double dir_norm = ttc_norm(boundary_dir, cfg->dim);
    if (!(dir_norm > cfg->eps)) return 0.0;
    double root = sqrt(cfg->curvature);
    double norm2 = 0.0;
    for (uint32_t index = 0; index < cfg->dim; index++) {
        norm2 += point[index] * point[index];
    }
    double interior = 1.0 - cfg->curvature * norm2;
    if (!(interior > cfg->eps)) return 0.0;
    double distance2 = 0.0;
    for (uint32_t index = 0; index < cfg->dim; index++) {
        double boundary = boundary_dir[index] / (dir_norm * root);
        double delta = point[index] - boundary;
        distance2 += delta * delta;
    }
    if (distance2 < cfg->eps) distance2 = cfg->eps;
    return log(interior) - log(cfg->curvature * distance2);
}

double wubu_ball_ttc_entropy(const WuBuBallTtcCfg *cfg,
                             const double *logits, uint32_t count)
{
    if (!cfg || !logits || count == 0u ||
        wubu_ball_ttc_cfg_validate(cfg) != 0 ||
        !ttc_finite(logits, count)) return -1.0;
    double maximum = logits[0] / cfg->entropy_temperature;
    for (uint32_t index = 1u; index < count; index++) {
        double scaled = logits[index] / cfg->entropy_temperature;
        if (scaled > maximum) maximum = scaled;
    }
    double total = 0.0;
    for (uint32_t index = 0; index < count; index++) {
        total += exp(logits[index] / cfg->entropy_temperature - maximum);
    }
    if (!(total > 0.0)) return 0.0;
    double entropy = 0.0;
    for (uint32_t index = 0; index < count; index++) {
        double probability =
            exp(logits[index] / cfg->entropy_temperature - maximum) / total;
        if (probability > cfg->eps) {
            entropy -= probability * log(probability);
        }
    }
    return entropy;
}

double wubu_ball_ttc_compute_budget(const WuBuBallTtcCfg *cfg,
                                    double entropy, double slack)
{
    if (!cfg || !isfinite(entropy) || !isfinite(slack) ||
        entropy < 0.0 || slack < 0.0 ||
        wubu_ball_ttc_cfg_validate(cfg) != 0) return -1.0;
    double budget = cfg->budget_base +
                    cfg->budget_entropy_gain * entropy +
                    cfg->budget_curvature_gain * slack;
    if (budget < cfg->budget_min) budget = cfg->budget_min;
    if (budget > cfg->budget_max) budget = cfg->budget_max;
    return budget;
}

int wubu_ball_ttc_budget_plan(const WuBuBallTtcCfg *cfg,
                              const double *entropy, const double *slack,
                              uint32_t count, uint32_t *budgets)
{
    if (!cfg || !entropy || !slack || !budgets || count == 0u ||
        wubu_ball_ttc_cfg_validate(cfg) != 0 ||
        !ttc_finite(entropy, count) || !ttc_finite(slack, count)) return -1;
    for (uint32_t index = 0; index < count; index++) {
        double budget = wubu_ball_ttc_compute_budget(
            cfg, entropy[index], slack[index]);
        if (!(budget >= 0.0)) return -1;
        double rounded = floor(budget + 0.5);
        if (rounded < 1.0) rounded = 1.0;
        budgets[index] = (uint32_t)rounded;
    }
    return 0;
}

double wubu_ball_ttc_verifier_score(const WuBuBallTtcCfg *cfg,
                                    const double *candidate,
                                    const double *target)
{
    if (!cfg || !candidate || !target ||
        wubu_ball_ttc_cfg_validate(cfg) != 0 ||
        !ttc_finite(candidate, cfg->dim) ||
        !ttc_finite(target, cfg->dim)) return -1.0;
    double distance = wubu_ball_ttc_geodesic_distance(cfg, candidate, target);
    if (!(distance >= 0.0)) return -1.0;
    return cfg->verifier_gain * exp(-cfg->verifier_beta * distance) +
           cfg->verifier_bias;
}

int wubu_ball_ttc_verifier_grad(const WuBuBallTtcCfg *cfg,
                                const double *candidate,
                                const double *target, double *grad)
{
    if (!cfg || !candidate || !target || !grad ||
        wubu_ball_ttc_cfg_validate(cfg) != 0 ||
        !ttc_finite(candidate, cfg->dim) ||
        !ttc_finite(target, cfg->dim)) return -1;
    double curvature = cfg->curvature;
    double difference2 = 0.0;
    double candidate_norm2 = 0.0;
    double target_norm2 = 0.0;
    for (uint32_t index = 0; index < cfg->dim; index++) {
        double delta = candidate[index] - target[index];
        difference2 += delta * delta;
        candidate_norm2 += candidate[index] * candidate[index];
        target_norm2 += target[index] * target[index];
    }
    double candidate_inside = 1.0 - curvature * candidate_norm2;
    double target_inside = 1.0 - curvature * target_norm2;
    if (!(candidate_inside > cfg->eps) || !(target_inside > cfg->eps)) return -1;
    double argument = 1.0 +
        2.0 * curvature * difference2 / (candidate_inside * target_inside);
    if (argument < 1.0) argument = 1.0;
    double root = sqrt(curvature);
    double distance = acosh(argument) / root;
    double reward_gain = cfg->verifier_gain * exp(-cfg->verifier_beta * distance);
    if (argument <= 1.0 + cfg->eps) {
        for (uint32_t index = 0; index < cfg->dim; index++) grad[index] = 0.0;
        return 0;
    }
    double acosh_derivative = 1.0 / sqrt(argument * argument - 1.0);
    double coefficient = 4.0 * curvature /
                         (candidate_inside * target_inside);
    for (uint32_t index = 0; index < cfg->dim; index++) {
        double delta = candidate[index] - target[index];
        double du = coefficient *
            (delta + curvature * difference2 * candidate[index] /
             candidate_inside);
        double dd = acosh_derivative * du / root;
        grad[index] = -cfg->verifier_beta * reward_gain * dd;
    }
    return 0;
}

int wubu_ball_ttc_verifier_fd_grad(const WuBuBallTtcCfg *cfg,
                                   const double *candidate,
                                   const double *target, double fd_eps,
                                   double *grad)
{
    if (!cfg || !candidate || !target || !grad || !(fd_eps > 0.0) ||
        wubu_ball_ttc_cfg_validate(cfg) != 0 ||
        !ttc_finite(candidate, cfg->dim) ||
        !ttc_finite(target, cfg->dim)) return -1;
    size_t count = (size_t)cfg->dim;
    double *work = (double *)calloc(count, sizeof(double));
    if (!work) return -1;
    memcpy(work, candidate, count * sizeof(double));
    int status = 0;
    for (size_t index = 0; index < count && status == 0; index++) {
        double original = work[index];
        work[index] = original + fd_eps;
        double plus = wubu_ball_ttc_verifier_score(cfg, work, target);
        work[index] = original - fd_eps;
        double minus = wubu_ball_ttc_verifier_score(cfg, work, target);
        work[index] = original;
        if (!(plus >= 0.0) || !(minus >= 0.0)) {
            status = -1;
            break;
        }
        grad[index] = (plus - minus) / (2.0 * fd_eps);
    }
    free(work);
    return status;
}

int wubu_ball_ttc_best_of_n(const WuBuBallTtcCfg *cfg,
                            const double *candidates, uint32_t count,
                            const double *target, uint32_t *best_index,
                            double *best_reward)
{
    if (!cfg || !candidates || count == 0u || !target ||
        wubu_ball_ttc_cfg_validate(cfg) != 0) return -1;
    uint32_t chosen = 0u;
    double best = -1.0;
    for (uint32_t index = 0u; index < count; index++) {
        double reward = wubu_ball_ttc_verifier_score(
            cfg, candidates + (size_t)index * cfg->dim, target);
        if (!(reward >= 0.0)) return -1;
        if (reward > best) {
            best = reward;
            chosen = index;
        }
    }
    if (best_index) *best_index = chosen;
    if (best_reward) *best_reward = best;
    return 0;
}

int wubu_ball_ttc_majority_vote(const uint32_t *labels,
                                const double *weights, uint32_t count,
                                uint32_t num_labels, uint32_t *label_out,
                                double *share_out)
{
    if (!labels || count == 0u || num_labels == 0u || !label_out) return -1;
    double *tally = (double *)calloc(num_labels, sizeof(double));
    if (!tally) return -1;
    double total = 0.0;
    int status = 0;
    for (uint32_t index = 0u; index < count; index++) {
        if (labels[index] >= num_labels) {
            status = -1;
            break;
        }
        double weight = weights ? weights[index] : 1.0;
        if (!isfinite(weight) || weight < 0.0) {
            status = -1;
            break;
        }
        tally[labels[index]] += weight;
        total += weight;
    }
    if (status == 0 && !(total > 0.0)) status = -1;
    if (status == 0) {
        uint32_t winner = 0u;
        double best = tally[0];
        for (uint32_t label = 1u; label < num_labels; label++) {
            if (tally[label] > best) {
                best = tally[label];
                winner = label;
            }
        }
        *label_out = winner;
        if (share_out) *share_out = best / total;
    }
    free(tally);
    return status;
}

int wubu_ball_ttc_geodesic_consensus(const WuBuBallTtcCfg *cfg,
                                     const double *points,
                                     const double *weights, uint32_t count,
                                     double *out)
{
    if (!cfg || !points || !out || count == 0u ||
        wubu_ball_ttc_cfg_validate(cfg) != 0) return -1;
    size_t dim = (size_t)cfg->dim;
    double *mean = (double *)calloc(dim, sizeof(double));
    double *tangent = (double *)calloc(dim, sizeof(double));
    double *shifted = (double *)calloc(dim, sizeof(double));
    double *temporary = (double *)calloc(dim, sizeof(double));
    double *delta = (double *)calloc(dim, sizeof(double));
    if (!mean || !tangent || !shifted || !temporary || !delta) {
        free(mean); free(tangent); free(shifted); free(temporary); free(delta);
        return -1;
    }
    double total = 0.0;
    for (uint32_t index = 0u; index < count; index++) {
        double weight = weights ? weights[index] : 1.0;
        if (!isfinite(weight) || weight < 0.0) {
            total = -1.0;
            break;
        }
        const double *point = points + (size_t)index * dim;
        int status = wubu_ball_ttc_log0(cfg, point, tangent);
        if (status != 0) {
            total = -1.0;
            break;
        }
        for (size_t axis = 0; axis < dim; axis++) {
            mean[axis] += weight * tangent[axis];
        }
        total += weight;
    }
    int status = 0;
    if (!(total > 0.0)) status = -1;
    if (status == 0) {
        for (size_t axis = 0; axis < dim; axis++) mean[axis] /= total;
        status = wubu_ball_ttc_exp0(cfg, mean, out);
    }
    for (uint32_t iteration = 0u;
         status == 0 && iteration < cfg->consensus_max_iters; iteration++) {
        memset(tangent, 0, dim * sizeof(double));
        double weight_sum = 0.0;
        for (uint32_t index = 0u; index < count; index++) {
            double weight = weights ? weights[index] : 1.0;
            if (weight <= 0.0) continue;
            const double *point = points + (size_t)index * dim;
            for (size_t axis = 0; axis < dim; axis++) {
                temporary[axis] = -out[axis];
            }
            status = wubu_ball_ttc_mobius_add(cfg, temporary, point, shifted);
            if (status != 0) break;
            status = wubu_ball_ttc_log0(cfg, shifted, temporary);
            if (status != 0) break;
            for (size_t axis = 0; axis < dim; axis++) {
                tangent[axis] += weight * temporary[axis];
            }
            weight_sum += weight;
        }
        if (status != 0 || !(weight_sum > 0.0)) {
            if (status == 0) status = -1;
            break;
        }
        double tangent_norm = 0.0;
        for (size_t axis = 0; axis < dim; axis++) {
            tangent[axis] /= weight_sum;
            tangent_norm += tangent[axis] * tangent[axis];
        }
        tangent_norm = sqrt(tangent_norm);
        if (tangent_norm <= cfg->consensus_tolerance) break;
        for (size_t axis = 0; axis < dim; axis++) {
            temporary[axis] = cfg->consensus_step * tangent[axis];
        }
        status = wubu_ball_ttc_exp0(cfg, temporary, delta);
        if (status != 0) break;
        status = wubu_ball_ttc_mobius_add(cfg, out, delta, temporary);
        if (status != 0) break;
        memcpy(out, temporary, dim * sizeof(double));
    }
    free(mean); free(tangent); free(shifted); free(temporary); free(delta);
    return status;
}

static double ttc_agreement(const WuBuBallTtcCfg *cfg, const double *points,
                            const double *weights, const uint32_t *labels,
                            uint32_t count, const double *consensus,
                            double vote_share)
{
    double weight_sum = 0.0;
    double distance_sum = 0.0;
    for (uint32_t index = 0u; index < count; index++) {
        double weight = weights ? weights[index] : 1.0;
        if (!(weight > 0.0)) continue;
        double distance = wubu_ball_ttc_geodesic_distance(
            cfg, points + (size_t)index * cfg->dim, consensus);
        if (!(distance >= 0.0)) distance = 0.0;
        distance_sum += weight * distance;
        weight_sum += weight;
    }
    double mean_distance = weight_sum > 0.0 ? distance_sum / weight_sum : 0.0;
    double geometric = exp(-mean_distance);
    (void)labels;
    double agreement = cfg->consensus_vote_weight * vote_share +
                       cfg->consensus_geo_weight * geometric;
    if (agreement < 0.0) agreement = 0.0;
    if (agreement > 1.0) agreement = 1.0;
    return agreement;
}

int wubu_ball_ttc_consensus_choice(const WuBuBallTtcCfg *cfg,
                                   const double *points,
                                   const uint32_t *labels,
                                   const double *confidences,
                                   uint32_t count, double *consensus_out,
                                   uint32_t *label_out,
                                   double *agreement_out)
{
    if (!cfg || !points || !labels || count == 0u ||
        wubu_ball_ttc_cfg_validate(cfg) != 0) return -1;
    size_t dim = (size_t)cfg->dim;
    double *consensus = (double *)calloc(dim, sizeof(double));
    if (!consensus) return -1;
    double *weights = (double *)calloc(count, sizeof(double));
    if (!weights) {
        free(consensus);
        return -1;
    }
    uint32_t max_label = 0u;
    for (uint32_t index = 0u; index < count; index++) {
        if (labels[index] > max_label) max_label = labels[index];
        double confidence = confidences ? confidences[index] : 1.0;
        weights[index] = (isfinite(confidence) && confidence > 0.0)
            ? confidence : 1.0;
    }
    int status = wubu_ball_ttc_geodesic_consensus(
        cfg, points, weights, count, consensus);
    uint32_t winner = 0u;
    double share = 0.0;
    if (status == 0) {
        status = wubu_ball_ttc_majority_vote(
            labels, weights, count, max_label + 1u, &winner, &share);
    }
    if (status == 0) {
        double agreement = ttc_agreement(
            cfg, points, weights, labels, count, consensus, share);
        if (consensus_out) memcpy(consensus_out, consensus, dim * sizeof(double));
        if (label_out) *label_out = winner;
        if (agreement_out) *agreement_out = agreement;
    }
    free(consensus);
    free(weights);
    return status;
}

static void ttc_node_clear(WuBuBallTtcTree *tree, uint32_t index)
{
    WuBuBallTtcNode *node = &tree->nodes[index];
    node->parent = -1;
    node->first_child = -1;
    node->next_sibling = -1;
    node->depth = 0u;
    node->visits = 0u;
    node->child_count = 0u;
    node->value_sum = 0.0;
    node->reward = 0.0;
    node->prior = 1.0;
    node->pruned = 0;
}

int wubu_ball_ttc_tree_init(const WuBuBallTtcCfg *cfg,
                            WuBuBallTtcTree *tree,
                            const double *root_point)
{
    if (!cfg || !tree || wubu_ball_ttc_cfg_validate(cfg) != 0) return -1;
    if (root_point && !ttc_finite(root_point, cfg->dim)) return -1;
    memset(tree, 0, sizeof(*tree));
    tree->cfg = *cfg;
    tree->capacity = cfg->max_nodes;
    tree->nodes = (WuBuBallTtcNode *)calloc(cfg->max_nodes,
                                            sizeof(WuBuBallTtcNode));
    tree->points = (double *)calloc((size_t)cfg->max_nodes * cfg->dim,
                                    sizeof(double));
    if (!tree->nodes || !tree->points) {
        wubu_ball_ttc_tree_free(tree);
        return -1;
    }
    tree->count = 1u;
    ttc_node_clear(tree, 0u);
    if (root_point) {
        memcpy(tree->points, root_point, (size_t)cfg->dim * sizeof(double));
    }
    return 0;
}

void wubu_ball_ttc_tree_free(WuBuBallTtcTree *tree)
{
    if (!tree) return;
    free(tree->nodes);
    free(tree->points);
    memset(tree, 0, sizeof(*tree));
}

int wubu_ball_ttc_tree_reset(WuBuBallTtcTree *tree,
                             const double *root_point)
{
    if (!tree || !tree->nodes || !tree->points || tree->capacity == 0u) return -1;
    if (root_point && !ttc_finite(root_point, tree->cfg.dim)) return -1;
    tree->count = 1u;
    ttc_node_clear(tree, 0u);
    memset(tree->points, 0, (size_t)tree->cfg.dim * sizeof(double));
    if (root_point) {
        memcpy(tree->points, root_point,
               (size_t)tree->cfg.dim * sizeof(double));
    }
    return 0;
}

const double *wubu_ball_ttc_node_point(const WuBuBallTtcTree *tree,
                                       int32_t node)
{
    if (!tree || !tree->points || node < 0 ||
        (uint32_t)node >= tree->count) return NULL;
    return tree->points + (size_t)node * tree->cfg.dim;
}

int wubu_ball_ttc_expand(const WuBuBallTtcCfg *cfg, WuBuBallTtcTree *tree,
                         int32_t node, const double *child_tangents,
                         const double *priors, uint32_t count)
{
    if (!cfg || !tree || !tree->nodes || !tree->points || !child_tangents ||
        count == 0u || node < 0 || (uint32_t)node >= tree->count ||
        wubu_ball_ttc_cfg_validate(cfg) != 0) return -1;
    if (cfg->dim != tree->cfg.dim || cfg->curvature != tree->cfg.curvature) return -1;
    if (tree->nodes[node].child_count + count > cfg->max_children) return -1;
    if (tree->count + count > tree->capacity) return -1;
    size_t dim = (size_t)cfg->dim;
    const double *parent_point = wubu_ball_ttc_node_point(tree, node);
    double *temporary = (double *)calloc(dim, sizeof(double));
    if (!temporary) return -1;

    double prior_total = 0.0;
    if (priors) {
        for (uint32_t index = 0u; index < count; index++) {
            if (!isfinite(priors[index]) || priors[index] < 0.0) {
                free(temporary);
                return -1;
            }
            prior_total += priors[index];
        }
    }

    int32_t previous_sibling = -1;
    if (tree->nodes[node].child_count > 0u) {
        previous_sibling = tree->nodes[node].first_child;
        while (tree->nodes[previous_sibling].next_sibling >= 0) {
            previous_sibling = tree->nodes[previous_sibling].next_sibling;
        }
    }
    int status = 0;
    for (uint32_t index = 0u; index < count && status == 0; index++) {
        status = wubu_ball_ttc_exp0(
            cfg, child_tangents + (size_t)index * dim, temporary);
        if (status != 0) break;
        int32_t child = (int32_t)tree->count;
        double *destination = tree->points + (size_t)child * dim;
        status = wubu_ball_ttc_mobius_add(cfg, parent_point, temporary,
                                          destination);
        if (status != 0) break;
        tree->count++;
        ttc_node_clear(tree, (uint32_t)child);
        WuBuBallTtcNode *child_node = &tree->nodes[child];
        child_node->parent = node;
        child_node->depth = tree->nodes[node].depth + 1u;
        if (!priors) {
            child_node->prior = 1.0 / (double)count;
        } else if (prior_total > cfg->eps) {
            child_node->prior = priors[index] / prior_total;
        } else {
            child_node->prior = 1.0 / (double)count;
        }
        if (previous_sibling < 0) {
            tree->nodes[node].first_child = child;
        } else {
            tree->nodes[previous_sibling].next_sibling = child;
        }
        previous_sibling = child;
        tree->nodes[node].child_count++;
    }
    free(temporary);
    return status;
}

double wubu_ball_ttc_ucb1_score(const WuBuBallTtcCfg *cfg,
                                const WuBuBallTtcTree *tree,
                                int32_t parent, int32_t child)
{
    if (!cfg || !tree || !tree->nodes || parent < 0 || child < 0 ||
        (uint32_t)parent >= tree->count || (uint32_t)child >= tree->count ||
        wubu_ball_ttc_cfg_validate(cfg) != 0) return -1.0;
    const WuBuBallTtcNode *parent_node = &tree->nodes[parent];
    const WuBuBallTtcNode *child_node = &tree->nodes[child];
    double exploitation = child_node->visits > 0u
        ? child_node->value_sum / (double)child_node->visits
        : 0.0;
    double exploration = cfg->ucb_exploration *
        sqrt(log((double)parent_node->visits + 1.0) /
             ((double)child_node->visits + cfg->eps));
    const double *parent_point = wubu_ball_ttc_node_point(tree, parent);
    const double *child_point = wubu_ball_ttc_node_point(tree, child);
    double geometry = 0.0;
    if (parent_point && child_point) {
        double distance = wubu_ball_ttc_geodesic_distance(
            cfg, parent_point, child_point);
        if (distance > 0.0) {
            geometry = cfg->ucb_geometry_gain * distance /
                       (1.0 + (double)child_node->depth);
        }
    }
    return exploitation + exploration + geometry +
           cfg->prior_weight * child_node->prior;
}

int32_t wubu_ball_ttc_select(const WuBuBallTtcCfg *cfg,
                             const WuBuBallTtcTree *tree, int32_t parent)
{
    if (!cfg || !tree || !tree->nodes || parent < 0 ||
        (uint32_t)parent >= tree->count ||
        wubu_ball_ttc_cfg_validate(cfg) != 0) return -1;
    int32_t best = -1;
    double best_score = -1e300;
    int32_t child = tree->nodes[parent].first_child;
    while (child >= 0) {
        if (!tree->nodes[child].pruned) {
            double score = wubu_ball_ttc_ucb1_score(cfg, tree, parent, child);
            if (score > best_score) {
                best_score = score;
                best = child;
            }
        }
        child = tree->nodes[child].next_sibling;
    }
    return best;
}

int wubu_ball_ttc_backpropagate(const WuBuBallTtcCfg *cfg,
                                WuBuBallTtcTree *tree, int32_t node,
                                double reward)
{
    if (!cfg || !tree || !tree->nodes || node < 0 ||
        (uint32_t)node >= tree->count || !isfinite(reward) ||
        wubu_ball_ttc_cfg_validate(cfg) != 0) return -1;
    int32_t current = node;
    while (current >= 0) {
        tree->nodes[current].visits++;
        tree->nodes[current].value_sum += reward;
        if (current == node) tree->nodes[current].reward = reward;
        current = tree->nodes[current].parent;
    }
    return 0;
}

static int ttc_expand_seeded(const WuBuBallTtcCfg *cfg,
                             WuBuBallTtcTree *tree, int32_t node)
{
    uint32_t count = cfg->branching_factor;
    size_t dim = (size_t)cfg->dim;
    double *tangents = (double *)calloc((size_t)count * dim, sizeof(double));
    if (!tangents) return -1;
    uint64_t base_seed = cfg->seed ^ (uint64_t)tree->count;
    for (uint32_t branch = 0u; branch < count; branch++) {
        wubu_ball_ttc_seed_child(cfg, base_seed,
                                 tree->nodes[node].depth, branch,
                                 tangents + (size_t)branch * dim);
    }
    int status = wubu_ball_ttc_expand(cfg, tree, node, tangents, NULL, count);
    free(tangents);
    return status;
}

static int ttc_has_unpruned_child(const WuBuBallTtcTree *tree, int32_t node)
{
    int32_t child = tree->nodes[node].first_child;
    while (child >= 0) {
        if (!tree->nodes[child].pruned) return 1;
        child = tree->nodes[child].next_sibling;
    }
    return 0;
}

int wubu_ball_ttc_search(const WuBuBallTtcCfg *cfg, WuBuBallTtcTree *tree,
                         uint32_t budget, const double *target,
                         WuBuBallTtcSearchReport *report)
{
    if (!cfg || !tree || !tree->nodes || !tree->points || !target ||
        budget == 0u || wubu_ball_ttc_cfg_validate(cfg) != 0 ||
        tree->count == 0u) return -1;
    if (cfg->dim != tree->cfg.dim || cfg->curvature != tree->cfg.curvature) return -1;
    WuBuBallTtcSearchReport local;
    memset(&local, 0, sizeof(local));
    local.best_node = 0;
    local.best_reward = wubu_ball_ttc_verifier_score(
        cfg, wubu_ball_ttc_node_point(tree, 0), target);
    if (!(local.best_reward >= 0.0)) local.best_reward = 0.0;

    double *target_dir = (double *)calloc((size_t)cfg->dim, sizeof(double));
    if (!target_dir) return -1;
    double target_norm = ttc_norm(target, cfg->dim);
    if (target_norm > cfg->eps) {
        for (uint32_t axis = 0u; axis < cfg->dim; axis++) {
            target_dir[axis] = target[axis] / target_norm;
        }
    }
    int status = 0;
    for (uint32_t simulation = 0u; simulation < budget; simulation++) {
        int32_t node = 0;
        status = 0;
        while (tree->nodes[node].child_count > 0u) {
            int32_t selected = wubu_ball_ttc_select(cfg, tree, node);
            if (selected < 0) {
                local.backtracks++;
                break;
            }
            node = selected;
            if (tree->nodes[node].depth >= cfg->max_depth) break;
        }
        double reward = 0.0;
        if (tree->nodes[node].child_count == 0u &&
            tree->nodes[node].depth < cfg->max_depth) {
            if (ttc_expand_seeded(cfg, tree, node) == 0) {
                local.expansions++;
                int32_t best_child = -1;
                double best_reward = -1e300;
                int32_t child = tree->nodes[node].first_child;
                while (child >= 0) {
                    int32_t next = tree->nodes[child].next_sibling;
                    const double *point = wubu_ball_ttc_node_point(tree, child);
                    double child_reward = wubu_ball_ttc_verifier_score(
                        cfg, point, target);
                    tree->nodes[child].reward = child_reward;
                    int pruned = 0;
                    if (target_norm > cfg->eps &&
                        wubu_ball_ttc_should_prune(cfg, point, target_dir)) {
                        int pruned_count = wubu_ball_ttc_prune_branch(
                            cfg, tree, child);
                        if (pruned_count > 0) {
                            local.prunes += (uint32_t)pruned_count;
                            pruned = 1;
                        }
                    }
                    if (!pruned && child_reward > best_reward) {
                        best_reward = child_reward;
                        best_child = child;
                    }
                    child = next;
                }
                if (best_child >= 0) {
                    node = best_child;
                    reward = best_reward;
                } else {
                    local.backtracks++;
                    const double *point = wubu_ball_ttc_node_point(tree, node);
                    reward = wubu_ball_ttc_verifier_score(cfg, point, target);
                }
            } else {
                const double *point = wubu_ball_ttc_node_point(tree, node);
                reward = wubu_ball_ttc_verifier_score(cfg, point, target);
            }
        } else {
            const double *point = wubu_ball_ttc_node_point(tree, node);
            reward = wubu_ball_ttc_verifier_score(cfg, point, target);
        }
        if (status != 0 || !(reward >= 0.0)) {
            status = -1;
            break;
        }
        if (wubu_ball_ttc_backpropagate(cfg, tree, node, reward) != 0) {
            status = -1;
            break;
        }
        local.simulations++;
        if (reward > local.best_reward) {
            local.best_reward = reward;
            local.best_node = node;
        }
    }
    free(target_dir);
    if (status != 0) return -1;
    const double *best_point = wubu_ball_ttc_node_point(tree, local.best_node);
    double best_distance = wubu_ball_ttc_geodesic_distance(
        cfg, best_point, target);
    local.best_distance = best_distance >= 0.0 ? best_distance : 0.0;
    if (report) *report = local;
    return 0;
}

int wubu_ball_ttc_should_prune(const WuBuBallTtcCfg *cfg,
                               const double *point,
                               const double *boundary_dir)
{
    if (!cfg || !point || !boundary_dir ||
        wubu_ball_ttc_cfg_validate(cfg) != 0 ||
        !ttc_finite(point, cfg->dim) ||
        !ttc_finite(boundary_dir, cfg->dim)) return -1;
    double level = wubu_ball_ttc_horosphere_level(cfg, point, boundary_dir);
    return level < cfg->horosphere_threshold ? 1 : 0;
}

static void ttc_subtree_stats(const WuBuBallTtcTree *tree, int32_t node,
                              uint32_t *visits, double *value,
                              uint32_t *newly_pruned)
{
    int32_t child = tree->nodes[node].first_child;
    while (child >= 0) {
        ttc_subtree_stats(tree, child, visits, value, newly_pruned);
        child = tree->nodes[child].next_sibling;
    }
    if (!tree->nodes[node].pruned) (*newly_pruned)++;
    *visits += tree->nodes[node].visits;
    *value += tree->nodes[node].value_sum;
}

static void ttc_subtree_mark(WuBuBallTtcTree *tree, int32_t node)
{
    int32_t child = tree->nodes[node].first_child;
    while (child >= 0) {
        int32_t next = tree->nodes[child].next_sibling;
        ttc_subtree_mark(tree, child);
        child = next;
    }
    tree->nodes[node].pruned = 1;
    tree->nodes[node].visits = 0u;
    tree->nodes[node].value_sum = 0.0;
    tree->nodes[node].reward = 0.0;
}

int wubu_ball_ttc_prune_branch(const WuBuBallTtcCfg *cfg,
                               WuBuBallTtcTree *tree, int32_t node)
{
    if (!cfg || !tree || !tree->nodes || node < 0 ||
        (uint32_t)node >= tree->count ||
        wubu_ball_ttc_cfg_validate(cfg) != 0) return -1;
    if (tree->nodes[node].pruned) return 0;
    uint32_t visits = 0u;
    double value = 0.0;
    uint32_t newly_pruned = 0u;
    ttc_subtree_stats(tree, node, &visits, &value, &newly_pruned);
    int32_t ancestor = tree->nodes[node].parent;
    while (ancestor >= 0) {
        WuBuBallTtcNode *up = &tree->nodes[ancestor];
        up->visits = up->visits >= visits ? up->visits - visits : 0u;
        up->value_sum -= value;
        if (up->value_sum < 0.0) up->value_sum = 0.0;
        ancestor = up->parent;
    }
    ttc_subtree_mark(tree, node);
    return (int)newly_pruned;
}

int32_t wubu_ball_ttc_backtrack(const WuBuBallTtcCfg *cfg,
                                const WuBuBallTtcTree *tree, int32_t node)
{
    if (!cfg || !tree || !tree->nodes || node < 0 ||
        (uint32_t)node >= tree->count ||
        wubu_ball_ttc_cfg_validate(cfg) != 0) return -1;
    int32_t current = node;
    while (current != 0) {
        int32_t parent = tree->nodes[current].parent;
        if (parent < 0) return 0;
        if (ttc_has_unpruned_child(tree, parent)) return parent;
        current = parent;
    }
    return 0;
}

void wubu_ball_ttc_seed_child(const WuBuBallTtcCfg *cfg, uint64_t seed,
                              uint32_t depth, uint32_t branch,
                              double *tangent)
{
    if (!cfg || !tangent || cfg->dim == 0u) return;
    uint64_t base = (cfg->seed ^ seed) +
                    0x9E3779B97F4A7C15ULL * (uint64_t)(depth + 1u) +
                    0xBF58476D1CE4E5B9ULL * (uint64_t)(branch + 1u);
    for (uint32_t axis = 0u; axis < cfg->dim; axis++) {
        uint64_t mixed = ttc_mix(base + (uint64_t)axis * 0x94D049BB133111EBULL);
        tangent[axis] = cfg->rollout_scale * ttc_unit_signed(mixed);
    }
}

int wubu_ball_ttc_rollout_batch(const WuBuBallTtcCfg *cfg,
                                const double *start_point, uint64_t seed,
                                uint32_t rollouts, const double *target,
                                double *points_out, double *rewards_out)
{
    if (!cfg || !rollouts || !target || !points_out || !rewards_out ||
        wubu_ball_ttc_cfg_validate(cfg) != 0) return -1;
    size_t dim = (size_t)cfg->dim;
    double *current = (double *)calloc(dim, sizeof(double));
    double *next = (double *)calloc(dim, sizeof(double));
    double *tangent = (double *)calloc(dim, sizeof(double));
    if (!current || !next || !tangent) {
        free(current); free(next); free(tangent);
        return -1;
    }
    int status = 0;
    for (uint32_t rollout = 0u; rollout < rollouts && status == 0; rollout++) {
        if (start_point) {
            memcpy(current, start_point, dim * sizeof(double));
        } else {
            memset(current, 0, dim * sizeof(double));
        }
        for (uint32_t depth = 0u; depth < cfg->rollout_depth; depth++) {
            wubu_ball_ttc_seed_child(
                cfg, seed + (uint64_t)rollout * 0x9E3779B97F4A7C15ULL,
                depth, depth, tangent);
            status = wubu_ball_ttc_geodesic_step(cfg, current, tangent, next);
            if (status != 0) break;
            memcpy(current, next, dim * sizeof(double));
        }
        if (status != 0) break;
        double *destination = points_out + (size_t)rollout * dim;
        memcpy(destination, current, dim * sizeof(double));
        double reward = wubu_ball_ttc_verifier_score(cfg, destination, target);
        if (!(reward >= 0.0)) {
            status = -1;
            break;
        }
        rewards_out[rollout] = reward;
    }
    free(current); free(next); free(tangent);
    return status;
}

int wubu_ball_ttc_refine(const WuBuBallTtcCfg *cfg,
                         const double *start_point, const double *target,
                         double *point_inout,
                         WuBuBallTtcRefineReport *report)
{
    if (!cfg || !start_point || !target || !point_inout ||
        wubu_ball_ttc_cfg_validate(cfg) != 0) return -1;
    size_t dim = (size_t)cfg->dim;
    double *point = (double *)calloc(dim, sizeof(double));
    double *grad = (double *)calloc(dim, sizeof(double));
    double *tangent = (double *)calloc(dim, sizeof(double));
    double *next = (double *)calloc(dim, sizeof(double));
    if (!point || !grad || !tangent || !next) {
        free(point); free(grad); free(tangent); free(next);
        return -1;
    }
    memcpy(point, start_point, dim * sizeof(double));
    WuBuBallTtcRefineReport local;
    memset(&local, 0, sizeof(local));
    local.initial_score = wubu_ball_ttc_verifier_score(cfg, point, target);
    if (!(local.initial_score >= 0.0)) {
        free(point); free(grad); free(tangent); free(next);
        return -1;
    }
    double previous = local.initial_score;
    local.final_score = local.initial_score;
    int status = 0;
    for (uint32_t iteration = 1u; iteration <= cfg->refine_max_iters; iteration++) {
        status = wubu_ball_ttc_verifier_grad(cfg, point, target, grad);
        if (status != 0) break;
        double norm2 = 0.0;
        for (size_t axis = 0; axis < dim; axis++) {
            norm2 += point[axis] * point[axis];
        }
        double interior = 1.0 - cfg->curvature * norm2;
        if (!(interior > cfg->eps)) interior = cfg->eps;
        double riemannian = interior * interior * 0.25;
        double step = cfg->refine_step;
        double candidate_score = previous;
        int accepted = 0;
        while (step >= cfg->refine_min_step) {
            for (size_t axis = 0; axis < dim; axis++) {
                tangent[axis] = step * riemannian * grad[axis];
            }
            status = wubu_ball_ttc_geodesic_step(cfg, point, tangent, next);
            if (status != 0) break;
            double score = wubu_ball_ttc_verifier_score(cfg, next, target);
            if (!(score >= 0.0)) {
                status = -1;
                break;
            }
            if (score > candidate_score) {
                candidate_score = score;
                accepted = 1;
                break;
            }
            step *= cfg->refine_backtrack;
        }
        if (status != 0) break;
        local.iterations = iteration;
        if (!accepted) {
            local.converged = 1;
            break;
        }
        memcpy(point, next, dim * sizeof(double));
        local.final_score = candidate_score;
        double improvement = candidate_score - previous;
        previous = candidate_score;
        if (improvement <= cfg->refine_tolerance) {
            local.converged = 1;
            break;
        }
    }
    if (status == 0) {
        double distance = wubu_ball_ttc_geodesic_distance(cfg, point, target);
        local.final_distance = distance >= 0.0 ? distance : 0.0;
        memcpy(point_inout, point, dim * sizeof(double));
        if (report) *report = local;
    }
    free(point); free(grad); free(tangent); free(next);
    return status;
}

double wubu_ball_ttc_shell_curvature(const WuBuBallTtcCfg *cfg,
                                     uint32_t index, uint32_t count)
{
    if (!cfg || count == 0u || index >= count ||
        wubu_ball_ttc_cfg_validate(cfg) != 0) return -1.0;
    double phase = count > 1u
        ? (double)index / (double)(count - 1u)
        : 0.0;
    double smooth = ttc_smoothstep(0.0, 1.0, phase);
    return cfg->curvature_min +
           (cfg->curvature_max - cfg->curvature_min) * smooth;
}

int wubu_ball_ttc_shells_init(const WuBuBallTtcCfg *cfg, uint32_t count,
                              WuBuBallTtcShells *shells)
{
    if (!cfg || !shells || count == 0u ||
        wubu_ball_ttc_cfg_validate(cfg) != 0) return -1;
    memset(shells, 0, sizeof(*shells));
    shells->dim = cfg->dim;
    shells->count = count;
    size_t total_points = (size_t)count * cfg->dim;
    shells->points = (double *)calloc(total_points, sizeof(double));
    shells->curvatures = (double *)calloc(count, sizeof(double));
    shells->entropies = (double *)calloc(count, sizeof(double));
    shells->slacks = (double *)calloc(count, sizeof(double));
    shells->budgets = (double *)calloc(count, sizeof(double));
    shells->radii = (double *)calloc(count, sizeof(double));
    shells->confidences = (double *)calloc(count, sizeof(double));
    shells->labels = (uint32_t *)calloc(count, sizeof(uint32_t));
    if (!shells->points || !shells->curvatures || !shells->entropies ||
        !shells->slacks || !shells->budgets || !shells->radii ||
        !shells->confidences || !shells->labels) {
        wubu_ball_ttc_shells_free(shells);
        return -1;
    }
    for (uint32_t index = 0u; index < count; index++) {
        shells->curvatures[index] =
            wubu_ball_ttc_shell_curvature(cfg, index, count);
        shells->slacks[index] = 1.0;
        shells->budgets[index] = cfg->budget_min;
    }
    return 0;
}

void wubu_ball_ttc_shells_free(WuBuBallTtcShells *shells)
{
    if (!shells) return;
    free(shells->points);
    free(shells->curvatures);
    free(shells->entropies);
    free(shells->slacks);
    free(shells->budgets);
    free(shells->radii);
    free(shells->confidences);
    free(shells->labels);
    memset(shells, 0, sizeof(*shells));
}

int wubu_ball_ttc_shell_update(const WuBuBallTtcCfg *cfg,
                               WuBuBallTtcShells *shells, uint32_t index,
                               const double *point, double entropy,
                               uint32_t label, double confidence)
{
    if (!cfg || !shells || !shells->points || index >= shells->count ||
        !point || !isfinite(entropy) || entropy < 0.0 ||
        !isfinite(confidence) ||
        shells->dim != cfg->dim ||
        wubu_ball_ttc_cfg_validate(cfg) != 0) return -1;
    WuBuBallTtcCfg local = *cfg;
    local.curvature = wubu_ball_ttc_shell_curvature(cfg, index, shells->count);
    double slack = wubu_ball_ttc_curvature_slack(&local, point);
    if (!(slack >= 0.0)) return -1;
    double budget = wubu_ball_ttc_compute_budget(cfg, entropy, slack);
    if (!(budget >= 0.0)) return -1;
    size_t dim = (size_t)cfg->dim;
    memcpy(shells->points + (size_t)index * dim, point, dim * sizeof(double));
    shells->curvatures[index] = local.curvature;
    shells->entropies[index] = entropy;
    shells->slacks[index] = slack;
    shells->budgets[index] = budget;
    shells->radii[index] = sqrt(local.curvature) * ttc_norm(point, dim);
    shells->labels[index] = label;
    shells->confidences[index] = confidence;
    return 0;
}

int wubu_ball_ttc_self_consistency(const WuBuBallTtcCfg *cfg,
                                    const WuBuBallTtcShells *shells,
                                    double *consensus_out,
                                    double *agreement_out)
{
    if (!cfg || !shells || !shells->points || shells->count == 0u ||
        shells->dim != cfg->dim ||
        wubu_ball_ttc_cfg_validate(cfg) != 0) return -1;
    uint32_t count = shells->count;
    double *weights = (double *)calloc(count, sizeof(double));
    double *consensus = (double *)calloc((size_t)cfg->dim, sizeof(double));
    if (!weights || !consensus) {
        free(weights); free(consensus);
        return -1;
    }
    uint32_t max_label = 0u;
    for (uint32_t index = 0u; index < count; index++) {
        if (shells->labels[index] > max_label) max_label = shells->labels[index];
        double confidence = shells->confidences[index];
        weights[index] = (isfinite(confidence) && confidence > 0.0)
            ? confidence : 1.0;
    }
    int status = wubu_ball_ttc_geodesic_consensus(
        cfg, shells->points, weights, count, consensus);
    uint32_t winner = 0u;
    double share = 0.0;
    if (status == 0) {
        status = wubu_ball_ttc_majority_vote(
            shells->labels, weights, count, max_label + 1u, &winner, &share);
    }
    if (status == 0) {
        double agreement = ttc_agreement(
            cfg, shells->points, weights, shells->labels, count,
            consensus, share);
        if (consensus_out) {
            memcpy(consensus_out, consensus, (size_t)cfg->dim * sizeof(double));
        }
        if (agreement_out) *agreement_out = agreement;
    }
    free(weights);
    free(consensus);
    return status;
}

static double ttc_visits_entropy(const WuBuBallTtcCfg *cfg,
                                 const WuBuBallTtcTree *tree)
{
    uint32_t children = tree->nodes[0].child_count;
    if (children == 0u) return 0.0;
    double *logits = (double *)calloc(children, sizeof(double));
    if (!logits) return -1.0;
    uint32_t index = 0u;
    int32_t child = tree->nodes[0].first_child;
    while (child >= 0 && index < children) {
        logits[index++] = (double)tree->nodes[child].visits;
        child = tree->nodes[child].next_sibling;
    }
    double entropy = wubu_ball_ttc_entropy(cfg, logits, index);
    free(logits);
    return entropy;
}

int wubu_ball_ttc_nested_search(const WuBuBallTtcCfg *cfg,
                                const double *target,
                                WuBuBallTtcShells *shells,
                                WuBuBallTtcNestedReport *report)
{
    if (!cfg || !target || !shells || !shells->points || shells->count == 0u ||
        shells->dim != cfg->dim ||
        wubu_ball_ttc_cfg_validate(cfg) != 0) return -1;
    size_t dim = (size_t)cfg->dim;
    double *start = (double *)calloc(dim, sizeof(double));
    double *consensus = (double *)calloc(dim, sizeof(double));
    if (!start || !consensus) {
        free(start); free(consensus);
        return -1;
    }
    WuBuBallTtcNestedReport local;
    memset(&local, 0, sizeof(local));
    local.best_score = -1.0;
    local.best_shell = 0u;
    double previous_entropy = 0.0;
    double previous_slack = 1.0;
    int status = 0;
    for (uint32_t index = 0u; index < shells->count; index++) {
        WuBuBallTtcCfg local_cfg = *cfg;
        local_cfg.curvature =
            wubu_ball_ttc_shell_curvature(cfg, index, shells->count);
        double budget_value = wubu_ball_ttc_compute_budget(
            cfg, previous_entropy, previous_slack);
        if (!(budget_value >= 0.0)) { status = -1; break; }
        uint32_t budget = (uint32_t)floor(budget_value + 0.5);
        if (budget < 1u) budget = 1u;
        WuBuBallTtcTree tree;
        status = wubu_ball_ttc_tree_init(&local_cfg, &tree, start);
        if (status != 0) break;
        WuBuBallTtcSearchReport search_report;
        memset(&search_report, 0, sizeof(search_report));
        status = wubu_ball_ttc_search(
            &local_cfg, &tree, budget, target, &search_report);
        if (status == 0) {
            const double *point = wubu_ball_ttc_node_point(
                &tree, search_report.best_node);
            double entropy = ttc_visits_entropy(cfg, &tree);
            if (!(entropy >= 0.0)) {
                status = -1;
            } else {
                double score = wubu_ball_ttc_verifier_score(
                    &local_cfg, point, target);
                if (!(score >= 0.0)) {
                    status = -1;
                } else {
                    double confidence = score;
                    if (confidence < 0.0) confidence = 0.0;
                    if (confidence > 1.0) confidence = 1.0;
                    status = wubu_ball_ttc_shell_update(
                        cfg, shells, index, point, entropy,
                        (uint32_t)search_report.best_node, confidence);
                    if (status == 0) {
                        local.total_simulations += search_report.simulations;
                        local.total_prunes += search_report.prunes;
                        if (score > local.best_score) {
                            local.best_score = score;
                            local.best_shell = index;
                        }
                        memcpy(start, point, dim * sizeof(double));
                        previous_entropy = entropy;
                        double slack = wubu_ball_ttc_curvature_slack(
                            &local_cfg, point);
                        previous_slack = slack >= 0.0 ? slack : 0.0;
                    }
                }
            }
        }
        wubu_ball_ttc_tree_free(&tree);
        if (status != 0) break;
    }
    if (status == 0) {
        double agreement = 0.0;
        status = wubu_ball_ttc_self_consistency(
            cfg, shells, consensus, &agreement);
        if (status == 0) {
            local.shells = shells->count;
            local.agreement = agreement;
            if (report) *report = local;
        }
    }
    free(start);
    free(consensus);
    return status;
}

int wubu_ball_ttc_benchmark(const WuBuBallTtcCfg *cfg, const double *target,
                            uint32_t budget, uint32_t repeats,
                            WuBuBallTtcBenchReport *report)
{
    if (!cfg || !target || !report || budget == 0u || repeats == 0u ||
        wubu_ball_ttc_cfg_validate(cfg) != 0) return -1;
    WuBuBallTtcBenchReport local;
    memset(&local, 0, sizeof(local));
    double distance_sum = 0.0;
    clock_t start = clock();
    int status = 0;
    for (uint32_t repeat = 0u; repeat < repeats && status == 0; repeat++) {
        WuBuBallTtcTree tree;
        status = wubu_ball_ttc_tree_init(cfg, &tree, NULL);
        if (status != 0) break;
        WuBuBallTtcSearchReport search_report;
        memset(&search_report, 0, sizeof(search_report));
        status = wubu_ball_ttc_search(cfg, &tree, budget, target,
                                      &search_report);
        if (status == 0) {
            distance_sum += search_report.best_distance;
            if (tree.nodes[search_report.best_node].visits >
                local.best_visits) {
                local.best_visits =
                    tree.nodes[search_report.best_node].visits;
            }
            local.simulations += search_report.simulations;
        }
        wubu_ball_ttc_tree_free(&tree);
    }
    clock_t finish = clock();
    if (status == 0) {
        double elapsed = (double)(finish - start) / (double)CLOCKS_PER_SEC;
        if (elapsed <= 0.0) elapsed = 1.0 / (double)CLOCKS_PER_SEC;
        local.elapsed_seconds = elapsed;
        local.simulations_per_second =
            (double)local.simulations / elapsed;
        local.mean_geodesic_distance = distance_sum / (double)repeats;
        *report = local;
    }
    return status;
}
