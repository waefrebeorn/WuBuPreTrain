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

#include <float.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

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

static double ttc_reward_clamp(double value)
{
    if (isfinite(value)) return value;
    if (value > 0.0) return DBL_MAX;
    if (value < 0.0) return -DBL_MAX;
    return 0.0;
}

static uint32_t ttc_available_workers(void)
{
    long online = sysconf(_SC_NPROCESSORS_ONLN);
    if (online <= 1) return 1u;
    return online > 64 ? 64u : (uint32_t)online;
}

static uint32_t ttc_choose_workers(uint32_t items, uint32_t minimum_per_worker)
{
    if (items == 0u || minimum_per_worker == 0u) return 1u;
    uint32_t available = ttc_available_workers();
    if (available <= 1u) return 1u;
    if ((uint64_t)items < (uint64_t)available * minimum_per_worker) return 1u;
    return available < items ? available : items;
}

static double ttc_quantization_step(const WuBuBallTtcCfg *cfg)
{
    double step = sqrt(cfg->eps);
    if (!(step > 0.0) || !isfinite(step)) step = cfg->eps;
    if (!(step > 0.0) || !isfinite(step)) step = DBL_MIN;
    return step;
}

static int64_t ttc_quantize_bin(double value, double step)
{
    double scaled = value / step;
    if (!isfinite(scaled)) {
        return scaled > 0.0 ? INT64_MAX : INT64_MIN;
    }
    if (scaled >= (double)INT64_MAX) return INT64_MAX;
    if (scaled <= (double)INT64_MIN) return INT64_MIN;
    return (int64_t)llround(scaled);
}

static uint32_t ttc_budget_round_u32(double value)
{
    if (isnan(value) || value <= 0.0) return 1u;
    if (value >= (double)UINT32_MAX) return UINT32_MAX;
    double rounded = floor(value + 0.5);
    if (rounded < 1.0) rounded = 1.0;
    if (rounded >= (double)UINT32_MAX) return UINT32_MAX;
    return (uint32_t)rounded;
}

static uint64_t ttc_point_hash(const WuBuBallTtcCfg *cfg, const double *point)
{
    double step = ttc_quantization_step(cfg);
    uint64_t hash = ttc_mix((uint64_t)cfg->dim);
    for (uint32_t index = 0u; index < cfg->dim; index++) {
        int64_t bin = ttc_quantize_bin(point[index], step);
        uint64_t mixed = ttc_mix((uint64_t)bin ^
            ((uint64_t)(index + 1u) * 0x9E3779B97F4A7C15ULL));
        hash ^= mixed;
    }
    return ttc_mix(hash);
}

static int ttc_point_quantized_equal(const WuBuBallTtcCfg *cfg,
                                     const double *left, const double *right)
{
    double step = ttc_quantization_step(cfg);
    for (uint32_t index = 0u; index < cfg->dim; index++) {
        if (ttc_quantize_bin(left[index], step) !=
            ttc_quantize_bin(right[index], step)) return 0;
    }
    return 1;
}

static int ttc_tree_has_transposition(const WuBuBallTtcTree *tree,
                                      const WuBuBallTtcCfg *cfg,
                                      const double *point)
{
    if (!tree || !tree->points || !cfg || !point || cfg->dim == 0u) return 0;
    double step = ttc_quantization_step(cfg);
    int64_t lead_bin = ttc_quantize_bin(point[0], step);
    uint64_t hash = ttc_point_hash(cfg, point);
    for (uint32_t index = 0u; index < tree->count; index++) {
        const double *existing =
            tree->points + (size_t)index * (size_t)cfg->dim;
        if (ttc_quantize_bin(existing[0], step) != lead_bin) continue;
        if (ttc_point_hash(cfg, existing) != hash) continue;
        if (ttc_point_quantized_equal(cfg, point, existing)) return 1;
    }
    return 0;
}

static int ttc_group_stats(const double *values, uint32_t count,
                           double eps, double *scale_out, double *mean_out,
                           double *std_out)
{
    if (!values || count == 0u || !scale_out || !mean_out || !std_out) return -1;
    double scale = 0.0;
    for (uint32_t index = 0u; index < count; index++) {
        if (!isfinite(values[index])) return -1;
        double magnitude = fabs(values[index]);
        if (magnitude > scale) scale = magnitude;
    }
    if (!(scale > 0.0)) scale = 1.0;
    double mean = 0.0;
    double m2 = 0.0;
    for (uint32_t index = 0u; index < count; index++) {
        double delta = values[index] / scale - mean;
        mean += delta / (double)(index + 1u);
        double delta_after = values[index] / scale - mean;
        m2 += delta * delta_after;
    }
    if (!isfinite(mean) || !isfinite(m2)) return -1;
    double variance = count > 1u ? m2 / (double)(count - 1u) : 0.0;
    if (!(variance > 0.0)) variance = 0.0;
    double std = sqrt(variance);
    if (!isfinite(std)) return -1;
    double floor = eps > 0.0 && isfinite(eps) ? eps : DBL_MIN;
    if (!(std >= floor)) std = floor;
    *scale_out = scale;
    *mean_out = mean;
    *std_out = std;
    return 0;
}

static double ttc_clamped_group_kl(const double *advantages, uint32_t count,
                                   double eps)
{
    if (!advantages || count == 0u) return 0.0;
    double maximum = advantages[0];
    for (uint32_t index = 1u; index < count; index++) {
        if (advantages[index] > maximum) maximum = advantages[index];
    }
    double total = 0.0;
    for (uint32_t index = 0u; index < count; index++) {
        total += exp(advantages[index] - maximum);
    }
    if (!(total > 0.0) || !isfinite(total)) return 0.0;
    double kl = 0.0;
    for (uint32_t index = 0u; index < count; index++) {
        double probability = exp(advantages[index] - maximum) / total;
        if (probability < eps) probability = eps;
        kl += probability * log(probability * (double)count);
    }
    double cap = count > 1u ? log((double)count) : 0.0;
    if (!isfinite(kl) || kl < 0.0) kl = 0.0;
    if (kl > cap) kl = cap;
    return kl;
}

static double ttc_conformal_weight(double confidence, double eps)
{
    double floor = eps > 0.0 && isfinite(eps) ? eps : DBL_MIN;
    if (!isfinite(confidence)) return 1.0;
    if (confidence <= 0.0) return floor;
    if (confidence >= 1.0) return -log(floor);
    double nonconformity = 1.0 - confidence;
    if (nonconformity < floor) nonconformity = floor;
    double weight = -log(nonconformity);
    if (!(weight > 0.0) || !isfinite(weight)) return floor;
    return weight;
}

static int ttc_normalize_weights(const double *weights, uint32_t count,
                                 double *normalized)
{
    if (!weights || count == 0u || !normalized) return -1;
    double maximum = 0.0;
    for (uint32_t index = 0u; index < count; index++) {
        if (!isfinite(weights[index]) || weights[index] < 0.0) return -1;
        if (weights[index] > maximum) maximum = weights[index];
    }
    if (!(maximum > 0.0)) return -1;
    for (uint32_t index = 0u; index < count; index++) {
        normalized[index] = weights[index] / maximum;
    }
    return 0;
}

static int ttc_logit_validity(double value)
{
    if (isnan(value) || value == INFINITY) return -1;
    if (value == -INFINITY) return 0;
    return 1;
}

static int ttc_candidate_valid(const WuBuBallTtcCfg *cfg,
                               const double *candidate, const double *target)
{
    if (!cfg || !candidate || !target ||
        !ttc_finite(candidate, cfg->dim) || !ttc_finite(target, cfg->dim)) {
        return 0;
    }
    double distance = wubu_ball_ttc_geodesic_distance(cfg, candidate, target);
    return distance >= 0.0 && isfinite(distance);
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
    if (!isfinite(cfg->curvature) || !(cfg->curvature > 0.0) ||
        !isfinite(cfg->curvature_min) || !(cfg->curvature_min > 0.0) ||
        !isfinite(cfg->curvature_max) || !(cfg->curvature_max > 0.0)) return -1;
    if (!(cfg->curvature_min <= cfg->curvature_max)) return -1;
    if (!isfinite(cfg->max_norm_ratio) ||
        !(cfg->max_norm_ratio > 0.0 && cfg->max_norm_ratio < 1.0)) return -1;
    if (!isfinite(cfg->eps) || !(cfg->eps > 0.0)) return -1;
    if (cfg->max_nodes == 0u || cfg->max_depth == 0u ||
        cfg->max_children == 0u) return -1;
    if (cfg->branching_factor == 0u ||
        cfg->branching_factor > cfg->max_children) return -1;
    if (!isfinite(cfg->ucb_exploration) || !(cfg->ucb_exploration >= 0.0) ||
        !isfinite(cfg->ucb_geometry_gain) || !(cfg->ucb_geometry_gain >= 0.0) ||
        !isfinite(cfg->prior_weight) || !(cfg->prior_weight >= 0.0)) return -1;
    if (!isfinite(cfg->horosphere_threshold)) return -1;
    if (!isfinite(cfg->verifier_beta) || !(cfg->verifier_beta > 0.0) ||
        !isfinite(cfg->verifier_gain) || !(cfg->verifier_gain > 0.0) ||
        !isfinite(cfg->verifier_bias) ||
        !isfinite(cfg->verifier_fd_eps) || !(cfg->verifier_fd_eps > 0.0)) return -1;
    if (!isfinite(cfg->consensus_step) || !(cfg->consensus_step > 0.0) ||
        !isfinite(cfg->consensus_tolerance) || !(cfg->consensus_tolerance > 0.0) ||
        cfg->consensus_max_iters == 0u) return -1;
    if (!isfinite(cfg->consensus_vote_weight) ||
        !(cfg->consensus_vote_weight >= 0.0 &&
          cfg->consensus_vote_weight <= 1.0)) return -1;
    if (!isfinite(cfg->consensus_geo_weight) ||
        !(cfg->consensus_geo_weight >= 0.0 &&
          cfg->consensus_geo_weight <= 1.0)) return -1;
    if (!isfinite(cfg->entropy_temperature) ||
        !(cfg->entropy_temperature > 0.0)) return -1;
    if (!isfinite(cfg->budget_base) ||
        !isfinite(cfg->budget_entropy_gain) || !(cfg->budget_entropy_gain >= 0.0) ||
        !isfinite(cfg->budget_curvature_gain) || !(cfg->budget_curvature_gain >= 0.0)) return -1;
    if (!isfinite(cfg->budget_min) || !isfinite(cfg->budget_max) ||
        !(cfg->budget_min >= 1.0) || !(cfg->budget_max >= cfg->budget_min)) return -1;
    if (!isfinite(cfg->refine_step) || !(cfg->refine_step > 0.0) ||
        !isfinite(cfg->refine_min_step) || !(cfg->refine_min_step > 0.0) ||
        !isfinite(cfg->refine_backtrack) ||
        !(cfg->refine_backtrack > 0.0 && cfg->refine_backtrack < 1.0) ||
        !isfinite(cfg->refine_tolerance) || !(cfg->refine_tolerance > 0.0) ||
        cfg->refine_max_iters == 0u) return -1;
    if (!isfinite(cfg->rollout_scale) || !(cfg->rollout_scale > 0.0) ||
        cfg->rollout_depth == 0u) return -1;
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
    if (!(curvature * left_norm2 < 1.0) ||
        !(curvature * right_norm2 < 1.0)) return -1;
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

static int ttc_geodesic_step_into(const WuBuBallTtcCfg *cfg,
                                  const double *point, const double *tangent,
                                  double *scratch, double *out)
{
    int status = wubu_ball_ttc_exp0(cfg, tangent, scratch);
    if (status == 0) {
        status = wubu_ball_ttc_mobius_add(cfg, point, scratch, out);
    }
    if (status == 0) ttc_clamp_ball(cfg, out);
    return status;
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
    int status = ttc_geodesic_step_into(
        cfg, point, tangent, local_tangent, out);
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
    if (!cfg || !logits || count == 0u) return -1.0;
    WuBuBallTtcCfg local = *cfg;
    if (isnan(local.entropy_temperature) ||
        local.entropy_temperature < 0.0) return -1.0;
    if (local.entropy_temperature == 0.0) {
        local.entropy_temperature = cfg->eps > 0.0 && isfinite(cfg->eps)
            ? cfg->eps : DBL_MIN;
    }
    if (wubu_ball_ttc_cfg_validate(&local) != 0) return -1.0;

    int any_unmasked = 0;
    long double maximum = -LDBL_MAX;
    for (uint32_t index = 0u; index < count; index++) {
        int state = ttc_logit_validity(logits[index]);
        if (state < 0) return -1.0;
        if (state == 0) continue;
        any_unmasked = 1;
        long double scaled = (long double)logits[index] /
                             (long double)local.entropy_temperature;
        if (scaled > maximum) maximum = scaled;
    }
    if (!any_unmasked) return 0.0;

    long double total = 0.0L;
    for (uint32_t index = 0u; index < count; index++) {
        if (logits[index] == -INFINITY) continue;
        long double scaled = (long double)logits[index] /
                             (long double)local.entropy_temperature;
        total += expl(scaled - maximum);
    }
    if (!(total > 0.0L) || !isfinite((double)total)) return 0.0;

    long double entropy = 0.0L;
    long double floor = (long double)local.eps;
    for (uint32_t index = 0u; index < count; index++) {
        if (logits[index] == -INFINITY) continue;
        long double scaled = (long double)logits[index] /
                             (long double)local.entropy_temperature;
        long double probability = expl(scaled - maximum) / total;
        if (probability > floor) {
            entropy -= probability * logl(probability);
        }
    }
    if (!(entropy >= 0.0L) || !isfinite((double)entropy)) entropy = 0.0L;
    return (double)entropy;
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
        budgets[index] = ttc_budget_round_u32(budget);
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
    if (!(distance >= 0.0) || !isfinite(distance)) return -1.0;
    double decay = exp(-cfg->verifier_beta * distance);
    double score = cfg->verifier_gain * decay + cfg->verifier_bias;
    if (!isfinite(score)) {
        long double calibrated =
            (long double)cfg->verifier_gain *
            expl(-(long double)cfg->verifier_beta * (long double)distance) +
            (long double)cfg->verifier_bias;
        score = (double)calibrated;
    }
    return ttc_reward_clamp(score);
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
    if (!(candidate_inside > cfg->eps) || !(target_inside > cfg->eps) ||
        !isfinite(candidate_inside) || !isfinite(target_inside)) return -1;
    double argument = 1.0 +
        2.0 * curvature * difference2 / (candidate_inside * target_inside);
    if (!isfinite(argument)) return -1;
    if (argument < 1.0) argument = 1.0;
    double root = sqrt(curvature);
    double distance = acosh(argument) / root;
    if (!isfinite(distance)) return -1;
    double reward_gain = cfg->verifier_gain * exp(-cfg->verifier_beta * distance);
    reward_gain = ttc_reward_clamp(reward_gain);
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
        grad[index] = ttc_reward_clamp(-cfg->verifier_beta * reward_gain * dd);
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
        !ttc_candidate_valid(cfg, candidate, target)) return -1;
    size_t count = (size_t)cfg->dim;
    double *work = (double *)calloc(count, sizeof(double));
    if (!work) return -1;
    memcpy(work, candidate, count * sizeof(double));
    int status = 0;
    for (size_t index = 0; index < count && status == 0; index++) {
        double original = work[index];
        work[index] = original + fd_eps;
        int plus_valid = ttc_candidate_valid(cfg, work, target);
        double plus = plus_valid
            ? wubu_ball_ttc_verifier_score(cfg, work, target) : -1.0;
        work[index] = original - fd_eps;
        int minus_valid = ttc_candidate_valid(cfg, work, target);
        double minus = minus_valid
            ? wubu_ball_ttc_verifier_score(cfg, work, target) : -1.0;
        work[index] = original;
        if (!plus_valid || !minus_valid ||
            !isfinite(plus) || !isfinite(minus)) {
            status = -1;
            break;
        }
        grad[index] = (plus - minus) / (2.0 * fd_eps);
    }
    free(work);
    return status;
}

typedef struct {
    const WuBuBallTtcCfg *cfg;
    const double *candidates;
    const double *target;
    double *grads;
    uint32_t begin;
    uint32_t end;
    int status;
} TtcGradWorker;

static void *ttc_verifier_grad_thread(void *arg)
{
    TtcGradWorker *worker = (TtcGradWorker *)arg;
    size_t dim = (size_t)worker->cfg->dim;
    int status = 0;
    for (uint32_t index = worker->begin;
         index < worker->end && status == 0; index++) {
        status = wubu_ball_ttc_verifier_grad(
            worker->cfg,
            worker->candidates + (size_t)index * dim,
            worker->target,
            worker->grads + (size_t)index * dim);
    }
    worker->status = status;
    return NULL;
}

static int ttc_verifier_grad_batch_workers(const WuBuBallTtcCfg *cfg,
                                           const double *candidates,
                                           const double *target, uint32_t count,
                                           double *grad_sum_out,
                                           uint32_t worker_count)
{
    if (!cfg || !candidates || !target || !grad_sum_out || count == 0u ||
        wubu_ball_ttc_cfg_validate(cfg) != 0 ||
        !ttc_finite(target, cfg->dim)) return -1;
    if (worker_count == 0u) worker_count = 1u;
    if (worker_count > count) worker_count = count;
    if (worker_count > 64u) worker_count = 64u;
    size_t dim = (size_t)cfg->dim;
    double *grads = (double *)calloc((size_t)count * dim, sizeof(double));
    if (!grads) return -1;
    int status = 0;
    if (worker_count <= 1u) {
        for (uint32_t index = 0u; index < count && status == 0; index++) {
            status = wubu_ball_ttc_verifier_grad(
                cfg, candidates + (size_t)index * dim, target,
                grads + (size_t)index * dim);
        }
    } else {
        TtcGradWorker workers[64];
        pthread_t threads[64];
        uint8_t created[64];
        memset(workers, 0, sizeof(workers));
        memset(created, 0, sizeof(created));
        for (uint32_t worker_index = 0u;
             worker_index < worker_count; worker_index++) {
            workers[worker_index].cfg = cfg;
            workers[worker_index].candidates = candidates;
            workers[worker_index].target = target;
            workers[worker_index].grads = grads;
            workers[worker_index].begin = (uint32_t)(
                ((uint64_t)count * worker_index) / worker_count);
            workers[worker_index].end = (uint32_t)(
                ((uint64_t)count * (worker_index + 1u)) / worker_count);
            if (pthread_create(&threads[worker_index], NULL,
                               ttc_verifier_grad_thread,
                               &workers[worker_index]) == 0) {
                created[worker_index] = 1u;
            } else {
                ttc_verifier_grad_thread(&workers[worker_index]);
            }
        }
        for (uint32_t worker_index = 0u;
             worker_index < worker_count; worker_index++) {
            if (created[worker_index]) {
                (void)pthread_join(threads[worker_index], NULL);
            }
        }
        for (uint32_t worker_index = 0u;
             worker_index < worker_count; worker_index++) {
            if (workers[worker_index].status != 0) status = -1;
        }
    }
    if (status == 0) {
        memset(grad_sum_out, 0, dim * sizeof(double));
        for (uint32_t index = 0u; index < count; index++) {
            for (size_t axis = 0u; axis < dim; axis++) {
                grad_sum_out[axis] += grads[(size_t)index * dim + axis];
            }
        }
        if (!ttc_finite(grad_sum_out, dim)) status = -1;
    }
    free(grads);
    return status;
}

static int ttc_verifier_grad_batch(const WuBuBallTtcCfg *cfg,
                                   const double *candidates,
                                   const double *target, uint32_t count,
                                   double *grad_sum_out)
{
    return ttc_verifier_grad_batch_workers(
        cfg, candidates, target, count, grad_sum_out,
        ttc_choose_workers(count, 2u));
}

typedef struct {
    const WuBuBallTtcCfg *cfg;
    const double *candidates;
    const double *target;
    double *rewards;
    uint32_t begin;
    uint32_t end;
    int status;
} TtcBestOfNWorker;

static void ttc_best_of_n_slice(TtcBestOfNWorker *worker)
{
    size_t dim = (size_t)worker->cfg->dim;
    int status = 0;
    for (uint32_t index = worker->begin;
         index < worker->end && status == 0; index++) {
        const double *candidate = worker->candidates + (size_t)index * dim;
        if (!ttc_candidate_valid(worker->cfg, candidate, worker->target)) {
            status = -1;
            break;
        }
        double reward = wubu_ball_ttc_verifier_score(
            worker->cfg, candidate, worker->target);
        if (!isfinite(reward)) {
            status = -1;
            break;
        }
        worker->rewards[index] = ttc_reward_clamp(reward);
    }
    worker->status = status;
}

static void *ttc_best_of_n_thread(void *arg)
{
    ttc_best_of_n_slice((TtcBestOfNWorker *)arg);
    return NULL;
}

static int ttc_best_of_n_rewards(const WuBuBallTtcCfg *cfg,
                                 const double *candidates, uint32_t count,
                                 const double *target, double *rewards,
                                 uint32_t worker_count)
{
    if (!cfg || !candidates || !target || !rewards || count == 0u) return -1;
    if (worker_count == 0u) worker_count = 1u;
    if (worker_count > count) worker_count = count;
    if (worker_count > 64u) worker_count = 64u;
    if (worker_count <= 1u) {
        TtcBestOfNWorker worker;
        memset(&worker, 0, sizeof(worker));
        worker.cfg = cfg;
        worker.candidates = candidates;
        worker.target = target;
        worker.rewards = rewards;
        worker.begin = 0u;
        worker.end = count;
        ttc_best_of_n_slice(&worker);
        return worker.status;
    }
    TtcBestOfNWorker workers[64];
    pthread_t threads[64];
    uint8_t created[64];
    memset(workers, 0, sizeof(workers));
    memset(created, 0, sizeof(created));
    for (uint32_t worker_index = 0u; worker_index < worker_count; worker_index++) {
        workers[worker_index].cfg = cfg;
        workers[worker_index].candidates = candidates;
        workers[worker_index].target = target;
        workers[worker_index].rewards = rewards;
        workers[worker_index].begin = (uint32_t)(
            ((uint64_t)count * worker_index) / worker_count);
        workers[worker_index].end = (uint32_t)(
            ((uint64_t)count * (worker_index + 1u)) / worker_count);
        if (pthread_create(&threads[worker_index], NULL,
                           ttc_best_of_n_thread,
                           &workers[worker_index]) == 0) {
            created[worker_index] = 1u;
        } else {
            ttc_best_of_n_slice(&workers[worker_index]);
        }
    }
    for (uint32_t worker_index = 0u; worker_index < worker_count; worker_index++) {
        if (created[worker_index]) {
            (void)pthread_join(threads[worker_index], NULL);
        }
    }
    int status = 0;
    for (uint32_t worker_index = 0u; worker_index < worker_count; worker_index++) {
        if (workers[worker_index].status != 0) status = -1;
    }
    return status;
}

int wubu_ball_ttc_best_of_n(const WuBuBallTtcCfg *cfg,
                            const double *candidates, uint32_t count,
                            const double *target, uint32_t *best_index,
                            double *best_reward)
{
    if (!cfg || !candidates || count == 0u || !target ||
        wubu_ball_ttc_cfg_validate(cfg) != 0 ||
        !ttc_finite(target, cfg->dim)) return -1;
    if (count == 1u) {
        if (!ttc_candidate_valid(cfg, candidates, target)) return -1;
        double reward = wubu_ball_ttc_verifier_score(cfg, candidates, target);
        if (!isfinite(reward)) return -1;
        if (best_index) *best_index = 0u;
        if (best_reward) *best_reward = ttc_reward_clamp(reward);
        return 0;
    }
    enum { TTC_SMALL_GROUP = 64u };
    double stack_workspace[TTC_SMALL_GROUP * 2u];
    double *workspace = stack_workspace;
    double *heap_workspace = NULL;
    if (count > TTC_SMALL_GROUP) {
        heap_workspace = (double *)calloc((size_t)count * 2u, sizeof(double));
        if (!heap_workspace) return -1;
        workspace = heap_workspace;
    }
    double *rewards = workspace;
    double *advantages = workspace + (size_t)count;
    int status = ttc_best_of_n_rewards(cfg, candidates, count, target, rewards,
                                       ttc_choose_workers(count, 2u));
    if (status == 0) {
        double scale = 1.0;
        double mean = 0.0;
        double std = 1.0;
        if (ttc_group_stats(rewards, count, cfg->eps, &scale, &mean, &std) != 0) {
            status = -1;
        } else {
            for (uint32_t index = 0u; index < count; index++) {
                advantages[index] = (rewards[index] / scale - mean) / std;
            }
            double kl = ttc_clamped_group_kl(advantages, count, cfg->eps);
            double calibration = 1.0 / (1.0 + kl);
            double tie_tolerance = sqrt(cfg->eps);
            uint32_t chosen = 0u;
            double best_advantage = -DBL_MAX;
            for (uint32_t index = 0u; index < count; index++) {
                double advantage = advantages[index] * calibration;
                if (index == 0u || advantage > best_advantage + tie_tolerance) {
                    best_advantage = advantage;
                    chosen = index;
                }
            }
            if (best_index) *best_index = chosen;
            if (best_reward) *best_reward = rewards[chosen];
        }
    }
    free(heap_workspace);
    return status;
}

typedef struct {
    uint32_t label;
    double weight;
} TtcVoteEntry;

static int ttc_vote_entry_compare(const void *left, const void *right)
{
    const TtcVoteEntry *first = (const TtcVoteEntry *)left;
    const TtcVoteEntry *second = (const TtcVoteEntry *)right;
    if (first->label < second->label) return -1;
    if (first->label > second->label) return 1;
    return 0;
}

int wubu_ball_ttc_majority_vote(const uint32_t *labels,
                                const double *weights, uint32_t count,
                                uint32_t num_labels, uint32_t *label_out,
                                double *share_out)
{
    if (!labels || count == 0u || num_labels == 0u || !label_out) return -1;
    double *normalized = NULL;
    if (weights) {
        normalized = (double *)calloc(count, sizeof(double));
        if (!normalized) return -1;
        if (ttc_normalize_weights(weights, count, normalized) != 0) {
            free(normalized);
            return -1;
        }
    }
    TtcVoteEntry *entries =
        (TtcVoteEntry *)calloc(count, sizeof(TtcVoteEntry));
    if (!entries) {
        free(normalized);
        return -1;
    }
    double total = 0.0;
    for (uint32_t index = 0u; index < count; index++) {
        if (labels[index] >= num_labels) {
            free(entries);
            free(normalized);
            return -1;
        }
        double weight = normalized ? normalized[index] : 1.0;
        entries[index].label = labels[index];
        entries[index].weight = weight;
        total += weight;
    }
    if (!(total > 0.0)) {
        free(entries);
        free(normalized);
        return -1;
    }
    qsort(entries, count, sizeof(TtcVoteEntry), ttc_vote_entry_compare);
    uint32_t winner = entries[0].label;
    uint32_t active_label = entries[0].label;
    double active_weight = 0.0;
    double best = 0.0;
    for (uint32_t index = 0u; index < count; index++) {
        if (entries[index].label != active_label) {
            if (active_weight > best) {
                best = active_weight;
                winner = active_label;
            }
            active_label = entries[index].label;
            active_weight = 0.0;
        }
        active_weight += entries[index].weight;
    }
    if (active_weight > best) {
        best = active_weight;
        winner = active_label;
    }
    *label_out = winner;
    if (share_out) *share_out = best / total;
    free(entries);
    free(normalized);
    return 0;
}

int wubu_ball_ttc_geodesic_consensus(const WuBuBallTtcCfg *cfg,
                                     const double *points,
                                     const double *weights, uint32_t count,
                                     double *out)
{
    if (!cfg || !points || !out || count == 0u ||
        wubu_ball_ttc_cfg_validate(cfg) != 0) return -1;
    size_t dim = (size_t)cfg->dim;
    double *normalized = NULL;
    if (weights) {
        normalized = (double *)calloc(count, sizeof(double));
        if (!normalized) return -1;
        if (ttc_normalize_weights(weights, count, normalized) != 0) {
            free(normalized);
            return -1;
        }
    }
    double *workspace = (double *)calloc(dim * 5u, sizeof(double));
    if (!workspace) {
        free(normalized);
        return -1;
    }
    double *mean = workspace;
    double *tangent = workspace + dim;
    double *shifted = workspace + 2u * dim;
    double *temporary = workspace + 3u * dim;
    double *delta = workspace + 4u * dim;
    double total = 0.0;
    for (uint32_t index = 0u; index < count; index++) {
        double weight = normalized ? normalized[index] : 1.0;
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
            double base_weight = normalized ? normalized[index] : 1.0;
            if (!(base_weight > 0.0)) continue;
            const double *point = points + (size_t)index * dim;
            double distance = wubu_ball_ttc_geodesic_distance(cfg, point, out);
            if (!(distance >= 0.0) || !isfinite(distance)) distance = 0.0;
            double diversity = 1.0 + cfg->consensus_geo_weight *
                               distance / (1.0 + distance);
            double weight = base_weight * diversity;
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
    free(normalized);
    free(workspace);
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

static int ttc_consensus_vote_weights(const WuBuBallTtcCfg *cfg,
                                      const double *points,
                                      const double *weights, uint32_t count,
                                      const double *consensus,
                                      double *vote_weights)
{
    size_t dim = (size_t)cfg->dim;
    for (uint32_t index = 0u; index < count; index++) {
        double distance = wubu_ball_ttc_geodesic_distance(
            cfg, points + (size_t)index * dim, consensus);
        if (!(distance >= 0.0) || !isfinite(distance)) distance = 0.0;
        double diversity = 1.0 + cfg->consensus_geo_weight *
                           distance / (1.0 + distance);
        vote_weights[index] = weights[index] * diversity;
    }
    return 0;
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
    enum { TTC_CONSENSUS_SMALL = 256u };
    double stack_workspace[TTC_CONSENSUS_SMALL];
    double *workspace = stack_workspace;
    double *heap_workspace = NULL;
    if (dim + (size_t)count * 2u > TTC_CONSENSUS_SMALL) {
        heap_workspace =
            (double *)calloc(dim + (size_t)count * 2u, sizeof(double));
        if (!heap_workspace) return -1;
        workspace = heap_workspace;
    }
    double *consensus = workspace;
    double *weights = workspace + dim;
    double *vote_weights = workspace + dim + count;
    uint32_t max_label = 0u;
    for (uint32_t index = 0u; index < count; index++) {
        if (labels[index] > max_label) max_label = labels[index];
        double confidence = confidences ? confidences[index] : 1.0;
        weights[index] = ttc_conformal_weight(confidence, cfg->eps);
    }
    int status = 0;
    if (max_label == UINT32_MAX) {
        status = -1;
    } else if (ttc_normalize_weights(weights, count, weights) != 0) {
        status = -1;
    }
    if (status == 0) {
        status = wubu_ball_ttc_geodesic_consensus(
            cfg, points, weights, count, consensus);
    }
    uint32_t winner = 0u;
    double share = 0.0;
    if (status == 0) {
        (void)ttc_consensus_vote_weights(
            cfg, points, weights, count, consensus, vote_weights);
        status = wubu_ball_ttc_majority_vote(
            labels, vote_weights, count, max_label + 1u, &winner, &share);
    }
    if (status == 0) {
        double agreement = ttc_agreement(
            cfg, points, vote_weights, labels, count, consensus, share);
        if (consensus_out) memcpy(consensus_out, consensus, dim * sizeof(double));
        if (label_out) *label_out = winner;
        if (agreement_out) *agreement_out = agreement;
    }
    free(heap_workspace);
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
    if (tree->nodes[node].pruned) return -1;
    if ((uint64_t)tree->nodes[node].child_count + (uint64_t)count >
        (uint64_t)cfg->max_children) return -1;
    size_t dim = (size_t)cfg->dim;
    const double *parent_point = wubu_ball_ttc_node_point(tree, node);

    double prior_total = 0.0;
    if (priors) {
        for (uint32_t index = 0u; index < count; index++) {
            if (!isfinite(priors[index]) || priors[index] < 0.0) return -1;
            prior_total += priors[index];
        }
    }

    double *candidate_points =
        (double *)calloc((size_t)count * dim, sizeof(double));
    uint8_t *keep = (uint8_t *)calloc(count, sizeof(uint8_t));
    double *temporary = (double *)calloc(dim, sizeof(double));
    if (!candidate_points || !keep || !temporary) {
        free(candidate_points);
        free(keep);
        free(temporary);
        return -1;
    }

    int status = 0;
    uint32_t unique_count = 0u;
    for (uint32_t index = 0u; index < count && status == 0; index++) {
        status = wubu_ball_ttc_exp0(
            cfg, child_tangents + (size_t)index * dim, temporary);
        if (status != 0) break;
        double *candidate = candidate_points + (size_t)index * dim;
        status = wubu_ball_ttc_mobius_add(
            cfg, parent_point, temporary, candidate);
        if (status != 0) break;
        if (ttc_tree_has_transposition(tree, cfg, candidate)) continue;
        int duplicate = 0;
        for (uint32_t earlier = 0u; earlier < index; earlier++) {
            if (!keep[earlier]) continue;
            if (ttc_point_quantized_equal(
                    cfg, candidate,
                    candidate_points + (size_t)earlier * dim)) {
                duplicate = 1;
                break;
            }
        }
        if (duplicate) continue;
        keep[index] = 1u;
        unique_count++;
    }
    if (status == 0 &&
        (uint64_t)tree->count + (uint64_t)unique_count >
            (uint64_t)tree->capacity) {
        status = -1;
    }
    if (status == 0 && unique_count > 0u) {
        int32_t previous_sibling = -1;
        if (tree->nodes[node].child_count > 0u) {
            previous_sibling = tree->nodes[node].first_child;
            while (tree->nodes[previous_sibling].next_sibling >= 0) {
                previous_sibling = tree->nodes[previous_sibling].next_sibling;
            }
        }
        for (uint32_t index = 0u; index < count; index++) {
            if (!keep[index]) continue;
            int32_t child = (int32_t)tree->count;
            double *destination = tree->points + (size_t)child * dim;
            memcpy(destination,
                   candidate_points + (size_t)index * dim,
                   dim * sizeof(double));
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
    }
    free(candidate_points);
    free(keep);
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
    double exploration_coefficient = cfg->ucb_exploration;
    if (parent_node->visits > 1u) {
        exploration_coefficient *=
            1.0 + cfg->ucb_geometry_gain *
            log1p((double)(parent_node->visits - 1u));
    }
    double exploration = exploration_coefficient *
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
    double score = exploitation + exploration + geometry +
                   cfg->prior_weight * child_node->prior;
    return isfinite(score) ? score : -1.0;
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
        if (tree->nodes[current].visits < UINT32_MAX) {
            tree->nodes[current].visits++;
        }
        tree->nodes[current].value_sum =
            ttc_reward_clamp(tree->nodes[current].value_sum + reward);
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
        tree->count == 0u || tree->capacity == 0u) return -1;
    if (cfg->dim != tree->cfg.dim || cfg->curvature != tree->cfg.curvature) return -1;
    if (!ttc_finite(target, cfg->dim)) return -1;
    const double *root_point = wubu_ball_ttc_node_point(tree, 0);
    if (!ttc_candidate_valid(cfg, root_point, target)) return -1;
    WuBuBallTtcSearchReport local;
    memset(&local, 0, sizeof(local));
    local.best_node = 0;
    local.best_reward = wubu_ball_ttc_verifier_score(cfg, root_point, target);
    if (!isfinite(local.best_reward)) return -1;

    double *target_dir = (double *)calloc((size_t)cfg->dim, sizeof(double));
    uint8_t *attempted = (uint8_t *)calloc(tree->capacity, sizeof(uint8_t));
    if (!target_dir || !attempted) {
        free(target_dir);
        free(attempted);
        return -1;
    }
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
        int attempted_now = 0;
        if (tree->nodes[node].child_count == 0u &&
            tree->nodes[node].depth < cfg->max_depth &&
            !attempted[node]) {
            attempted[node] = 1u;
            attempted_now = 1;
            uint32_t before = tree->count;
            if (ttc_expand_seeded(cfg, tree, node) == 0 &&
                tree->count > before) {
                local.expansions++;
            }
        }
        double reward = 0.0;
        if (tree->nodes[node].child_count > 0u) {
            int32_t best_child = -1;
            double best_child_reward = -DBL_MAX;
            int32_t child = tree->nodes[node].first_child;
            while (child >= 0) {
                int32_t next = tree->nodes[child].next_sibling;
                const double *point = wubu_ball_ttc_node_point(tree, child);
                double child_reward = wubu_ball_ttc_verifier_score(
                    cfg, point, target);
                if (!isfinite(child_reward)) {
                    status = -1;
                    break;
                }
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
                if (!pruned && child_reward > best_child_reward) {
                    best_child_reward = child_reward;
                    best_child = child;
                }
                child = next;
            }
            if (status == 0) {
                if (best_child >= 0) {
                    node = best_child;
                    reward = best_child_reward;
                } else {
                    local.backtracks++;
                    const double *point = wubu_ball_ttc_node_point(tree, node);
                    reward = wubu_ball_ttc_verifier_score(cfg, point, target);
                }
            }
        } else {
            if (attempted_now) local.backtracks++;
            const double *point = wubu_ball_ttc_node_point(tree, node);
            reward = wubu_ball_ttc_verifier_score(cfg, point, target);
        }
        if (status != 0 || !isfinite(reward)) {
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
    free(attempted);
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
    if (!cfg || !tree || !tree->nodes || !isfinite(cfg->eps)) return -1;
    if (node < 0 || (uint32_t)node >= tree->count ||
        wubu_ball_ttc_cfg_validate(cfg) != 0) return -1;
    if (tree->nodes[node].pruned) return 0;
    if (!isfinite(tree->nodes[node].value_sum) ||
        !isfinite(tree->nodes[node].reward)) return -1;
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

typedef struct {
    const WuBuBallTtcCfg *cfg;
    const double *start_point;
    uint64_t seed;
    const double *target;
    double *points_out;
    double *rewards_out;
    uint32_t begin;
    uint32_t end;
    uint32_t prefix_depth;
    uint32_t group_size;
    int status;
} TtcRolloutWorker;

static int ttc_rollout_slice(TtcRolloutWorker *worker)
{
    if (!worker || worker->begin >= worker->end) return 0;
    const WuBuBallTtcCfg *cfg = worker->cfg;
    size_t dim = (size_t)cfg->dim;
    double *workspace = (double *)calloc(dim * 4u, sizeof(double));
    if (!workspace) return -1;
    double *current = workspace;
    double *next = workspace + dim;
    double *tangent = workspace + 2u * dim;
    double *scratch = workspace + 3u * dim;

    uint32_t first_group = 0u;
    uint32_t cache_groups = 0u;
    if (worker->prefix_depth > 0u && worker->group_size > 0u) {
        first_group = worker->begin / worker->group_size;
        uint32_t last_group = (worker->end - 1u) / worker->group_size;
        cache_groups = last_group - first_group + 1u;
    }
    double *prefix_cache = NULL;
    uint8_t *prefix_ready = NULL;
    if (cache_groups > 0u) {
        prefix_cache = (double *)calloc(
            (size_t)cache_groups * dim, sizeof(double));
        prefix_ready = (uint8_t *)calloc(cache_groups, sizeof(uint8_t));
        if (!prefix_cache || !prefix_ready) {
            free(prefix_cache);
            free(prefix_ready);
            free(workspace);
            return -1;
        }
    }

    int status = 0;
    for (uint32_t rollout = worker->begin;
         rollout < worker->end && status == 0; rollout++) {
        uint32_t start_depth = 0u;
        if (cache_groups > 0u) {
            uint32_t group = rollout / worker->group_size;
            uint32_t slot = group - first_group;
            double *prefix = prefix_cache + (size_t)slot * dim;
            if (!prefix_ready[slot]) {
                if (worker->start_point) {
                    memcpy(prefix, worker->start_point, dim * sizeof(double));
                } else {
                    memset(prefix, 0, dim * sizeof(double));
                }
                uint64_t prefix_seed = worker->seed +
                    (uint64_t)group * 0x9E3779B97F4A7C15ULL;
                for (uint32_t depth = 0u; depth < worker->prefix_depth; depth++) {
                    wubu_ball_ttc_seed_child(
                        cfg, prefix_seed, depth, 0u, tangent);
                    status = ttc_geodesic_step_into(
                        cfg, prefix, tangent, scratch, next);
                    if (status != 0) break;
                    memcpy(prefix, next, dim * sizeof(double));
                }
                if (status != 0) break;
                prefix_ready[slot] = 1u;
            }
            memcpy(current, prefix, dim * sizeof(double));
            start_depth = worker->prefix_depth;
        } else if (worker->start_point) {
            memcpy(current, worker->start_point, dim * sizeof(double));
        } else {
            memset(current, 0, dim * sizeof(double));
        }
        uint64_t rollout_seed = worker->seed +
            (uint64_t)rollout * 0x9E3779B97F4A7C15ULL;
        for (uint32_t depth = start_depth;
             depth < cfg->rollout_depth; depth++) {
            wubu_ball_ttc_seed_child(cfg, rollout_seed, depth, depth, tangent);
            status = ttc_geodesic_step_into(
                cfg, current, tangent, scratch, next);
            if (status != 0) break;
            memcpy(current, next, dim * sizeof(double));
        }
        if (status != 0) break;
        double *destination = worker->points_out + (size_t)rollout * dim;
        memcpy(destination, current, dim * sizeof(double));
        double reward = wubu_ball_ttc_verifier_score(
            cfg, destination, worker->target);
        if (!isfinite(reward)) {
            status = -1;
            break;
        }
        worker->rewards_out[rollout] = ttc_reward_clamp(reward);
    }
    free(prefix_cache);
    free(prefix_ready);
    free(workspace);
    return status;
}

static void *ttc_rollout_thread(void *arg)
{
    TtcRolloutWorker *worker = (TtcRolloutWorker *)arg;
    worker->status = ttc_rollout_slice(worker);
    return NULL;
}

static int ttc_rollout_batch_workers(const WuBuBallTtcCfg *cfg,
                                     const double *start_point, uint64_t seed,
                                     uint32_t rollouts, const double *target,
                                     double *points_out, double *rewards_out,
                                     uint32_t worker_count)
{
    if (!cfg || !rollouts || !target || !points_out || !rewards_out ||
        !isfinite(cfg->rollout_scale)) return -1;
    if (wubu_ball_ttc_cfg_validate(cfg) != 0 ||
        !ttc_finite(target, cfg->dim)) return -1;
    if (start_point && !ttc_finite(start_point, cfg->dim)) return -1;
    uint32_t prefix_depth = 0u;
    uint32_t group_size = 1u;
    if (cfg->rollout_depth >= 2u && cfg->branching_factor > 1u) {
        prefix_depth = 1u;
        group_size = cfg->branching_factor;
    }
    if (worker_count == 0u) worker_count = 1u;
    if (worker_count > rollouts) worker_count = rollouts;
    if (worker_count > 64u) worker_count = 64u;
    if (worker_count <= 1u) {
        TtcRolloutWorker worker;
        memset(&worker, 0, sizeof(worker));
        worker.cfg = cfg;
        worker.start_point = start_point;
        worker.seed = seed;
        worker.target = target;
        worker.points_out = points_out;
        worker.rewards_out = rewards_out;
        worker.begin = 0u;
        worker.end = rollouts;
        worker.prefix_depth = prefix_depth;
        worker.group_size = group_size;
        return ttc_rollout_slice(&worker);
    }
    TtcRolloutWorker workers[64];
    pthread_t threads[64];
    uint8_t created[64];
    memset(workers, 0, sizeof(workers));
    memset(created, 0, sizeof(created));
    for (uint32_t worker_index = 0u; worker_index < worker_count; worker_index++) {
        workers[worker_index].cfg = cfg;
        workers[worker_index].start_point = start_point;
        workers[worker_index].seed = seed;
        workers[worker_index].target = target;
        workers[worker_index].points_out = points_out;
        workers[worker_index].rewards_out = rewards_out;
        workers[worker_index].prefix_depth = prefix_depth;
        workers[worker_index].group_size = group_size;
        workers[worker_index].begin = (uint32_t)(
            ((uint64_t)rollouts * worker_index) / worker_count);
        workers[worker_index].end = (uint32_t)(
            ((uint64_t)rollouts * (worker_index + 1u)) / worker_count);
        if (pthread_create(&threads[worker_index], NULL, ttc_rollout_thread,
                           &workers[worker_index]) == 0) {
            created[worker_index] = 1u;
        } else {
            workers[worker_index].status = ttc_rollout_slice(&workers[worker_index]);
        }
    }
    for (uint32_t worker_index = 0u; worker_index < worker_count; worker_index++) {
        if (created[worker_index]) {
            (void)pthread_join(threads[worker_index], NULL);
        }
    }
    int status = 0;
    for (uint32_t worker_index = 0u; worker_index < worker_count; worker_index++) {
        if (workers[worker_index].status != 0) status = -1;
    }
    return status;
}

int wubu_ball_ttc_rollout_batch(const WuBuBallTtcCfg *cfg,
                                const double *start_point, uint64_t seed,
                                uint32_t rollouts, const double *target,
                                double *points_out, double *rewards_out)
{
    return ttc_rollout_batch_workers(
        cfg, start_point, seed, rollouts, target, points_out, rewards_out,
        ttc_choose_workers(rollouts, 2u));
}

int wubu_ball_ttc_refine(const WuBuBallTtcCfg *cfg,
                         const double *start_point, const double *target,
                         double *point_inout,
                         WuBuBallTtcRefineReport *report)
{
    if (!cfg || !start_point || !target || !point_inout ||
        !isfinite(cfg->refine_step)) return -1;
    if (wubu_ball_ttc_cfg_validate(cfg) != 0 ||
        !ttc_finite(start_point, cfg->dim) ||
        !ttc_finite(target, cfg->dim) ||
        !ttc_candidate_valid(cfg, start_point, target)) return -1;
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
    if (!isfinite(local.initial_score)) {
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
            if (!isfinite(score)) {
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
    double *vote_weights = (double *)calloc(count, sizeof(double));
    double *consensus = (double *)calloc((size_t)cfg->dim, sizeof(double));
    if (!weights || !vote_weights || !consensus) {
        free(weights); free(vote_weights); free(consensus);
        return -1;
    }
    uint32_t max_label = 0u;
    for (uint32_t index = 0u; index < count; index++) {
        if (shells->labels[index] > max_label) max_label = shells->labels[index];
        weights[index] = ttc_conformal_weight(
            shells->confidences[index], cfg->eps);
    }
    int status = 0;
    if (max_label == UINT32_MAX) {
        status = -1;
    } else if (ttc_normalize_weights(weights, count, weights) != 0) {
        status = -1;
    }
    if (status == 0) {
        status = wubu_ball_ttc_geodesic_consensus(
            cfg, shells->points, weights, count, consensus);
    }
    uint32_t winner = 0u;
    double share = 0.0;
    if (status == 0) {
        (void)ttc_consensus_vote_weights(
            cfg, shells->points, weights, count, consensus, vote_weights);
        status = wubu_ball_ttc_majority_vote(
            shells->labels, vote_weights, count, max_label + 1u,
            &winner, &share);
    }
    if (status == 0) {
        double agreement = ttc_agreement(
            cfg, shells->points, vote_weights, shells->labels, count,
            consensus, share);
        if (consensus_out) {
            memcpy(consensus_out, consensus, (size_t)cfg->dim * sizeof(double));
        }
        if (agreement_out) *agreement_out = agreement;
    }
    free(weights);
    free(vote_weights);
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
    local.best_score = -DBL_MAX;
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
        uint32_t budget = ttc_budget_round_u32(budget_value);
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
                if (!isfinite(score)) {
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

static double ttc_reference_verifier_score(const WuBuBallTtcCfg *cfg,
                                           const double *candidate,
                                           const double *target)
{
    long double curvature = (long double)cfg->curvature;
    long double difference = 0.0L;
    long double candidate_norm = 0.0L;
    long double target_norm = 0.0L;
    for (uint32_t axis = 0u; axis < cfg->dim; axis++) {
        long double delta = (long double)candidate[axis] -
                            (long double)target[axis];
        difference += delta * delta;
        candidate_norm += (long double)candidate[axis] *
                          (long double)candidate[axis];
        target_norm += (long double)target[axis] *
                       (long double)target[axis];
    }
    long double candidate_inside = 1.0L - curvature * candidate_norm;
    long double target_inside = 1.0L - curvature * target_norm;
    if (!(candidate_inside > 0.0L) || !(target_inside > 0.0L)) return NAN;
    long double sinh_argument = sqrtl(
        curvature * difference / (candidate_inside * target_inside));
    long double distance = 2.0L * asinhl(sinh_argument) / sqrtl(curvature);
    long double decay = expl(-(long double)cfg->verifier_beta * distance);
    return (double)((long double)cfg->verifier_gain * decay +
                    (long double)cfg->verifier_bias);
}

static int ttc_self_test_verifier_oracles(void)
{
    const uint32_t dims[] = {1u, 2u, 3u, 5u, 7u, 8u};
    uint64_t rng = 0x6A09E667F3BCC909ULL;
    for (size_t d = 0; d < sizeof(dims) / sizeof(dims[0]); d++) {
        uint32_t dim = dims[d];
        WuBuBallTtcCfg cfg;
        wubu_ball_ttc_default_cfg(&cfg, dim);
        cfg.curvature = 0.75 + 0.25 * (double)(d % 3u);
        cfg.curvature_min = cfg.curvature * 0.5;
        cfg.curvature_max = cfg.curvature * 1.5;
        cfg.verifier_beta = 0.7 + 0.1 * (double)d;
        cfg.verifier_gain = 1.0 + 0.25 * (double)d;
        cfg.verifier_bias = 0.0;
        double *candidate = (double *)calloc(dim, sizeof(double));
        double *target = (double *)calloc(dim, sizeof(double));
        double *analytic = (double *)calloc(dim, sizeof(double));
        double *numeric = (double *)calloc(dim, sizeof(double));
        if (!candidate || !target || !analytic || !numeric) {
            free(candidate); free(target); free(analytic); free(numeric);
            return -1;
        }
        int failed = 0;
        double amplitude = 0.35 / sqrt((double)dim);
        for (uint32_t trial = 0u; trial < 12u && !failed; trial++) {
            for (uint32_t axis = 0u; axis < dim; axis++) {
                rng = ttc_mix(rng + (uint64_t)axis + (uint64_t)trial);
                candidate[axis] = amplitude * ttc_unit_signed(rng);
                rng = ttc_mix(rng + (uint64_t)axis * 3u);
                target[axis] = amplitude * ttc_unit_signed(rng);
            }
            double score = wubu_ball_ttc_verifier_score(&cfg, candidate, target);
            double reference = ttc_reference_verifier_score(
                &cfg, candidate, target);
            if (!isfinite(score) || score < 0.0 || !isfinite(reference) ||
                fabs(score - reference) /
                    fmax(1.0, fabs(reference)) > 1e-4 ||
                wubu_ball_ttc_verifier_grad(&cfg, candidate, target, analytic) != 0 ||
                wubu_ball_ttc_verifier_fd_grad(
                    &cfg, candidate, target, cfg.verifier_fd_eps, numeric) != 0) {
                failed = 1;
                break;
            }
            for (uint32_t axis = 0u; axis < dim; axis++) {
                double denominator = fmax(1.0, fabs(analytic[axis]));
                if (fabs(analytic[axis] - numeric[axis]) / denominator > 1e-4) {
                    failed = 1;
                    break;
                }
            }
        }
        candidate[0] = NAN;
        if (wubu_ball_ttc_verifier_score(&cfg, candidate, target) >= 0.0) {
            failed = 1;
        }
        cfg.verifier_gain = DBL_MAX;
        candidate[0] = amplitude * 0.5;
        double saturated = wubu_ball_ttc_verifier_score(&cfg, candidate, target);
        if (!isfinite(saturated) || saturated < 0.0) failed = 1;
        free(candidate); free(target); free(analytic); free(numeric);
        if (failed) return -1;
    }
    return 0;
}

static int ttc_self_test_best_of_n_ties(void)
{
    WuBuBallTtcCfg cfg;
    wubu_ball_ttc_default_cfg(&cfg, 3u);
    double target[3] = {0.20, -0.10, 0.05};
    double candidates[15] = {
        0.10, 0.00, 0.00,
        0.10, 0.00, 0.00,
        0.10, 0.00, 0.00,
        0.10, 0.00, 0.00,
        0.10, 0.00, 0.00
    };
    uint32_t first = 99u;
    double first_reward = -1.0;
    if (wubu_ball_ttc_best_of_n(&cfg, candidates, 5u, target,
                                &first, &first_reward) != 0 ||
        first != 0u || !isfinite(first_reward) || first_reward < 0.0) return -1;
    candidates[3u * 3u + 0u] = 0.19;
    candidates[3u * 3u + 1u] = -0.09;
    candidates[3u * 3u + 2u] = 0.04;
    uint32_t indexed = 99u;
    double reward = -1.0;
    if (wubu_ball_ttc_best_of_n(&cfg, candidates, 5u, target,
                                &indexed, &reward) != 0 ||
        indexed != 3u) return -1;
    double original_gain = cfg.verifier_gain;
    cfg.verifier_gain *= 4.0;
    uint32_t scaled = 99u;
    double scaled_reward = -1.0;
    if (wubu_ball_ttc_best_of_n(&cfg, candidates, 5u, target,
                                &scaled, &scaled_reward) != 0 ||
        scaled != indexed) return -1;
    cfg.verifier_gain = DBL_MAX;
    uint32_t saturated = 99u;
    double saturated_reward = -1.0;
    if (wubu_ball_ttc_best_of_n(&cfg, candidates, 5u, target,
                                &saturated, &saturated_reward) != 0 ||
        !isfinite(saturated_reward)) return -1;
    cfg.verifier_gain = original_gain;
    if (wubu_ball_ttc_best_of_n(&cfg, candidates, 0u, target,
                                &indexed, &reward) == 0) return -1;
    return 0;
}

static int ttc_self_test_boundary_shapes(void)
{
    for (uint32_t dim = 1u; dim <= 9u; dim++) {
        WuBuBallTtcCfg cfg;
        wubu_ball_ttc_default_cfg(&cfg, dim);
        cfg.max_nodes = 128u;
        cfg.max_depth = 3u;
        cfg.max_children = 6u;
        cfg.branching_factor = 3u;
        cfg.rollout_depth = 2u;
        cfg.consensus_max_iters = 32u;
        size_t total = (size_t)5u * dim;
        double *points = (double *)calloc(total, sizeof(double));
        if (!points) return -1;
        for (uint32_t index = 0u; index < 5u; index++) {
            for (uint32_t axis = 0u; axis < dim; axis++) {
                double value = axis == 0u
                    ? 0.04 * (double)(index + 1u)
                    : 0.01 * (double)((int)(index % 3u) - 1);
                points[(size_t)index * dim + axis] = value;
            }
        }
        uint32_t best_index = 99u;
        double best_reward = -1.0;
        if (wubu_ball_ttc_best_of_n(&cfg, points, 0u, points,
                                    &best_index, &best_reward) == 0 ||
            wubu_ball_ttc_best_of_n(&cfg, points, 1u, points,
                                    &best_index, &best_reward) != 0 ||
            best_index != 0u ||
            wubu_ball_ttc_best_of_n(&cfg, points, 5u, points,
                                    &best_index, &best_reward) != 0) {
            free(points);
            return -1;
        }
        uint32_t labels[5] = {0u, 1u, 1u, 2u, 2u};
        double weights[5] = {1.0, 2.0, 3.0, 4.0, 5.0};
        uint32_t label = 99u;
        double share = -1.0;
        if (wubu_ball_ttc_majority_vote(
                labels, weights, 5u, 3u, &label, &share) != 0 ||
            label != 2u || !isfinite(share) || share < 0.0 || share > 1.0) {
            free(points);
            return -1;
        }
        double consensus[16];
        if (wubu_ball_ttc_geodesic_consensus(
                &cfg, points, NULL, 1u, consensus) != 0 ||
            wubu_ball_ttc_geodesic_consensus(
                &cfg, points, NULL, 5u, consensus) != 0) {
            free(points);
            return -1;
        }
        double confidences[5] = {0.9, NAN, 0.2, 0.99, 0.0};
        double agreement = -1.0;
        if (wubu_ball_ttc_consensus_choice(
                &cfg, points, labels, confidences, 5u, consensus,
                &label, &agreement) != 0 ||
            !isfinite(agreement) || agreement < 0.0 || agreement > 1.0) {
            free(points);
            return -1;
        }
        double logits[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
        double masked[5] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY};
        double invalid[5] = {0.0, NAN, 0.0, 0.0, 0.0};
        if (!isfinite(wubu_ball_ttc_entropy(&cfg, logits, 5u)) ||
            wubu_ball_ttc_entropy(&cfg, masked, 5u) != 0.0 ||
            wubu_ball_ttc_entropy(&cfg, invalid, 5u) >= 0.0) {
            free(points);
            return -1;
        }
        cfg.entropy_temperature = 0.0;
        if (!isfinite(wubu_ball_ttc_entropy(&cfg, logits, 5u))) {
            free(points);
            return -1;
        }
        cfg.entropy_temperature = 1.0;
        WuBuBallTtcTree tree;
        if (wubu_ball_ttc_tree_init(&cfg, &tree, NULL) != 0) {
            free(points);
            return -1;
        }
        double *duplicates = (double *)calloc((size_t)2u * dim, sizeof(double));
        if (!duplicates) {
            wubu_ball_ttc_tree_free(&tree);
            free(points);
            return -1;
        }
        duplicates[0] = 0.05;
        for (uint32_t axis = 0u; axis < dim; axis++) {
            duplicates[dim + axis] = duplicates[axis];
        }
        int status = wubu_ball_ttc_expand(
            &cfg, &tree, 0, duplicates, NULL, 2u);
        if (status != 0 || tree.nodes[0].child_count != 1u) {
            free(duplicates);
            wubu_ball_ttc_tree_free(&tree);
            free(points);
            return -1;
        }
        free(duplicates);
        wubu_ball_ttc_tree_free(&tree);
        double *rollout_points = (double *)calloc((size_t)2u * dim, sizeof(double));
        double rollout_rewards[2] = {0.0, 0.0};
        if (!rollout_points) {
            free(points);
            return -1;
        }
        if (wubu_ball_ttc_rollout_batch(
                &cfg, points, 17u, 2u, points,
                rollout_points, rollout_rewards) != 0) {
            free(rollout_points);
            free(points);
            return -1;
        }
        free(rollout_points);
        double refined[16];
        memcpy(refined, points, (size_t)dim * sizeof(double));
        WuBuBallTtcRefineReport refine_report;
        if (wubu_ball_ttc_refine(
                &cfg, points, points, refined, &refine_report) != 0) {
            free(points);
            return -1;
        }
        free(points);
    }
    return 0;
}

static int ttc_reference_frechet_mean(const WuBuBallTtcCfg *cfg,
                                      const double *points,
                                      const double *weights, uint32_t count,
                                      double *out)
{
    size_t dim = (size_t)cfg->dim;
    double *workspace = (double *)calloc(dim * 4u, sizeof(double));
    if (!workspace) return -1;
    double *tangent = workspace;
    double *shifted = workspace + dim;
    double *step = workspace + 2u * dim;
    double *candidate = workspace + 3u * dim;
    memset(out, 0, dim * sizeof(double));
    int status = 0;
    for (uint32_t iteration = 0u; iteration < 512u && status == 0; iteration++) {
        memset(tangent, 0, dim * sizeof(double));
        double total = 0.0;
        for (uint32_t index = 0u; index < count; index++) {
            const double *point = points + (size_t)index * dim;
            for (size_t axis = 0u; axis < dim; axis++) shifted[axis] = -out[axis];
            status = wubu_ball_ttc_mobius_add(cfg, shifted, point, candidate);
            if (status != 0) break;
            status = wubu_ball_ttc_log0(cfg, candidate, step);
            if (status != 0) break;
            double weight = weights ? weights[index] : 1.0;
            for (size_t axis = 0u; axis < dim; axis++) {
                tangent[axis] += weight * step[axis];
            }
            total += weight;
        }
        if (status != 0 || !(total > 0.0)) {
            if (status == 0) status = -1;
            break;
        }
        double norm2 = 0.0;
        for (size_t axis = 0u; axis < dim; axis++) {
            tangent[axis] /= total;
            norm2 += tangent[axis] * tangent[axis];
        }
        if (sqrt(norm2) <= 1e-13) break;
        for (size_t axis = 0u; axis < dim; axis++) tangent[axis] *= 0.35;
        status = wubu_ball_ttc_exp0(cfg, tangent, step);
        if (status == 0) {
            status = wubu_ball_ttc_mobius_add(cfg, out, step, candidate);
        }
        if (status == 0) memcpy(out, candidate, dim * sizeof(double));
    }
    free(workspace);
    return status;
}

static int ttc_self_test_consensus_oracles(void)
{
    WuBuBallTtcCfg cfg;
    wubu_ball_ttc_default_cfg(&cfg, 3u);
    cfg.consensus_max_iters = 128u;
    cfg.consensus_tolerance = 1e-12;
    cfg.consensus_geo_weight = 0.0;

    uint32_t labels[3] = {UINT32_MAX - 1u, 2u, 8u};
    double weights[3] = {1.0, 1.0, 1.0};
    uint32_t winner = 99u;
    double share = -1.0;
    if (wubu_ball_ttc_majority_vote(
            labels, weights, 3u, UINT32_MAX, &winner, &share) != 0 ||
        winner != 2u || !isfinite(share) || fabs(share - 1.0 / 3.0) > 1e-12) {
        return -1;
    }
    labels[0] = 5u;
    if (wubu_ball_ttc_majority_vote(
            labels, weights, 3u, 5u, &winner, &share) == 0) return -1;
    double bad_weights[3] = {1.0, -0.5, 2.0};
    if (wubu_ball_ttc_majority_vote(
            labels, bad_weights, 3u, 6u, &winner, &share) == 0) return -1;
    bad_weights[1] = NAN;
    if (wubu_ball_ttc_majority_vote(
            labels, bad_weights, 3u, 6u, &winner, &share) == 0) return -1;
    double zero_weights[3] = {0.0, 0.0, 0.0};
    if (wubu_ball_ttc_majority_vote(
            labels, zero_weights, 3u, 6u, &winner, &share) == 0) return -1;

    uint64_t rng = 0x0F1E2D3C4B5A6978ULL;
    for (uint32_t trial = 0u; trial < 4u; trial++) {
        double points[15];
        double trial_weights[5] = {1.0, 1.5, 0.75, 2.0, 0.5};
        for (uint32_t index = 0u; index < 5u; index++) {
            for (uint32_t axis = 0u; axis < 3u; axis++) {
                rng = ttc_mix(rng + (uint64_t)index * 17u + axis);
                points[(size_t)index * 3u + axis] =
                    0.22 * ttc_unit_signed(rng);
            }
        }
        double consensus[3];
        double reference[3];
        if (wubu_ball_ttc_geodesic_consensus(
                &cfg, points, trial_weights, 5u, consensus) != 0 ||
            ttc_reference_frechet_mean(
                &cfg, points, trial_weights, 5u, reference) != 0) {
            return -1;
        }
        for (uint32_t axis = 0u; axis < 3u; axis++) {
            if (fabs(consensus[axis] - reference[axis]) > 1e-4) return -1;
        }
    }

    cfg.consensus_geo_weight = 0.5;
    int correct = 0;
    double entropy_sum = 0.0;
    for (uint32_t probe = 0u; probe < 24u; probe++) {
        uint32_t true_label = probe % 6u;
        double target[3];
        for (uint32_t axis = 0u; axis < 3u; axis++) {
            rng = ttc_mix(rng + (uint64_t)probe * 31u + axis);
            target[axis] = 0.04 * ttc_unit_signed(rng);
        }
        target[0] += 0.02 * (double)true_label;
        double points[24];
        uint32_t probe_labels[8];
        double confidences[8];
        for (uint32_t rollout = 0u; rollout < 8u; rollout++) {
            for (uint32_t axis = 0u; axis < 3u; axis++) {
                rng = ttc_mix(rng + (uint64_t)rollout * 7u + axis);
                points[(size_t)rollout * 3u + axis] =
                    target[axis] + 0.01 * ttc_unit_signed(rng);
            }
            if (rollout < 2u) {
                probe_labels[rollout] = true_label;
                confidences[rollout] = 0.9;
            } else if (rollout < 4u) {
                probe_labels[rollout] = (true_label + 1u) % 6u;
                confidences[rollout] = 0.3;
            } else {
                probe_labels[rollout] = (true_label + 2u +
                    (rollout - 4u)) % 6u;
                confidences[rollout] = 0.3;
            }
        }
        double consensus[3];
        uint32_t chosen = 99u;
        double agreement = -1.0;
        if (wubu_ball_ttc_consensus_choice(
                &cfg, points, probe_labels, confidences, 8u,
                consensus, &chosen, &agreement) != 0 ||
            !isfinite(agreement) || agreement < 0.0 || agreement > 1.0) {
            return -1;
        }
        if (chosen == true_label) correct++;
        uint32_t counts[6] = {0u, 0u, 0u, 0u, 0u, 0u};
        for (uint32_t rollout = 0u; rollout < 8u; rollout++) {
            counts[probe_labels[rollout]]++;
        }
        double logits[6];
        for (uint32_t label = 0u; label < 6u; label++) {
            logits[label] = (double)counts[label];
        }
        double entropy = wubu_ball_ttc_entropy(&cfg, logits, 6u);
        if (!(entropy >= 0.0)) return -1;
        entropy_sum += entropy;
    }
    if (correct * 100 < 60 * 24) return -1;
    if (entropy_sum / 24.0 < 1.5) return -1;

    double tie_points[6] = {0.05, 0.0, 0.0, 0.05, 0.0, 0.0};
    uint32_t tie_labels[2] = {3u, 1u};
    double tie_confidences[2] = {0.8, 0.8};
    double tie_consensus[3];
    uint32_t tie_winner = 99u;
    double tie_agreement = -1.0;
    if (wubu_ball_ttc_consensus_choice(
            &cfg, tie_points, tie_labels, tie_confidences, 2u,
            tie_consensus, &tie_winner, &tie_agreement) != 0 ||
        tie_winner != 1u || !isfinite(tie_agreement)) return -1;
    return 0;
}

static int ttc_self_test_mcts_oracles(void)
{
    WuBuBallTtcCfg cfg;
    wubu_ball_ttc_default_cfg(&cfg, 3u);
    cfg.max_nodes = 64u;
    cfg.max_depth = 3u;
    cfg.max_children = 6u;
    cfg.branching_factor = 4u;
    cfg.ucb_exploration = 1.1;
    cfg.ucb_geometry_gain = 0.07;
    cfg.prior_weight = 0.09;

    WuBuBallTtcTree tree;
    if (wubu_ball_ttc_tree_init(&cfg, &tree, NULL) != 0) return -1;
    double tangents[12] = {
        0.08, 0.0, 0.0,
        0.08, 0.0, 0.0,
        -0.05, 0.02, 0.0,
        -0.05, 0.02, 0.0
    };
    if (wubu_ball_ttc_expand(&cfg, &tree, 0, tangents, NULL, 4u) != 0 ||
        tree.nodes[0].child_count != 2u) {
        wubu_ball_ttc_tree_free(&tree);
        return -1;
    }
    uint32_t before = tree.count;
    if (wubu_ball_ttc_expand(&cfg, &tree, 0, tangents, NULL, 4u) != 0) {
        wubu_ball_ttc_tree_free(&tree);
        return -1;
    }
    if (tree.count != before) {
        wubu_ball_ttc_tree_free(&tree);
        return -1;
    }
    wubu_ball_ttc_tree_free(&tree);

    for (uint32_t seed_index = 0u; seed_index < 4u; seed_index++) {
        cfg.seed = 13u + seed_index;
        if (wubu_ball_ttc_tree_init(&cfg, &tree, NULL) != 0) return -1;
        double ucb_tangents[6] = {0.08, 0.0, 0.0, -0.05, 0.02, 0.0};
        if (wubu_ball_ttc_expand(
                &cfg, &tree, 0, ucb_tangents, NULL, 2u) != 0) {
            wubu_ball_ttc_tree_free(&tree);
            return -1;
        }
        int32_t first = tree.nodes[0].first_child;
        int32_t second = tree.nodes[first].next_sibling;
        double first_reward = 0.35 + 0.05 * (double)seed_index;
        double second_reward = 0.65 - 0.02 * (double)seed_index;
        if (wubu_ball_ttc_backpropagate(&cfg, &tree, first, first_reward) != 0 ||
            wubu_ball_ttc_backpropagate(&cfg, &tree, second, second_reward) != 0 ||
            wubu_ball_ttc_backpropagate(&cfg, &tree, first, 0.5) != 0) {
            wubu_ball_ttc_tree_free(&tree);
            return -1;
        }
        for (int32_t child = first; child >= 0;
             child = tree.nodes[child].next_sibling) {
            const WuBuBallTtcNode *parent_node = &tree.nodes[0];
            const WuBuBallTtcNode *child_node = &tree.nodes[child];
            double exploitation = child_node->value_sum /
                                  (double)child_node->visits;
            double coefficient = cfg.ucb_exploration;
            if (parent_node->visits > 1u) {
                coefficient *= 1.0 + cfg.ucb_geometry_gain *
                    log1p((double)(parent_node->visits - 1u));
            }
            double exploration = coefficient *
                sqrt(log((double)parent_node->visits + 1.0) /
                     ((double)child_node->visits + cfg.eps));
            double geometry = cfg.ucb_geometry_gain *
                wubu_ball_ttc_geodesic_distance(
                    &cfg, wubu_ball_ttc_node_point(&tree, 0),
                    wubu_ball_ttc_node_point(&tree, child)) /
                (1.0 + (double)child_node->depth);
            double expected = exploitation + exploration + geometry +
                              cfg.prior_weight * child_node->prior;
            double actual = wubu_ball_ttc_ucb1_score(&cfg, &tree, 0, child);
            if (!isfinite(actual) || fabs(actual - expected) > 1e-12) {
                wubu_ball_ttc_tree_free(&tree);
                return -1;
            }
        }
        wubu_ball_ttc_tree_free(&tree);
    }

    cfg.eps = 1e-4;
    double target[3] = {0.18, -0.12, 0.07};
    for (uint32_t seed_index = 0u; seed_index < 3u; seed_index++) {
        cfg.seed = 101u + seed_index;
        if (wubu_ball_ttc_tree_init(&cfg, &tree, NULL) != 0) return -1;
        WuBuBallTtcSearchReport report;
        if (wubu_ball_ttc_search(&cfg, &tree, 32u, target, &report) != 0) {
            wubu_ball_ttc_tree_free(&tree);
            return -1;
        }
        for (uint32_t left = 0u; left < tree.count; left++) {
            const double *left_point = wubu_ball_ttc_node_point(&tree, left);
            double radius = sqrt(cfg.curvature) *
                            ttc_norm(left_point, cfg.dim);
            if (radius > cfg.max_norm_ratio + 1e-12) {
                wubu_ball_ttc_tree_free(&tree);
                return -1;
            }
            for (uint32_t right = left + 1u; right < tree.count; right++) {
                const double *right_point = wubu_ball_ttc_node_point(
                    &tree, right);
                if (ttc_point_quantized_equal(
                        &cfg, left_point, right_point)) {
                    wubu_ball_ttc_tree_free(&tree);
                    return -1;
                }
            }
        }
        if (report.simulations != 32u || report.expansions == 0u) {
            wubu_ball_ttc_tree_free(&tree);
            return -1;
        }
        wubu_ball_ttc_tree_free(&tree);
    }
    return 0;
}

static int ttc_self_test_rollout_and_refine_oracles(void)
{
    WuBuBallTtcCfg cfg;
    wubu_ball_ttc_default_cfg(&cfg, 4u);
    cfg.rollout_depth = 3u;
    cfg.branching_factor = 2u;
    cfg.max_children = 4u;
    cfg.refine_max_iters = 64u;

    double start[4] = {0.02, -0.01, 0.03, 0.0};
    double target[4] = {0.14, -0.09, 0.06, 0.02};
    double points_a[32];
    double rewards_a[8];
    double points_b[32];
    double rewards_b[8];
    double points_c[16];
    double rewards_c[4];
    if (wubu_ball_ttc_rollout_batch(
            &cfg, start, 23u, 8u, target, points_a, rewards_a) != 0 ||
        wubu_ball_ttc_rollout_batch(
            &cfg, start, 23u, 8u, target, points_b, rewards_b) != 0) {
        return -1;
    }
    if (memcmp(points_a, points_b, sizeof(points_a)) != 0 ||
        memcmp(rewards_a, rewards_b, sizeof(rewards_a)) != 0) return -1;
    if (wubu_ball_ttc_rollout_batch(
            &cfg, start, 23u, 4u, target, points_c, rewards_c) != 0) {
        return -1;
    }
    if (memcmp(points_a, points_c, sizeof(points_c)) != 0 ||
        memcmp(rewards_a, rewards_c, sizeof(rewards_c)) != 0) return -1;

    double reference[4];
    double reference_next[4];
    double reference_tangent[4] = {0.0};
    uint64_t group_seed = 23u;
    memcpy(reference, start, sizeof(reference));
    wubu_ball_ttc_seed_child(&cfg, group_seed, 0u, 0u, reference_tangent);
    if (wubu_ball_ttc_geodesic_step(
            &cfg, reference, reference_tangent, reference_next) != 0) {
        return -1;
    }
    memcpy(reference, reference_next, sizeof(reference));
    uint64_t rollout_seed = 23u;
    wubu_ball_ttc_seed_child(&cfg, rollout_seed, 1u, 1u, reference_tangent);
    if (wubu_ball_ttc_geodesic_step(
            &cfg, reference, reference_tangent, reference_next) != 0) {
        return -1;
    }
    memcpy(reference, reference_next, sizeof(reference));
    wubu_ball_ttc_seed_child(&cfg, rollout_seed, 2u, 2u, reference_tangent);
    if (wubu_ball_ttc_geodesic_step(
            &cfg, reference, reference_tangent, reference_next) != 0) {
        return -1;
    }
    memcpy(reference, reference_next, sizeof(reference));
    for (uint32_t axis = 0u; axis < 4u; axis++) {
        if (fabs(points_a[axis] - reference[axis]) > 1e-12) return -1;
    }

    if (wubu_ball_ttc_rollout_batch(
            &cfg, start, 23u, 0u, target, points_c, rewards_c) == 0) return -1;
    double nan_start[4] = {NAN, 0.0, 0.0, 0.0};
    if (wubu_ball_ttc_rollout_batch(
            &cfg, nan_start, 23u, 4u, target, points_c, rewards_c) == 0) {
        return -1;
    }

    for (uint32_t trial = 0u; trial < 4u; trial++) {
        double trial_start[4];
        double trial_target[4];
        for (uint32_t axis = 0u; axis < 4u; axis++) {
            uint64_t bits = ttc_mix(0x1234u + (uint64_t)trial * 29u + axis);
            trial_start[axis] = 0.06 * ttc_unit_signed(bits);
            bits = ttc_mix(0x9876u + (uint64_t)trial * 41u + axis);
            trial_target[axis] = 0.18 * ttc_unit_signed(bits);
        }
        double point[4];
        memcpy(point, trial_start, sizeof(point));
        double initial_distance = wubu_ball_ttc_geodesic_distance(
            &cfg, trial_start, trial_target);
        WuBuBallTtcRefineReport report;
        if (wubu_ball_ttc_refine(
                &cfg, trial_start, trial_target, point, &report) != 0 ||
            report.final_score < report.initial_score ||
            report.final_distance > initial_distance + 1e-12) {
            return -1;
        }
    }

    WuBuBallTtcTree tree;
    if (wubu_ball_ttc_tree_init(&cfg, &tree, NULL) != 0) return -1;
    double branch_tangents[8] = {
        0.07, 0.0, 0.0, 0.0,
        -0.04, 0.03, 0.0, 0.0
    };
    if (wubu_ball_ttc_expand(&cfg, &tree, 0, branch_tangents, NULL, 2u) != 0) {
        wubu_ball_ttc_tree_free(&tree);
        return -1;
    }
    int32_t first = tree.nodes[0].first_child;
    int32_t second = tree.nodes[first].next_sibling;
    if (wubu_ball_ttc_backpropagate(&cfg, &tree, first, 0.4) != 0 ||
        wubu_ball_ttc_backpropagate(&cfg, &tree, second, 0.7) != 0) {
        wubu_ball_ttc_tree_free(&tree);
        return -1;
    }
    if (wubu_ball_ttc_prune_branch(&cfg, &tree, first) != 1 ||
        tree.nodes[0].visits != 1u) {
        wubu_ball_ttc_tree_free(&tree);
        return -1;
    }
    wubu_ball_ttc_tree_free(&tree);
    return 0;
}

static int ttc_self_test_best_of_n_oracles(void)
{
    WuBuBallTtcCfg cfg;
    wubu_ball_ttc_default_cfg(&cfg, 3u);
    double target[3] = {0.24, -0.14, 0.07};
    double candidates[24] = {
        -0.22, 0.20, -0.12,
        0.16, -0.10, 0.04,
        0.23, -0.13, 0.065,
        -0.05, 0.1, -0.1,
        0.1, 0.05, -0.05,
        0.0, 0.0, 0.0,
        0.05, -0.05, 0.05,
        -0.15, -0.15, 0.15
    };
    uint32_t best_index = 99u;
    double best_reward = -1.0;
    if (wubu_ball_ttc_best_of_n(
            &cfg, candidates, 8u, target, &best_index, &best_reward) != 0 ||
        best_index != 2u) return -1;
    double greedy_reward = wubu_ball_ttc_verifier_score(
        &cfg, candidates, target);
    if (!(best_reward >= greedy_reward * 1.05)) return -1;

    const double scales[4] = {0.25, 1.0, 4.0, 16.0};
    const double biases[3] = {-10.0, 0.0, 10.0};
    for (size_t s = 0u; s < 4u; s++) {
        for (size_t b = 0u; b < 3u; b++) {
            WuBuBallTtcCfg scaled = cfg;
            scaled.verifier_gain = cfg.verifier_gain * scales[s];
            scaled.verifier_bias = biases[b];
            uint32_t idx = 99u;
            double reward = -1.0;
            if (wubu_ball_ttc_best_of_n(
                    &scaled, candidates, 8u, target, &idx, &reward) != 0 ||
                idx != 2u || !isfinite(reward)) return -1;
        }
    }

    double candidates_batch[96];
    for (uint32_t index = 0u; index < 32u; index++) {
        for (uint32_t axis = 0u; axis < 3u; axis++) {
            uint64_t bits = ttc_mix(
                0x55AAu + (uint64_t)index * 13u + axis);
            candidates_batch[(size_t)index * 3u + axis] =
                0.12 * ttc_unit_signed(bits);
        }
    }
    double batch_grad[3];
    double batch_grad_repeat[3];
    double serial_grad[3] = {0.0, 0.0, 0.0};
    if (ttc_verifier_grad_batch(
            &cfg, candidates_batch, target, 32u, batch_grad) != 0 ||
        ttc_verifier_grad_batch(
            &cfg, candidates_batch, target, 32u, batch_grad_repeat) != 0) {
        return -1;
    }
    for (uint32_t index = 0u; index < 32u; index++) {
        double one_grad[3];
        if (wubu_ball_ttc_verifier_grad(
                &cfg, candidates_batch + (size_t)index * 3u,
                target, one_grad) != 0) return -1;
        for (uint32_t axis = 0u; axis < 3u; axis++) {
            serial_grad[axis] += one_grad[axis];
        }
    }
    for (uint32_t axis = 0u; axis < 3u; axis++) {
        if (!isfinite(batch_grad[axis]) ||
            fabs(batch_grad[axis] - serial_grad[axis]) > 1e-12 ||
            fabs(batch_grad[axis] - batch_grad_repeat[axis]) > 1e-12) {
            return -1;
        }
    }
    return 0;
}

static int ttc_self_test_fuzz_corpus(void)
{
    uint64_t rng = 0xDEADBEEFCAFEBABEULL;
    for (uint32_t trial = 0u; trial < 32u; trial++) {
        WuBuBallTtcCfg cfg;
        wubu_ball_ttc_default_cfg(&cfg, 3u);
        rng = ttc_mix(rng + (uint64_t)trial);
        cfg.curvature = 0.25 + 1.75 *
            ((double)(rng & 0xFFFFu) / 65536.0);
        cfg.curvature_min = cfg.curvature * 0.5;
        cfg.curvature_max = cfg.curvature * 1.5;
        cfg.eps = (trial % 3u == 0u) ? 1e-12 :
                  (trial % 3u == 1u) ? 1e-6 : 1.0;
        cfg.max_nodes = 12u + (trial % 8u);
        cfg.max_depth = 2u + (trial % 3u);
        cfg.max_children = 4u;
        cfg.branching_factor = 2u;
        cfg.rollout_depth = 2u;
        cfg.refine_max_iters = 8u;
        cfg.consensus_max_iters = 16u;

        double points[12];
        for (uint32_t index = 0u; index < 12u; index++) {
            rng = ttc_mix(rng + (uint64_t)index * 7u);
            double value = 0.12 * ttc_unit_signed(rng);
            if (trial % 7u == 0u && index == 3u) value = NAN;
            if (trial % 11u == 0u && index == 5u) value = INFINITY;
            points[index] = value;
        }
        uint32_t labels[4] = {0u, 1u, 2u, 0u};
        double weights[4] = {1.0, 0.5, 2.0, 0.25};
        if (trial % 5u == 0u) weights[1] = NAN;
        if (trial % 9u == 0u) labels[2] = 99u;
        uint32_t winner = 99u;
        double share = -1.0;
        (void)wubu_ball_ttc_majority_vote(
            labels, weights, 4u, 8u, &winner, &share);
        double consensus[3];
        double confidences[4] = {0.9, 0.4, 0.2, 0.7};
        uint32_t chosen = 99u;
        double agreement = -1.0;
        (void)wubu_ball_ttc_geodesic_consensus(
            &cfg, points, weights, 4u, consensus);
        (void)wubu_ball_ttc_consensus_choice(
            &cfg, points, labels, confidences, 4u,
            consensus, &chosen, &agreement);

        WuBuBallTtcTree tree;
        if (wubu_ball_ttc_tree_init(&cfg, &tree, NULL) == 0) {
            double tangents[6] = {0.05, 0.01, 0.0, -0.03, 0.02, 0.0};
            if (trial % 4u == 0u) tangents[3] = NAN;
            (void)wubu_ball_ttc_expand(
                &cfg, &tree, 0, tangents, NULL, 2u);
            (void)wubu_ball_ttc_ucb1_score(&cfg, &tree, 0, 1);
            WuBuBallTtcSearchReport report;
            (void)wubu_ball_ttc_search(
                &cfg, &tree, 4u, points, &report);
            (void)wubu_ball_ttc_prune_branch(&cfg, &tree, 0);
            wubu_ball_ttc_tree_free(&tree);
        }
        double rollout_points[12];
        double rollout_rewards[4];
        (void)wubu_ball_ttc_rollout_batch(
            &cfg, points, 3u + trial, 4u, points,
            rollout_points, rollout_rewards);
        double refine_point[3] = {points[0], points[1], points[2]};
        double refine_target[3] = {points[3], points[4], points[5]};
        WuBuBallTtcRefineReport refine_report;
        (void)wubu_ball_ttc_refine(
            &cfg, refine_point, refine_target,
            refine_point, &refine_report);
        uint32_t best_index = 99u;
        double best_reward = -1.0;
        (void)wubu_ball_ttc_best_of_n(
            &cfg, points, 4u, points, &best_index, &best_reward);
    }
    return 0;
}

static int ttc_self_test_reward_distribution_fuzz(void)
{
    const uint32_t dims[6] = {1u, 2u, 3u, 5u, 7u, 8u};
    uint64_t rng = 0x243F6A8885A308D3ULL;
    for (uint32_t trial = 0u; trial < 10000u; trial++) {
        uint32_t dim = dims[trial % 6u];
        uint32_t count = 1u + (trial % 8u);
        WuBuBallTtcCfg cfg;
        wubu_ball_ttc_default_cfg(&cfg, dim);
        rng = ttc_mix(rng + (uint64_t)trial * 3u);
        cfg.curvature = 0.25 + 3.75 *
            ((double)(rng & 0xFFFFu) / 65536.0);
        cfg.curvature_min = cfg.curvature * 0.5;
        cfg.curvature_max = cfg.curvature * 1.5;
        cfg.verifier_gain = pow(10.0, 3.0 * ttc_unit_signed(
            ttc_mix(rng + 11u)));
        cfg.verifier_beta = 0.25 + 4.0 *
            ((double)((rng >> 17) & 0xFFFFu) / 65536.0);
        cfg.verifier_bias = 25.0 * ttc_unit_signed(ttc_mix(rng + 23u));

        double target[8] = {0.0};
        double candidates[8u * 8u];
        for (uint32_t axis = 0u; axis < dim; axis++) {
            target[axis] = 0.06 * ttc_unit_signed(ttc_mix(rng + axis));
        }
        for (uint32_t index = 0u; index < count; index++) {
            for (uint32_t axis = 0u; axis < dim; axis++) {
                if ((trial % 10u == 0u) && index > 0u) {
                    candidates[(size_t)index * dim + axis] =
                        candidates[axis];
                    continue;
                }
                candidates[(size_t)index * dim + axis] = 0.06 *
                    ttc_unit_signed(ttc_mix(
                        rng + (uint64_t)index * 23u + axis));
            }
        }
        uint32_t chosen = 99u;
        double reward = NAN;
        if (wubu_ball_ttc_best_of_n(
                &cfg, candidates, count, target, &chosen, &reward) != 0 ||
            chosen >= count || !isfinite(reward)) {
            return -1;
        }
        if (trial % 10u == 0u && chosen != 0u) return -1;
        uint32_t confirm = 99u;
        double confirm_reward = NAN;
        if (wubu_ball_ttc_best_of_n(
                &cfg, candidates, count, target,
                &confirm, &confirm_reward) != 0 ||
            confirm != chosen ||
            confirm_reward != reward) {
            return -1;
        }
        if (count > 1u && trial % 7u == 0u) {
            WuBuBallTtcCfg scaled = cfg;
            scaled.verifier_gain *= 16.0;
            scaled.verifier_bias += 7.5;
            uint32_t scaled_choice = 99u;
            double scaled_reward = NAN;
            if (wubu_ball_ttc_best_of_n(
                    &scaled, candidates, count, target,
                    &scaled_choice, &scaled_reward) != 0 ||
                scaled_choice != chosen || !isfinite(scaled_reward)) {
                return -1;
            }
        }
        double gradient[8] = {0.0};
        if (wubu_ball_ttc_verifier_grad(
                &cfg, candidates, target, gradient) != 0 ||
            !ttc_finite(gradient, dim)) {
            return -1;
        }
    }
    return 0;
}

static int ttc_self_test_boundary_length_sweep(void)
{
    uint64_t rng = 0x13198A2E03707344ULL;
    for (uint32_t shape = 0u; shape < 1000u; shape++) {
        uint32_t dim = 1u + (shape % 37u);
        uint32_t count = 1u + (shape % 9u);
        WuBuBallTtcCfg cfg;
        wubu_ball_ttc_default_cfg(&cfg, dim);
        cfg.max_nodes = 8u;
        cfg.max_depth = 2u;
        cfg.max_children = 4u;
        cfg.branching_factor = 4u;
        cfg.rollout_depth = 2u;
        double target[64] = {0.0};
        double candidates[64u * 9u];
        for (uint32_t axis = 0u; axis < dim; axis++) {
            rng = ttc_mix(rng + (uint64_t)shape * 5u + axis);
            target[axis] = 0.05 * ttc_unit_signed(rng);
        }
        for (uint32_t index = 0u; index < count; index++) {
            for (uint32_t axis = 0u; axis < dim; axis++) {
                rng = ttc_mix(rng + (uint64_t)index * 13u + axis);
                candidates[(size_t)index * dim + axis] =
                    (axis == 0u)
                        ? 0.04 * (double)(index + 1u)
                        : 0.02 * ttc_unit_signed(rng);
            }
        }
        uint32_t chosen = 99u;
        double reward = NAN;
        if (wubu_ball_ttc_best_of_n(
                &cfg, candidates, 0u, target, &chosen, &reward) != -1) {
            return -1;
        }
        if (wubu_ball_ttc_best_of_n(
                &cfg, candidates, 1u, target, &chosen, &reward) != 0 ||
            chosen != 0u || !isfinite(reward)) {
            return -1;
        }
        if (wubu_ball_ttc_best_of_n(
                &cfg, candidates, count, target, &chosen, &reward) != 0 ||
            chosen >= count || !isfinite(reward)) {
            return -1;
        }
        double score = wubu_ball_ttc_verifier_score(
            &cfg, candidates, target);
        double reference = ttc_reference_verifier_score(
            &cfg, candidates, target);
        if (!isfinite(score) || !isfinite(reference) ||
            fabs(score - reference) / fmax(1.0, fabs(reference)) > 1e-4) {
            return -1;
        }
        double gradient[64] = {0.0};
        if (wubu_ball_ttc_verifier_grad(
                &cfg, candidates, target, gradient) != 0 ||
            !ttc_finite(gradient, dim)) {
            return -1;
        }
        uint32_t labels[9];
        double weights[9];
        for (uint32_t index = 0u; index < count; index++) {
            labels[index] = index % 3u;
            weights[index] = 1.0 + 0.1 * (double)index;
        }
        uint32_t winner = 99u;
        double share = NAN;
        if (wubu_ball_ttc_majority_vote(
                labels, weights, count, 3u, &winner, &share) != 0 ||
            winner >= 3u || !isfinite(share) ||
            share < 0.0 || share > 1.0) {
            return -1;
        }
        if (shape % 100u == 0u) {
            WuBuBallTtcCfg tree_cfg = cfg;
            tree_cfg.max_nodes = 4u;
            tree_cfg.max_children = 2u;
            tree_cfg.branching_factor = 2u;
            WuBuBallTtcTree tree;
            if (wubu_ball_ttc_tree_init(&tree_cfg, &tree, target) != 0) {
                return -1;
            }
            double tangents[64u * 3u];
            for (uint32_t index = 0u; index < 3u; index++) {
                for (uint32_t axis = 0u; axis < dim; axis++) {
                    tangents[(size_t)index * dim + axis] =
                        (axis == 0u) ? 0.02 * (double)(index + 1u) : 0.0;
                }
            }
            int expand_status = wubu_ball_ttc_expand(
                &tree_cfg, &tree, 0, tangents, NULL, 3u);
            if (expand_status == 0 || tree.count > tree.capacity) {
                wubu_ball_ttc_tree_free(&tree);
                return -1;
            }
            wubu_ball_ttc_tree_free(&tree);
        }
    }
    return 0;
}

static int ttc_reference_majority(const uint32_t *labels,
                                  const double *weights, uint32_t count,
                                  uint32_t num_labels, uint32_t *label_out,
                                  double *share_out)
{
    if (!labels || !weights || !label_out || count == 0u || num_labels == 0u) {
        return -1;
    }
    double total = 0.0;
    for (uint32_t index = 0u; index < count; index++) {
        if (labels[index] >= num_labels) return -1;
        if (!isfinite(weights[index]) || weights[index] < 0.0) return -1;
        total += weights[index];
    }
    if (!(total > 0.0)) return -1;
    double *sums = (double *)calloc(num_labels, sizeof(double));
    if (!sums) return -1;
    for (uint32_t index = 0u; index < count; index++) {
        sums[labels[index]] += weights[index];
    }
    uint32_t winner = 0u;
    double best = sums[0];
    for (uint32_t label = 1u; label < num_labels; label++) {
        if (sums[label] > best) {
            best = sums[label];
            winner = label;
        }
    }
    *label_out = winner;
    if (share_out) *share_out = best / total;
    free(sums);
    return 0;
}

static int ttc_self_test_consensus_reference(void)
{
    WuBuBallTtcCfg cfg;
    wubu_ball_ttc_default_cfg(&cfg, 3u);
    cfg.consensus_max_iters = 128u;
    cfg.consensus_tolerance = 1e-12;
    cfg.consensus_geo_weight = 0.0;

    const double weight_choices[4] = {1.0, 2.0, 4.0, 8.0};
    uint64_t rng = 0x51ED270B7A1C3D4FULL;
    uint32_t labels[8];
    double weights[8];
    for (uint32_t trial = 0u; trial < 64u; trial++) {
        rng = ttc_mix(rng + (uint64_t)trial * 3u);
        uint32_t count = 1u + (trial % 8u);
        uint32_t num_labels = 2u + (trial % 5u);
        for (uint32_t index = 0u; index < count; index++) {
            rng = ttc_mix(rng + (uint64_t)index * 17u + trial);
            labels[index] = (uint32_t)(rng % (uint64_t)num_labels);
            rng = ttc_mix(rng + (uint64_t)index * 29u + trial);
            weights[index] = weight_choices[rng % 4u];
        }
        if (trial % 5u == 0u && count >= 2u) {
            labels[1] = labels[0];
            weights[1] = weights[0];
        }
        uint32_t actual = 999u;
        uint32_t expected = 999u;
        double actual_share = -1.0;
        double expected_share = -1.0;
        if (wubu_ball_ttc_majority_vote(
                labels, weights, count, num_labels,
                &actual, &actual_share) != 0 ||
            ttc_reference_majority(
                labels, weights, count, num_labels,
                &expected, &expected_share) != 0 ||
            actual != expected ||
            fabs(actual_share - expected_share) > 1e-12) {
            return -1;
        }
        uint32_t repeat = 999u;
        if (wubu_ball_ttc_majority_vote(
                labels, weights, count, num_labels, &repeat, NULL) != 0 ||
            repeat != actual) {
            return -1;
        }
    }

    uint32_t tie_labels[4] = {2u, 1u, 3u, 0u};
    double tie_weights[4] = {2.0, 2.0, 2.0, 2.0};
    uint32_t tied = 999u;
    if (wubu_ball_ttc_majority_vote(
            tie_labels, tie_weights, 4u, 4u, &tied, NULL) != 0 ||
        tied != 0u) {
        return -1;
    }

    double points[4u * 3u] = {
        0.02, -0.01, 0.0,
        0.05, 0.02, 0.01,
        -0.03, 0.04, -0.02,
        0.01, 0.01, 0.03
    };
    uint32_t pooled_labels[4] = {0u, 0u, 1u, 1u};
    double equal_confidences[4] = {0.5, 0.5, 0.5, 0.5};
    double consensus[3];
    double reference[3];
    uint32_t chosen = 999u;
    double agreement = -1.0;
    if (wubu_ball_ttc_consensus_choice(
            &cfg, points, pooled_labels, equal_confidences, 4u,
            consensus, &chosen, &agreement) != 0 ||
        ttc_reference_frechet_mean(
            &cfg, points, NULL, 4u, reference) != 0) {
        return -1;
    }
    for (uint32_t axis = 0u; axis < 3u; axis++) {
        if (fabs(consensus[axis] - reference[axis]) > 1e-4) return -1;
    }
    uint32_t expected_pooled = 999u;
    if (ttc_reference_majority(
            pooled_labels, equal_confidences, 4u, 2u,
            &expected_pooled, NULL) != 0 ||
        chosen != expected_pooled) {
        return -1;
    }

    double low_points[5u * 3u] = {0.0};
    uint32_t weighted_labels[5] = {0u, 0u, 0u, 1u, 1u};
    double low_confidences[5] = {0.05, 0.05, 0.05, 0.99, 0.99};
    double equal_confidence[5] = {0.5, 0.5, 0.5, 0.5, 0.5};
    uint32_t dominated = 999u;
    uint32_t weighted = 999u;
    if (wubu_ball_ttc_consensus_choice(
            &cfg, low_points, weighted_labels, equal_confidence, 5u,
            consensus, &dominated, &agreement) != 0 ||
        wubu_ball_ttc_consensus_choice(
            &cfg, low_points, weighted_labels, low_confidences, 5u,
            consensus, &weighted, &agreement) != 0) {
        return -1;
    }
    if (dominated != 0u || weighted != 1u) return -1;

    WuBuBallTtcCfg diversity_cfg = cfg;
    diversity_cfg.consensus_geo_weight = 0.8;
    double spread_points[4u * 3u] = {
        -0.10, 0.0, 0.0,
        -0.10, 0.0, 0.0,
        -0.10, 0.0, 0.0,
        0.20, 0.0, 0.0
    };
    double diversity_consensus[3];
    if (wubu_ball_ttc_geodesic_consensus(
            &cfg, spread_points, NULL, 4u, consensus) != 0 ||
        wubu_ball_ttc_geodesic_consensus(
            &diversity_cfg, spread_points, NULL, 4u,
            diversity_consensus) != 0) {
        return -1;
    }
    double shift = fabs(diversity_consensus[0] - consensus[0]) +
                   fabs(diversity_consensus[1] - consensus[1]) +
                   fabs(diversity_consensus[2] - consensus[2]);
    if (!(shift > 1e-9)) return -1;
    return 0;
}

static int ttc_self_test_mcts_transposition_budget(void)
{
    WuBuBallTtcCfg cfg;
    wubu_ball_ttc_default_cfg(&cfg, 3u);
    cfg.max_nodes = 64u;
    cfg.max_depth = 3u;
    cfg.max_children = 8u;
    cfg.branching_factor = 4u;

    WuBuBallTtcTree tree;
    if (wubu_ball_ttc_tree_init(&cfg, &tree, NULL) != 0) return -1;
    double tangents[8u * 3u] = {
        0.06, 0.00, 0.00,
        0.06, 0.00, 0.00,
        0.06, 0.00, 0.00,
        -0.05, 0.02, 0.00,
        -0.05, 0.02, 0.00,
        0.00, 0.06, 0.00,
        0.00, 0.06, 0.00,
        0.00, 0.00, 0.06
    };
    uint32_t raw_count = 8u;
    if (wubu_ball_ttc_expand(
            &cfg, &tree, 0, tangents, NULL, raw_count) != 0 ||
        tree.nodes[0].child_count != 4u ||
        tree.count != 5u) {
        wubu_ball_ttc_tree_free(&tree);
        return -1;
    }
    uint32_t unique_count = tree.nodes[0].child_count;
    if ((uint64_t)unique_count * 4u > (uint64_t)raw_count * 3u) {
        wubu_ball_ttc_tree_free(&tree);
        return -1;
    }
    for (uint32_t left = 0u; left < tree.count; left++) {
        const double *left_point = wubu_ball_ttc_node_point(&tree, left);
        for (uint32_t right = left + 1u; right < tree.count; right++) {
            if (ttc_point_quantized_equal(
                    &cfg, left_point,
                    wubu_ball_ttc_node_point(&tree, right))) {
                wubu_ball_ttc_tree_free(&tree);
                return -1;
            }
        }
    }
    uint32_t nodes_after_first = tree.count;
    if (wubu_ball_ttc_expand(
            &cfg, &tree, 0, tangents, NULL, 4u) != 0 ||
        tree.count != nodes_after_first) {
        wubu_ball_ttc_tree_free(&tree);
        return -1;
    }
    wubu_ball_ttc_tree_free(&tree);
    return 0;
}

static int ttc_self_test_worker_invariance(void)
{
    WuBuBallTtcCfg cfg;
    wubu_ball_ttc_default_cfg(&cfg, 4u);
    cfg.rollout_depth = 3u;
    cfg.branching_factor = 2u;
    cfg.max_children = 4u;
    double start[4] = {0.02, -0.01, 0.03, 0.0};
    double target[4] = {0.14, -0.09, 0.06, 0.02};
    uint32_t rollouts = 16u;
    double points_reference[16u * 4u];
    double rewards_reference[16];
    if (ttc_rollout_batch_workers(
            &cfg, start, 77u, rollouts, target,
            points_reference, rewards_reference, 1u) != 0) {
        return -1;
    }
    const uint32_t worker_counts[3] = {2u, 4u, 8u};
    for (uint32_t index = 0u; index < 3u; index++) {
        double points[16u * 4u];
        double rewards[16];
        if (ttc_rollout_batch_workers(
                &cfg, start, 77u, rollouts, target,
                points, rewards, worker_counts[index]) != 0 ||
            memcmp(points, points_reference, sizeof(points)) != 0 ||
            memcmp(rewards, rewards_reference, sizeof(rewards)) != 0) {
            return -1;
        }
    }

    double candidates[64u * 4u];
    for (uint32_t index = 0u; index < 64u; index++) {
        for (uint32_t axis = 0u; axis < 4u; axis++) {
            uint64_t bits = ttc_mix(
                0xAB12u + (uint64_t)index * 11u + axis);
            candidates[(size_t)index * 4u + axis] =
                0.10 * ttc_unit_signed(bits);
        }
    }
    double grad_reference[4];
    if (ttc_verifier_grad_batch_workers(
            &cfg, candidates, target, 64u, grad_reference, 1u) != 0) {
        return -1;
    }
    const uint32_t grad_workers[3] = {2u, 4u, 8u};
    for (uint32_t index = 0u; index < 3u; index++) {
        double grad[4];
        if (ttc_verifier_grad_batch_workers(
                &cfg, candidates, target, 64u, grad,
                grad_workers[index]) != 0) {
            return -1;
        }
        for (uint32_t axis = 0u; axis < 4u; axis++) {
            if (fabs(grad[axis] - grad_reference[axis]) > 1e-15) return -1;
        }
    }

    uint32_t best_serial = 999u;
    uint32_t best_parallel = 999u;
    double reward_serial = -1.0;
    double reward_parallel = -1.0;
    if (wubu_ball_ttc_best_of_n(
            &cfg, candidates, 64u, target,
            &best_serial, &reward_serial) != 0 ||
        wubu_ball_ttc_best_of_n(
            &cfg, candidates, 64u, target,
            &best_parallel, &reward_parallel) != 0 ||
        best_serial != best_parallel ||
        reward_serial != reward_parallel) {
        return -1;
    }
    return 0;
}

static int ttc_self_test_malformed_inputs(void)
{
    WuBuBallTtcCfg cfg;
    wubu_ball_ttc_default_cfg(&cfg, 3u);
    uint32_t labels[2] = {0u, 1u};
    double weights[2] = {1.0, 1.0};
    uint32_t label = 0u;
    double share = 0.0;
    if (wubu_ball_ttc_majority_vote(NULL, NULL, 1u, 2u, &label, &share) == 0 ||
        wubu_ball_ttc_majority_vote(labels, NULL, 1u, 0u, &label, &share) == 0 ||
        wubu_ball_ttc_majority_vote(labels, weights, 0u, 2u, &label, &share) == 0 ||
        wubu_ball_ttc_majority_vote(labels, weights, 2u, 2u, NULL, &share) == 0) {
        return -1;
    }
    double points[2u * 3u] = {0.01, 0.0, 0.0, 0.02, 0.0, 0.0};
    double consensus[3];
    if (wubu_ball_ttc_geodesic_consensus(
            &cfg, NULL, NULL, 2u, consensus) == 0 ||
        wubu_ball_ttc_geodesic_consensus(
            &cfg, points, NULL, 0u, consensus) == 0 ||
        wubu_ball_ttc_geodesic_consensus(
            &cfg, points, NULL, 2u, NULL) == 0) {
        return -1;
    }
    uint32_t bad_labels[2] = {0u, UINT32_MAX};
    double confidences[2] = {0.5, 0.5};
    if (wubu_ball_ttc_consensus_choice(
            &cfg, points, bad_labels, confidences, 2u,
            consensus, &label, &share) == 0) {
        return -1;
    }
    double nan_points[2u * 3u] = {0.01, NAN, 0.0, 0.02, 0.0, 0.0};
    if (wubu_ball_ttc_consensus_choice(
            &cfg, nan_points, labels, confidences, 2u,
            consensus, &label, &share) == 0) {
        return -1;
    }
    WuBuBallTtcTree tree;
    if (wubu_ball_ttc_tree_init(&cfg, &tree, NULL) != 0) return -1;
    double tangents[3u * 3u] = {0.05, 0.0, 0.0, 0.06, 0.0, 0.0, 0.07, 0.0, 0.0};
    if (wubu_ball_ttc_expand(&cfg, &tree, 0, NULL, NULL, 3u) == 0 ||
        wubu_ball_ttc_expand(&cfg, &tree, 0, tangents, NULL, 0u) == 0 ||
        wubu_ball_ttc_expand(&cfg, &tree, -1, tangents, NULL, 3u) == 0) {
        wubu_ball_ttc_tree_free(&tree);
        return -1;
    }
    if (wubu_ball_ttc_expand(&cfg, &tree, 0, tangents, NULL, 3u) != 0) {
        wubu_ball_ttc_tree_free(&tree);
        return -1;
    }
    if (wubu_ball_ttc_ucb1_score(&cfg, &tree, 0, 999) >= 0.0 ||
        wubu_ball_ttc_ucb1_score(&cfg, NULL, 0, 1) >= 0.0) {
        wubu_ball_ttc_tree_free(&tree);
        return -1;
    }
    double target[3] = {0.02, 0.0, 0.0};
    WuBuBallTtcSearchReport report;
    if (wubu_ball_ttc_search(&cfg, &tree, 0u, target, &report) == 0 ||
        wubu_ball_ttc_search(&cfg, &tree, 4u, NULL, &report) == 0) {
        wubu_ball_ttc_tree_free(&tree);
        return -1;
    }
    double nan_target[3] = {NAN, 0.0, 0.0};
    if (wubu_ball_ttc_search(&cfg, &tree, 4u, nan_target, &report) == 0) {
        wubu_ball_ttc_tree_free(&tree);
        return -1;
    }
    wubu_ball_ttc_tree_free(&tree);
    return 0;
}

int wubu_ball_ttc_self_test(void)
{
    if (ttc_self_test_verifier_oracles() != 0) return -1;
    if (ttc_self_test_best_of_n_ties() != 0) return -1;
    if (ttc_self_test_boundary_shapes() != 0) return -1;
    if (ttc_self_test_consensus_oracles() != 0) return -1;
    if (ttc_self_test_consensus_reference() != 0) return -1;
    if (ttc_self_test_mcts_oracles() != 0) return -1;
    if (ttc_self_test_mcts_transposition_budget() != 0) return -1;
    if (ttc_self_test_rollout_and_refine_oracles() != 0) return -1;
    if (ttc_self_test_worker_invariance() != 0) return -1;
    if (ttc_self_test_best_of_n_oracles() != 0) return -1;
    if (ttc_self_test_fuzz_corpus() != 0) return -1;
    if (ttc_self_test_malformed_inputs() != 0) return -1;
    if (ttc_self_test_reward_distribution_fuzz() != 0) return -1;
    if (ttc_self_test_boundary_length_sweep() != 0) return -1;
    return 0;
}
