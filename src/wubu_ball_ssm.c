#include "wubu_ball_ssm.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* Deterministic status codes shared by the ball-SSM entry points.  The
 * historic invalid-argument contract (-1) is preserved so existing callers
 * and suites keep their exact expectations, while new overflow, non-finite
 * and divergence guards report distinct, stable codes. */
enum {
    SSM_STATUS_OK = 0,
    SSM_ERR_INVALID = -1,
    SSM_ERR_NONFINITE = -2,
    SSM_ERR_OVERFLOW = -3,
    SSM_ERR_DIVERGED = -4
};

static double ssm_pi(void)
{
    return atan2(0.0, -1.0);
}

static double ssm_sigmoid(double value)
{
    if (value >= 0.0) {
        double e = exp(-value);
        return 1.0 / (1.0 + e);
    }
    double e = exp(value);
    return e / (1.0 + e);
}

static double ssm_smoothstep(double low, double high, double value)
{
    if (!(high > low)) return value >= high ? 1.0 : 0.0;
    double t = (value - low) / (high - low);
    if (t <= 0.0) return 0.0;
    if (t >= 1.0) return 1.0;
    return t * t * (3.0 - 2.0 * t);
}

static int ssm_finite_array(const double *values, size_t count)
{
    if (!values) return 0;
    for (size_t index = 0; index < count; index++) {
        if (!isfinite(values[index])) return 0;
    }
    return 1;
}

static double ssm_norm(const double *values, size_t count)
{
    double sum = 0.0;
    for (size_t index = 0; index < count; index++) {
        sum += values[index] * values[index];
    }
    return sqrt(sum);
}

/* Overflow-checked element count for a [tokens, dim] tensor. */
static int ssm_checked_span(size_t tokens, size_t dim, size_t *count)
{
    if (dim == 0u || tokens > SIZE_MAX / dim) return SSM_ERR_OVERFLOW;
    if (count) *count = tokens * dim;
    return SSM_STATUS_OK;
}

static double ssm_max_abs_difference(const double *left, const double *right,
                                     size_t count)
{
    double maximum = 0.0;
    for (size_t index = 0; index < count; index++) {
        double difference = fabs(left[index] - right[index]);
        if (difference > maximum) maximum = difference;
    }
    return maximum;
}

/* Config-derived capacity guard.  max_context is the longest sequence the
 * configured model admits; anything longer is a deterministic capacity
 * error rather than a silent truncation or allocation storm. */
static int ssm_capacity_ok(const WuBuBallSsmCfg *cfg, size_t tokens)
{
    if (!cfg || !(cfg->max_context > 0.0)) return 0;
    return (double)tokens <= cfg->max_context;
}

static int ssm_span_within_capacity(const WuBuBallSsmCfg *cfg, size_t tokens,
                                    size_t *count)
{
    if (ssm_checked_span(tokens, (size_t)cfg->dim, count) != 0) return 0;
    return ssm_capacity_ok(cfg, tokens);
}

/* Config-derived tangent norm clamp with a finite guard.  Returns the norm
 * after clamping; a non-finite vector returns -1.0 and is zeroed so callers
 * never propagate NaN/Inf through the recurrence. */
static double ssm_clamp_tangent_norm(const WuBuBallSsmCfg *cfg,
                                     double *tangent, double *zeroed)
{
    double sum = 0.0;
    for (uint32_t index = 0; index < cfg->dim; index++) {
        if (!isfinite(tangent[index])) {
            memset(tangent, 0, (size_t)cfg->dim * sizeof(double));
            if (zeroed) *zeroed = 1.0;
            return -1.0;
        }
        sum += tangent[index] * tangent[index];
    }
    double norm = sqrt(sum);
    if (!isfinite(norm)) {
        memset(tangent, 0, (size_t)cfg->dim * sizeof(double));
        if (zeroed) *zeroed = 1.0;
        return -1.0;
    }
    if (norm > cfg->state_clip && norm > cfg->eps) {
        double scale = cfg->state_clip / norm;
        for (uint32_t index = 0; index < cfg->dim; index++) {
            tangent[index] *= scale;
        }
        norm = cfg->state_clip;
    }
    if (zeroed) *zeroed = 0.0;
    return norm;
}

static uint64_t ssm_random_next(uint64_t *state)
{
    uint64_t value = *state;
    value ^= value >> 12;
    value ^= value << 25;
    value ^= value >> 27;
    *state = value;
    return value * 2685821657736338717ULL;
}

static double ssm_random_signed(uint64_t *state)
{
    uint64_t bits = ssm_random_next(state) >> 11;
    double unit = (double)bits * (1.0 / 9007199254740992.0);
    return unit * 2.0 - 1.0;
}

static int ssm_params_valid(const WuBuBallSsmParams *params)
{
    return params &&
           params->contraction_w && params->contraction_b &&
           params->decay_w && params->decay_b &&
           params->gate_w && params->gate_b &&
           params->in_w && params->in_b;
}

static int ssm_params_finite(const WuBuBallSsmParams *params, uint32_t dim)
{
    return ssm_params_valid(params) &&
           ssm_finite_array(params->contraction_w, dim) &&
           ssm_finite_array(params->contraction_b, dim) &&
           ssm_finite_array(params->decay_w, dim) &&
           ssm_finite_array(params->decay_b, dim) &&
           ssm_finite_array(params->gate_w, dim) &&
           ssm_finite_array(params->gate_b, dim) &&
           ssm_finite_array(params->in_w, dim) &&
           ssm_finite_array(params->in_b, dim);
}

void wubu_ball_ssm_default_cfg(WuBuBallSsmCfg *cfg, uint32_t dim)
{
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->dim = dim;
    cfg->chunk_size = 32u;
    cfg->curvature = 1.0;
    cfg->curvature_min = 0.25;
    cfg->curvature_max = 2.0;
    cfg->max_norm_ratio = 0.85;
    cfg->eps = 1e-12;
    cfg->contraction_min = 0.25;
    cfg->contraction_max = 0.98;
    cfg->decay_min = 0.25;
    cfg->decay_max = 0.99;
    cfg->state_clip = 16.0;
    cfg->output_gain = 1.0;
    cfg->tangent_scale = 1.0;
    cfg->param_init_scale = 0.1;
    cfg->param_init_bias = 0.0;
    cfg->delta_rate = 0.5;
    cfg->householder_gate = 2.0;
    cfg->attention_window = 8u;
    cfg->attention_mix = 0.25;
    cfg->attention_temperature = 1.0;
    cfg->attention_sink = 0.1;
    cfg->rope_base = 10000.0;
    cfg->ntk_scale = 1.0;
    cfg->yarn_extrapolation = 1.0;
    cfg->yarn_beta_fast = 32.0;
    cfg->yarn_beta_slow = 1.0;
    cfg->train_context = 4096.0;
    cfg->max_context = 1048576.0;
}

int wubu_ball_ssm_cfg_validate(const WuBuBallSsmCfg *cfg)
{
    if (!cfg || cfg->dim == 0u) return -1;
    if (!(cfg->curvature > 0.0) || !(cfg->curvature_min > 0.0) ||
        !(cfg->curvature_max > 0.0)) return -1;
    if (!(cfg->curvature_min <= cfg->curvature_max)) return -1;
    if (!(cfg->max_norm_ratio > 0.0 && cfg->max_norm_ratio < 1.0)) return -1;
    if (!(cfg->eps > 0.0) || !(cfg->state_clip > 0.0)) return -1;
    if (!(cfg->contraction_min >= 0.0 && cfg->contraction_max <= 1.0) ||
        !(cfg->contraction_min <= cfg->contraction_max)) return -1;
    if (!(cfg->decay_min >= 0.0 && cfg->decay_max <= 1.0) ||
        !(cfg->decay_min <= cfg->decay_max)) return -1;
    if (!(cfg->output_gain > 0.0) || !(cfg->tangent_scale > 0.0)) return -1;
    if (!(cfg->attention_window > 0u)) return -1;
    if (!(cfg->attention_mix >= 0.0 && cfg->attention_mix <= 1.0)) return -1;
    if (!(cfg->attention_temperature > 0.0) ||
        !(cfg->attention_sink >= 0.0)) return -1;
    if (!(cfg->rope_base > 1.0) || !(cfg->ntk_scale > 0.0)) return -1;
    if (!(cfg->yarn_extrapolation >= 0.0 &&
          cfg->yarn_extrapolation <= 1.0)) return -1;
    if (!(cfg->yarn_beta_slow >= 0.0 &&
          cfg->yarn_beta_fast >= cfg->yarn_beta_slow)) return -1;
    if (!(cfg->train_context > 0.0) ||
        !(cfg->max_context >= cfg->train_context)) return -1;
    return 0;
}

int wubu_ball_ssm_params_init(const WuBuBallSsmCfg *cfg,
                              WuBuBallSsmParamSet *set, uint64_t seed)
{
    if (!cfg || !set || wubu_ball_ssm_cfg_validate(cfg) != 0) return -1;
    memset(set, 0, sizeof(*set));
    size_t count = (size_t)cfg->dim;
    double **targets[8] = {
        &set->contraction_w, &set->contraction_b,
        &set->decay_w, &set->decay_b,
        &set->gate_w, &set->gate_b,
        &set->in_w, &set->in_b
    };
    for (size_t item = 0; item < 8u; item++) {
        *targets[item] = (double *)calloc(count, sizeof(double));
        if (!*targets[item]) {
            wubu_ball_ssm_params_free(set);
            return -1;
        }
    }

    uint64_t state = seed ? seed : 1u;
    for (size_t item = 0; item < 8u; item++) {
        for (size_t index = 0; index < count; index++) {
            double value = ssm_random_signed(&state) * cfg->param_init_scale;
            if ((item & 1u) != 0u) value += cfg->param_init_bias;
            (*targets[item])[index] = value;
        }
    }
    return 0;
}

void wubu_ball_ssm_params_free(WuBuBallSsmParamSet *set)
{
    if (!set) return;
    free(set->contraction_w);
    free(set->contraction_b);
    free(set->decay_w);
    free(set->decay_b);
    free(set->gate_w);
    free(set->gate_b);
    free(set->in_w);
    free(set->in_b);
    memset(set, 0, sizeof(*set));
}

WuBuBallSsmParams wubu_ball_ssm_params_view(const WuBuBallSsmParamSet *set)
{
    WuBuBallSsmParams view;
    memset(&view, 0, sizeof(view));
    if (!set) return view;
    view.contraction_w = set->contraction_w;
    view.contraction_b = set->contraction_b;
    view.decay_w = set->decay_w;
    view.decay_b = set->decay_b;
    view.gate_w = set->gate_w;
    view.gate_b = set->gate_b;
    view.in_w = set->in_w;
    view.in_b = set->in_b;
    return view;
}

double wubu_ball_ssm_curvature_phase(const WuBuBallSsmCfg *cfg, double phase)
{
    if (!cfg || wubu_ball_ssm_cfg_validate(cfg) != 0) return 0.0;
    double smooth = ssm_smoothstep(0.0, 1.0, phase);
    return cfg->curvature_min +
           (cfg->curvature_max - cfg->curvature_min) * smooth;
}

int wubu_ball_ssm_exp0(const WuBuBallSsmCfg *cfg,
                       const double *tangent, double *ball)
{
    if (!cfg || !tangent || !ball ||
        wubu_ball_ssm_cfg_validate(cfg) != 0 ||
        !ssm_finite_array(tangent, cfg->dim)) return -1;
    double root = sqrt(cfg->curvature);
    double norm = ssm_norm(tangent, cfg->dim);
    if (norm <= cfg->eps) {
        for (uint32_t index = 0; index < cfg->dim; index++) ball[index] = 0.0;
        return 0;
    }
    double factor = tanh(0.5 * root * norm) / (root * norm);
    for (uint32_t index = 0; index < cfg->dim; index++) {
        ball[index] = tangent[index] * factor;
    }
    return wubu_ball_ssm_clamp(cfg, ball);
}

int wubu_ball_ssm_log0(const WuBuBallSsmCfg *cfg,
                       const double *ball, double *tangent)
{
    if (!cfg || !ball || !tangent ||
        wubu_ball_ssm_cfg_validate(cfg) != 0 ||
        !ssm_finite_array(ball, cfg->dim)) return -1;
    double root = sqrt(cfg->curvature);
    double norm = ssm_norm(ball, cfg->dim);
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

int wubu_ball_ssm_clamp(const WuBuBallSsmCfg *cfg, double *ball)
{
    if (!cfg || !ball ||
        wubu_ball_ssm_cfg_validate(cfg) != 0 ||
        !ssm_finite_array(ball, cfg->dim)) return -1;
    double root = sqrt(cfg->curvature);
    double norm = ssm_norm(ball, cfg->dim);
    if (!(norm > cfg->eps)) return 0;
    double allowed = cfg->max_norm_ratio / root;
    if (norm <= allowed) return 0;
    double scale = allowed / norm;
    for (uint32_t index = 0; index < cfg->dim; index++) ball[index] *= scale;
    return 0;
}

double wubu_ball_ssm_distance(const WuBuBallSsmCfg *cfg,
                              const double *left, const double *right)
{
    if (!cfg || !left || !right ||
        wubu_ball_ssm_cfg_validate(cfg) != 0 ||
        !ssm_finite_array(left, cfg->dim) ||
        !ssm_finite_array(right, cfg->dim)) return -1.0;
    double difference = 0.0;
    double left_norm = 0.0;
    double right_norm = 0.0;
    for (uint32_t index = 0; index < cfg->dim; index++) {
        double delta = left[index] - right[index];
        difference += delta * delta;
        left_norm += left[index] * left[index];
        right_norm += right[index] * right[index];
    }
    double left_inside = 1.0 - cfg->curvature * left_norm;
    double right_inside = 1.0 - cfg->curvature * right_norm;
    if (!(left_inside > cfg->eps) || !(right_inside > cfg->eps)) return -1.0;
    double argument = 1.0 +
        2.0 * cfg->curvature * difference / (left_inside * right_inside);
    if (argument < 1.0) argument = 1.0;
    return acosh(argument) / sqrt(cfg->curvature);
}

int wubu_ball_ssm_mobius_add(const WuBuBallSsmCfg *cfg,
                             const double *left, const double *right,
                             double *out)
{
    if (!cfg || !left || !right || !out ||
        wubu_ball_ssm_cfg_validate(cfg) != 0 ||
        !ssm_finite_array(left, cfg->dim) ||
        !ssm_finite_array(right, cfg->dim)) return -1;
    double *temporary = (double *)calloc((size_t)cfg->dim, sizeof(double));
    if (!temporary) return -1;
    double dot = 0.0;
    double left_norm = 0.0;
    double right_norm = 0.0;
    for (uint32_t index = 0; index < cfg->dim; index++) {
        dot += left[index] * right[index];
        left_norm += left[index] * left[index];
        right_norm += right[index] * right[index];
    }
    double denominator = 1.0 + 2.0 * cfg->curvature * dot +
                         cfg->curvature * cfg->curvature *
                         left_norm * right_norm;
    if (!(denominator > cfg->eps)) {
        free(temporary);
        return -1;
    }
    double left_scale = 1.0 + 2.0 * cfg->curvature * dot +
                        cfg->curvature * right_norm;
    double right_scale = 1.0 - cfg->curvature * left_norm;
    for (uint32_t index = 0; index < cfg->dim; index++) {
        temporary[index] = (left_scale * left[index] +
                            right_scale * right[index]) / denominator;
    }
    int status = wubu_ball_ssm_clamp(cfg, temporary);
    if (status == 0) memcpy(out, temporary, (size_t)cfg->dim * sizeof(double));
    free(temporary);
    return status;
}

double wubu_ball_ssm_clip_tangent(const WuBuBallSsmCfg *cfg, double *tangent)
{
    if (!cfg || !tangent ||
        wubu_ball_ssm_cfg_validate(cfg) != 0 ||
        !ssm_finite_array(tangent, cfg->dim)) return -1.0;
    double norm = ssm_norm(tangent, cfg->dim);
    if (norm <= cfg->state_clip || norm <= cfg->eps) return norm;
    double scale = cfg->state_clip / norm;
    for (uint32_t index = 0; index < cfg->dim; index++) tangent[index] *= scale;
    return cfg->state_clip;
}

int wubu_ball_ssm_affine_coefficients(const WuBuBallSsmCfg *cfg,
                                      const WuBuBallSsmParams *params,
                                      const double *x,
                                      double *a, double *u,
                                      double *contraction, double *decay,
                                      double *gate)
{
    if (!cfg || !a || !u ||
        wubu_ball_ssm_cfg_validate(cfg) != 0 ||
        !ssm_params_finite(params, cfg->dim) ||
        !ssm_finite_array(x, cfg->dim)) return -1;
    double contraction_range = cfg->contraction_max - cfg->contraction_min;
    double decay_range = cfg->decay_max - cfg->decay_min;
    for (uint32_t index = 0; index < cfg->dim; index++) {
        double c_pre = params->contraction_w[index] * x[index] +
                       params->contraction_b[index];
        double d_pre = params->decay_w[index] * x[index] +
                       params->decay_b[index];
        double g_pre = params->gate_w[index] * x[index] +
                       params->gate_b[index];
        double drive = params->in_w[index] * x[index] + params->in_b[index];
        if (!isfinite(c_pre) || !isfinite(d_pre) ||
            !isfinite(g_pre) || !isfinite(drive)) return SSM_ERR_NONFINITE;
        double c_value = cfg->contraction_min +
                         contraction_range * ssm_sigmoid(c_pre);
        double d_value = cfg->decay_min +
                         decay_range * ssm_sigmoid(d_pre);
        double g_value = ssm_sigmoid(g_pre);
        double a_value = c_value * d_value;
        double u_value = drive * g_value;
        if (!isfinite(a_value) || !isfinite(u_value)) return SSM_ERR_NONFINITE;
        a[index] = a_value;
        u[index] = u_value;
        if (contraction) contraction[index] = c_value;
        if (decay) decay[index] = d_value;
        if (gate) gate[index] = g_value;
    }
    return SSM_STATUS_OK;
}

int wubu_ball_ssm_state_init(WuBuBallSsmState *state,
                             const WuBuBallSsmCfg *cfg)
{
    if (!state || !cfg || wubu_ball_ssm_cfg_validate(cfg) != 0) return -1;
    memset(state, 0, sizeof(*state));
    state->tangent = (double *)calloc((size_t)cfg->dim, sizeof(double));
    if (!state->tangent) return -1;
    state->dim = cfg->dim;
    return 0;
}

void wubu_ball_ssm_state_reset(WuBuBallSsmState *state,
                               const WuBuBallSsmCfg *cfg)
{
    if (!state || !cfg || !state->tangent) return;
    if (state->dim != cfg->dim) return;
    memset(state->tangent, 0, (size_t)cfg->dim * sizeof(double));
    state->norm = 0.0;
    state->steps = 0u;
    state->position = 0u;
}

void wubu_ball_ssm_state_free(WuBuBallSsmState *state)
{
    if (!state) return;
    free(state->tangent);
    memset(state, 0, sizeof(*state));
}

size_t wubu_ball_ssm_state_bytes(const WuBuBallSsmCfg *cfg)
{
    if (!cfg || wubu_ball_ssm_cfg_validate(cfg) != 0) return 0u;
    size_t dim = (size_t)cfg->dim;
    size_t bytes = dim * sizeof(double);
    if (dim != 0u && bytes / sizeof(double) != dim) return 0u;
    if (bytes > SIZE_MAX - sizeof(WuBuBallSsmState)) return 0u;
    return sizeof(WuBuBallSsmState) + bytes;
}

static int ssm_exp0_scaled(const WuBuBallSsmCfg *cfg,
                           const double *tangent, double scale, double *ball)
{
    double norm = ssm_norm(tangent, cfg->dim);
    double root = sqrt(cfg->curvature);
    if (norm * fabs(scale) <= cfg->eps) {
        for (uint32_t index = 0; index < cfg->dim; index++) ball[index] = 0.0;
        return 0;
    }
    double scaled_norm = norm * fabs(scale);
    double factor = scale * tanh(0.5 * root * scaled_norm) /
                    (root * scaled_norm);
    for (uint32_t index = 0; index < cfg->dim; index++) {
        ball[index] = tangent[index] * factor;
    }
    return wubu_ball_ssm_clamp(cfg, ball);
}

int wubu_ball_ssm_step(const WuBuBallSsmCfg *cfg,
                       const WuBuBallSsmParams *params,
                       WuBuBallSsmState *state,
                       const double *x, double *out_ball)
{
    if (!cfg || !state || !state->tangent || !x ||
        state->dim != cfg->dim ||
        wubu_ball_ssm_cfg_validate(cfg) != 0 ||
        !ssm_params_finite(params, cfg->dim) ||
        !ssm_finite_array(x, cfg->dim)) return SSM_ERR_INVALID;
    double contraction_range = cfg->contraction_max - cfg->contraction_min;
    double decay_range = cfg->decay_max - cfg->decay_min;
    double norm_sum = 0.0;
    for (uint32_t index = 0; index < cfg->dim; index++) {
        double c_pre = params->contraction_w[index] * x[index] +
                       params->contraction_b[index];
        double d_pre = params->decay_w[index] * x[index] +
                       params->decay_b[index];
        double g_pre = params->gate_w[index] * x[index] +
                       params->gate_b[index];
        double drive = params->in_w[index] * x[index] + params->in_b[index];
        if (!isfinite(c_pre) || !isfinite(d_pre) ||
            !isfinite(g_pre) || !isfinite(drive)) {
            memset(state->tangent, 0, (size_t)cfg->dim * sizeof(double));
            state->norm = 0.0;
            return SSM_ERR_NONFINITE;
        }
        double contraction = cfg->contraction_min +
                             contraction_range * ssm_sigmoid(c_pre);
        double decay = cfg->decay_min +
                       decay_range * ssm_sigmoid(d_pre);
        double gate = ssm_sigmoid(g_pre);
        double previous = state->tangent[index];
        double next = contraction * decay * previous + drive * gate;
        if (!isfinite(next)) {
            memset(state->tangent, 0, (size_t)cfg->dim * sizeof(double));
            state->norm = 0.0;
            return SSM_ERR_NONFINITE;
        }
        state->tangent[index] = next;
        norm_sum += next * next;
    }
    double norm = sqrt(norm_sum);
    if (!isfinite(norm)) {
        memset(state->tangent, 0, (size_t)cfg->dim * sizeof(double));
        state->norm = 0.0;
        return SSM_ERR_NONFINITE;
    }
    if (norm > cfg->state_clip && norm > cfg->eps) {
        double scale = cfg->state_clip / norm;
        for (uint32_t index = 0; index < cfg->dim; index++) {
            state->tangent[index] *= scale;
        }
        norm = cfg->state_clip;
    }
    state->norm = norm;
    state->steps++;
    state->position++;
    if (out_ball) {
        int status = ssm_exp0_scaled(cfg, state->tangent,
                                     cfg->tangent_scale, out_ball);
        if (status == 0) {
            for (uint32_t index = 0; index < cfg->dim; index++) {
                out_ball[index] *= cfg->output_gain;
            }
            if (!ssm_finite_array(out_ball, cfg->dim)) {
                return SSM_ERR_NONFINITE;
            }
        }
        return status;
    }
    return SSM_STATUS_OK;
}

int wubu_ball_ssm_forward_recurrent(const WuBuBallSsmCfg *cfg,
                                    const WuBuBallSsmParams *params,
                                    const double *x, size_t tokens,
                                    WuBuBallSsmState *state,
                                    double *out)
{
    if (!cfg || !params || !x || !out || !state ||
        tokens == 0u || !state->tangent ||
        state->dim != cfg->dim ||
        wubu_ball_ssm_cfg_validate(cfg) != 0) return SSM_ERR_INVALID;
    size_t span = 0u;
    if (!ssm_span_within_capacity(cfg, tokens, &span)) {
        return SSM_ERR_OVERFLOW;
    }
    if (!ssm_params_finite(params, cfg->dim) ||
        !ssm_finite_array(x, span)) return SSM_ERR_INVALID;
    for (size_t token = 0; token < tokens; token++) {
        int status = wubu_ball_ssm_step(cfg, params, state,
                                        x + token * (size_t)cfg->dim,
                                        out + token * (size_t)cfg->dim);
        if (status != 0) return status;
        if (!ssm_finite_array(out + token * (size_t)cfg->dim,
                              cfg->dim)) return SSM_ERR_NONFINITE;
    }
    return SSM_STATUS_OK;
}

static int ssm_scan_block_scratch(const WuBuBallSsmCfg *cfg,
                                  const double *a, const double *u,
                                  size_t tokens, const double *initial_tangent,
                                  double *sequence_tangent,
                                  double *final_tangent,
                                  double *scan_a, double *scan_u,
                                  double *prev_a, double *prev_u)
{
    size_t dim = (size_t)cfg->dim;
    if (tokens == 0u) {
        if (final_tangent) {
            if (initial_tangent) {
                memcpy(final_tangent, initial_tangent, dim * sizeof(double));
            } else {
                memset(final_tangent, 0, dim * sizeof(double));
            }
        }
        return SSM_STATUS_OK;
    }
    size_t count = 0u;
    if (ssm_checked_span(tokens, dim, &count) != 0) return SSM_ERR_OVERFLOW;
    if (!scan_a || !scan_u || !prev_a || !prev_u) return SSM_ERR_INVALID;
    for (size_t token = 0; token < tokens; token++) {
        for (size_t index = 0; index < dim; index++) {
            size_t offset = token * dim + index;
            scan_a[offset] = a[offset];
            scan_u[offset] = u[offset];
            if (token == 0u && initial_tangent) {
                scan_u[offset] += a[offset] * initial_tangent[index];
            }
        }
    }
    for (size_t step = 1u; step < tokens; step <<= 1u) {
        memcpy(prev_a, scan_a, count * sizeof(double));
        memcpy(prev_u, scan_u, count * sizeof(double));
        for (size_t token = step; token < tokens; token++) {
            for (size_t index = 0; index < dim; index++) {
                size_t offset = token * dim + index;
                size_t prior = (token - step) * dim + index;
                scan_u[offset] += scan_a[offset] * prev_u[prior];
                scan_a[offset] *= prev_a[prior];
            }
        }
    }
    if (sequence_tangent) {
        memcpy(sequence_tangent, scan_u, count * sizeof(double));
    }
    if (final_tangent) {
        memcpy(final_tangent, scan_u + (tokens - 1u) * dim,
               dim * sizeof(double));
    }
    return SSM_STATUS_OK;
}

static int ssm_scan_block(const WuBuBallSsmCfg *cfg,
                          const double *a, const double *u,
                          size_t tokens, const double *initial_tangent,
                          double *sequence_tangent, double *final_tangent)
{
    if (tokens == 0u) {
        size_t dim = (size_t)cfg->dim;
        if (final_tangent) {
            if (initial_tangent) {
                memcpy(final_tangent, initial_tangent, dim * sizeof(double));
            } else {
                memset(final_tangent, 0, dim * sizeof(double));
            }
        }
        return SSM_STATUS_OK;
    }
    size_t count = 0u;
    if (ssm_checked_span(tokens, (size_t)cfg->dim, &count) != 0) {
        return SSM_ERR_OVERFLOW;
    }
    double *scan_a = (double *)malloc(count * sizeof(double));
    double *scan_u = (double *)malloc(count * sizeof(double));
    double *prev_a = (double *)malloc(count * sizeof(double));
    double *prev_u = (double *)malloc(count * sizeof(double));
    if (!scan_a || !scan_u || !prev_a || !prev_u) {
        free(scan_a);
        free(scan_u);
        free(prev_a);
        free(prev_u);
        return SSM_ERR_OVERFLOW;
    }
    int status = ssm_scan_block_scratch(cfg, a, u, tokens, initial_tangent,
                                        sequence_tangent, final_tangent,
                                        scan_a, scan_u, prev_a, prev_u);
    free(scan_a);
    free(scan_u);
    free(prev_a);
    free(prev_u);
    return status;
}

/* Chunked associative scan.  Memory is bounded by chunk_size * dim (plus a
 * pair of carry vectors), independent of the sequence length, and each chunk
 * is composed into the running carry so the result matches the explicit
 * recurrence for any chunk boundary, including chunk_size == 0 and lengths
 * that are not multiples of the chunk width. */
static int ssm_scan_chunked(const WuBuBallSsmCfg *cfg,
                            const double *a, const double *u,
                            size_t tokens, const double *initial_tangent,
                            double *sequence_tangent, double *final_tangent)
{
    size_t dim = (size_t)cfg->dim;
    if (tokens == 0u) {
        if (final_tangent) {
            if (initial_tangent) {
                memcpy(final_tangent, initial_tangent, dim * sizeof(double));
            } else {
                memset(final_tangent, 0, dim * sizeof(double));
            }
        }
        return SSM_STATUS_OK;
    }
    size_t chunk = cfg->chunk_size ? (size_t)cfg->chunk_size : tokens;
    if (chunk > tokens) chunk = tokens;
    size_t scratch_count = 0u;
    if (ssm_checked_span(chunk, dim, &scratch_count) != 0) {
        return SSM_ERR_OVERFLOW;
    }
    double *scan_a = (double *)malloc(scratch_count * sizeof(double));
    double *scan_u = (double *)malloc(scratch_count * sizeof(double));
    double *prev_a = (double *)malloc(scratch_count * sizeof(double));
    double *prev_u = (double *)malloc(scratch_count * sizeof(double));
    double *carry = (double *)calloc(dim, sizeof(double));
    double *next = (double *)calloc(dim, sizeof(double));
    if (!scan_a || !scan_u || !prev_a || !prev_u || !carry || !next) {
        free(scan_a);
        free(scan_u);
        free(prev_a);
        free(prev_u);
        free(carry);
        free(next);
        return SSM_ERR_OVERFLOW;
    }
    if (initial_tangent) memcpy(carry, initial_tangent, dim * sizeof(double));
    int status = SSM_STATUS_OK;
    for (size_t start = 0; start < tokens && status == 0; start += chunk) {
        size_t block = tokens - start;
        if (block > chunk) block = chunk;
        status = ssm_scan_block_scratch(
            cfg, a + start * dim, u + start * dim, block, carry,
            sequence_tangent ? sequence_tangent + start * dim : NULL,
            next, scan_a, scan_u, prev_a, prev_u);
        if (status == 0) memcpy(carry, next, dim * sizeof(double));
    }
    if (status == 0 && final_tangent) {
        memcpy(final_tangent, carry, dim * sizeof(double));
    }
    free(scan_a);
    free(scan_u);
    free(prev_a);
    free(prev_u);
    free(carry);
    free(next);
    return status;
}

int wubu_ball_ssm_parallel_scan(const WuBuBallSsmCfg *cfg,
                                const double *a, const double *u,
                                size_t tokens, const double *initial_tangent,
                                double *sequence_tangent,
                                double *final_tangent)
{
    if (!cfg || !a || !u || tokens == 0u ||
        wubu_ball_ssm_cfg_validate(cfg) != 0) return SSM_ERR_INVALID;
    size_t span = 0u;
    if (!ssm_span_within_capacity(cfg, tokens, &span)) {
        return SSM_ERR_OVERFLOW;
    }
    if (!ssm_finite_array(a, span) || !ssm_finite_array(u, span)) {
        return SSM_ERR_INVALID;
    }
    if (initial_tangent &&
        !ssm_finite_array(initial_tangent, cfg->dim)) return SSM_ERR_INVALID;
    return ssm_scan_chunked(cfg, a, u, tokens, initial_tangent,
                            sequence_tangent, final_tangent);
}

int wubu_ball_ssm_forward_parallel(const WuBuBallSsmCfg *cfg,
                                   const WuBuBallSsmParams *params,
                                   const double *x, size_t tokens,
                                   const double *initial_tangent,
                                   double *out,
                                   double *final_tangent)
{
    if (!cfg || !params || !x || tokens == 0u ||
        wubu_ball_ssm_cfg_validate(cfg) != 0) return SSM_ERR_INVALID;
    size_t span = 0u;
    if (!ssm_span_within_capacity(cfg, tokens, &span)) {
        return SSM_ERR_OVERFLOW;
    }
    if (!ssm_params_finite(params, cfg->dim) ||
        !ssm_finite_array(x, span)) return SSM_ERR_INVALID;
    if (initial_tangent &&
        !ssm_finite_array(initial_tangent, cfg->dim)) return SSM_ERR_INVALID;
    size_t dim = (size_t)cfg->dim;
    size_t chunk = cfg->chunk_size ? (size_t)cfg->chunk_size : tokens;
    if (chunk > tokens) chunk = tokens;
    size_t scratch_count = 0u;
    if (ssm_checked_span(chunk, dim, &scratch_count) != 0) {
        return SSM_ERR_OVERFLOW;
    }
    double *a_block = (double *)malloc(scratch_count * sizeof(double));
    double *u_block = (double *)malloc(scratch_count * sizeof(double));
    double *sequence = (double *)malloc(scratch_count * sizeof(double));
    double *scan_a = (double *)malloc(scratch_count * sizeof(double));
    double *scan_u = (double *)malloc(scratch_count * sizeof(double));
    double *prev_a = (double *)malloc(scratch_count * sizeof(double));
    double *prev_u = (double *)malloc(scratch_count * sizeof(double));
    double *carry = (double *)calloc(dim, sizeof(double));
    double *next_carry = (double *)calloc(dim, sizeof(double));
    double *ball = (double *)calloc(dim, sizeof(double));
    if (!a_block || !u_block || !sequence || !scan_a || !scan_u ||
        !prev_a || !prev_u || !carry || !next_carry || !ball) {
        free(a_block);
        free(u_block);
        free(sequence);
        free(scan_a);
        free(scan_u);
        free(prev_a);
        free(prev_u);
        free(carry);
        free(next_carry);
        free(ball);
        return SSM_ERR_OVERFLOW;
    }
    if (initial_tangent) memcpy(carry, initial_tangent, dim * sizeof(double));

    int status = SSM_STATUS_OK;
    for (size_t start = 0; start < tokens && status == 0; start += chunk) {
        size_t block = tokens - start;
        if (block > chunk) block = chunk;
        for (size_t token = 0; token < block; token++) {
            status = wubu_ball_ssm_affine_coefficients(
                cfg, params, x + (start + token) * dim,
                a_block + token * dim, u_block + token * dim,
                NULL, NULL, NULL);
            if (status != 0) break;
        }
        if (status == 0) {
            status = ssm_scan_block_scratch(
                cfg, a_block, u_block, block, carry, sequence, next_carry,
                scan_a, scan_u, prev_a, prev_u);
        }
        if (status == 0 && out) {
            for (size_t token = 0; token < block && status == 0; token++) {
                status = ssm_exp0_scaled(cfg, sequence + token * dim,
                                         cfg->tangent_scale, ball);
                if (status == 0) {
                    for (size_t index = 0; index < dim; index++) {
                        ball[index] *= cfg->output_gain;
                    }
                    if (!ssm_finite_array(ball, dim)) {
                        status = SSM_ERR_NONFINITE;
                        break;
                    }
                    memcpy(out + (start + token) * dim, ball,
                           dim * sizeof(double));
                }
            }
        }
        if (status == 0) memcpy(carry, next_carry, dim * sizeof(double));
    }
    if (status == 0 && final_tangent) {
        if (!ssm_finite_array(carry, dim)) {
            status = SSM_ERR_NONFINITE;
        } else {
            memcpy(final_tangent, carry, dim * sizeof(double));
        }
    }
    free(a_block);
    free(u_block);
    free(sequence);
    free(scan_a);
    free(scan_u);
    free(prev_a);
    free(prev_u);
    free(carry);
    free(next_carry);
    free(ball);
    return status;
}

static void ssm_exp0_vjp(const WuBuBallSsmCfg *cfg, const double *tangent,
                         const double *grad_out, double *grad_tangent)
{
    double root = sqrt(cfg->curvature);
    double norm = ssm_norm(tangent, cfg->dim);
    if (norm <= cfg->eps) {
        for (uint32_t index = 0; index < cfg->dim; index++) {
            grad_tangent[index] = 0.5 * grad_out[index];
        }
        return;
    }
    double tangent_scale = 0.5 * root * norm;
    double tanh_value = tanh(tangent_scale);
    double radial = tanh_value / (root * norm);
    double radial_derivative =
        (0.5 * root * (1.0 - tanh_value * tanh_value) * norm - tanh_value) /
        (root * norm * norm);
    double dot = 0.0;
    for (uint32_t index = 0; index < cfg->dim; index++) {
        dot += tangent[index] * grad_out[index];
    }
    double radial_term = radial_derivative * dot / norm;
    for (uint32_t index = 0; index < cfg->dim; index++) {
        grad_tangent[index] = radial * grad_out[index] +
                              radial_term * tangent[index];
    }
}

int wubu_ball_ssm_backward_full(const WuBuBallSsmCfg *cfg,
                                const WuBuBallSsmParams *params,
                                const double *x, size_t tokens,
                                const double *initial_tangent,
                                const double *target, double *grad_x,
                                double *grad_initial_tangent, double *loss_out,
                                WuBuBallSsmGrad *grad_params)
{
    if (!cfg || !params || !x || !target || !grad_x || tokens == 0u ||
        wubu_ball_ssm_cfg_validate(cfg) != 0 ||
        !ssm_params_finite(params, cfg->dim) ||
        !ssm_finite_array(x, tokens * (size_t)cfg->dim) ||
        !ssm_finite_array(target, tokens * (size_t)cfg->dim)) return -1;
    if (initial_tangent &&
        !ssm_finite_array(initial_tangent, cfg->dim)) return -1;
    size_t dim = (size_t)cfg->dim;
    double *history = (double *)calloc((tokens + 1u) * dim, sizeof(double));
    double *grad_h = (double *)calloc(dim, sizeof(double));
    double *grad_previous = (double *)calloc(dim, sizeof(double));
    double *a = (double *)calloc(dim, sizeof(double));
    double *u = (double *)calloc(dim, sizeof(double));
    double *contraction = (double *)calloc(dim, sizeof(double));
    double *decay = (double *)calloc(dim, sizeof(double));
    double *gate = (double *)calloc(dim, sizeof(double));
    double *scaled = (double *)calloc(dim, sizeof(double));
    double *ball = (double *)calloc(dim, sizeof(double));
    double *grad_scaled = (double *)calloc(dim, sizeof(double));
    if (!history || !grad_h || !grad_previous || !a || !u ||
        !contraction || !decay || !gate || !scaled || !ball ||
        !grad_scaled) {
        free(history); free(grad_h); free(grad_previous);
        free(a); free(u); free(contraction); free(decay); free(gate);
        free(scaled); free(ball); free(grad_scaled);
        return -1;
    }
    if (initial_tangent) memcpy(history, initial_tangent, dim * sizeof(double));

    int status = 0;
    for (size_t token = 0; token < tokens && status == 0; token++) {
        status = wubu_ball_ssm_affine_coefficients(
            cfg, params, x + token * dim, a, u,
            contraction, decay, gate);
        if (status != 0) break;
        for (size_t index = 0; index < dim; index++) {
            history[(token + 1u) * dim + index] =
                a[index] * history[token * dim + index] + u[index];
        }
    }

    double loss = 0.0;
    for (size_t token = tokens; status == 0 && token-- > 0u;) {
        for (size_t index = 0; index < dim; index++) {
            scaled[index] = cfg->tangent_scale *
                            history[(token + 1u) * dim + index];
        }
        status = wubu_ball_ssm_exp0(cfg, scaled, ball);
        if (status != 0) break;
        for (size_t index = 0; index < dim; index++) {
            double prediction = ball[index] * cfg->output_gain;
            double difference = prediction - target[token * dim + index];
            loss += 0.5 * difference * difference;
            grad_scaled[index] = difference * cfg->output_gain;
        }
        for (size_t index = 0; index < dim; index++) {
            grad_scaled[index] *= cfg->tangent_scale;
        }
        ssm_exp0_vjp(cfg, scaled, grad_scaled, grad_scaled);
        for (size_t index = 0; index < dim; index++) {
            grad_h[index] += grad_scaled[index];
        }
        status = wubu_ball_ssm_affine_coefficients(
            cfg, params, x + token * dim, a, u,
            contraction, decay, gate);
        if (status != 0) break;
        double contraction_range = cfg->contraction_max - cfg->contraction_min;
        double decay_range = cfg->decay_max - cfg->decay_min;
        for (size_t index = 0; index < dim; index++) {
            double downstream = grad_h[index];
            double previous = history[token * dim + index];
            double grad_a = downstream * previous;
            double grad_contract = grad_a * decay[index];
            double grad_decay = grad_a * contraction[index];
            double c_pre = params->contraction_w[index] *
                           x[token * dim + index] +
                           params->contraction_b[index];
            double d_pre = params->decay_w[index] *
                           x[token * dim + index] +
                           params->decay_b[index];
            double g_pre = params->gate_w[index] *
                           x[token * dim + index] +
                           params->gate_b[index];
            double c_sigmoid = ssm_sigmoid(c_pre);
            double d_sigmoid = ssm_sigmoid(d_pre);
            double gate_sigmoid = ssm_sigmoid(g_pre);
            double grad_c_pre = grad_contract * contraction_range *
                                c_sigmoid * (1.0 - c_sigmoid);
            double grad_d_pre = grad_decay * decay_range *
                                d_sigmoid * (1.0 - d_sigmoid);
            double grad_drive = downstream * gate[index];
            double grad_gate = downstream *
                               (params->in_w[index] *
                                x[token * dim + index] +
                                params->in_b[index]);
            double grad_g_pre = grad_gate * gate_sigmoid *
                                (1.0 - gate_sigmoid);
            grad_x[token * dim + index] =
                grad_c_pre * params->contraction_w[index] +
                grad_d_pre * params->decay_w[index] +
                grad_g_pre * params->gate_w[index] +
                grad_drive * params->in_w[index];
            if (grad_params) {
                double x_value = x[token * dim + index];
                if (grad_params->contraction_w) grad_params->contraction_w[index] += grad_c_pre * x_value;
                if (grad_params->contraction_b) grad_params->contraction_b[index] += grad_c_pre;
                if (grad_params->decay_w) grad_params->decay_w[index] += grad_d_pre * x_value;
                if (grad_params->decay_b) grad_params->decay_b[index] += grad_d_pre;
                if (grad_params->gate_w) grad_params->gate_w[index] += grad_g_pre * x_value;
                if (grad_params->gate_b) grad_params->gate_b[index] += grad_g_pre;
                if (grad_params->in_w) grad_params->in_w[index] += grad_drive * x_value;
                if (grad_params->in_b) grad_params->in_b[index] += grad_drive;
            }
            grad_previous[index] = a[index] * downstream;
        }
        memcpy(grad_h, grad_previous, dim * sizeof(double));
    }
    if (status == 0) {
        if (grad_initial_tangent) {
            memcpy(grad_initial_tangent, grad_h, dim * sizeof(double));
        }
        if (loss_out) *loss_out = loss;
    }
    free(history); free(grad_h); free(grad_previous);
    free(a); free(u); free(contraction); free(decay); free(gate);
    free(scaled); free(ball); free(grad_scaled);
    return status;
}

int wubu_ball_ssm_backward(const WuBuBallSsmCfg *cfg,
                           const WuBuBallSsmParams *params,
                           const double *x, size_t tokens,
                           const double *initial_tangent,
                           const double *target, double *grad_x,
                           double *grad_initial_tangent, double *loss_out)
{
    return wubu_ball_ssm_backward_full(cfg, params, x, tokens, initial_tangent,
                                       target, grad_x, grad_initial_tangent,
                                       loss_out, NULL);
}

static int ssm_objective(const WuBuBallSsmCfg *cfg,
                         const WuBuBallSsmParams *params,
                         const double *x, size_t tokens,
                         const double *initial_tangent,
                         const double *target, double *loss_out)
{
    size_t dim = (size_t)cfg->dim;
    double *out = (double *)malloc(tokens * dim * sizeof(double));
    WuBuBallSsmState state;
    if (!out || wubu_ball_ssm_state_init(&state, cfg) != 0) {
        free(out);
        return -1;
    }
    if (initial_tangent) {
        memcpy(state.tangent, initial_tangent, dim * sizeof(double));
    }
    int status = wubu_ball_ssm_forward_recurrent(cfg, params, x, tokens,
                                                 &state, out);
    double loss = 0.0;
    if (status == 0) {
        for (size_t index = 0; index < tokens * dim; index++) {
            double difference = out[index] - target[index];
            loss += 0.5 * difference * difference;
        }
        *loss_out = loss;
    }
    wubu_ball_ssm_state_free(&state);
    free(out);
    return status;
}

int wubu_ball_ssm_central_fd_grad(const WuBuBallSsmCfg *cfg,
                                  const WuBuBallSsmParams *params,
                                  const double *x, size_t tokens,
                                  const double *initial_tangent,
                                  const double *target, double fd_eps,
                                  double *grad_x, double *loss_out)
{
    if (!cfg || !params || !x || !target || !grad_x ||
        tokens == 0u || !(fd_eps > 0.0) ||
        wubu_ball_ssm_cfg_validate(cfg) != 0 ||
        !ssm_params_finite(params, cfg->dim) ||
        !ssm_finite_array(x, tokens * (size_t)cfg->dim) ||
        !ssm_finite_array(target, tokens * (size_t)cfg->dim)) return -1;
    size_t count = tokens * (size_t)cfg->dim;
    double *work = (double *)calloc(count, sizeof(double));
    if (!work) return -1;
    for (size_t index = 0; index < count; index++) work[index] = x[index];
    double base_loss = 0.0;
    int status = ssm_objective(cfg, params, work, tokens, initial_tangent,
                               target, &base_loss);
    for (size_t index = 0; index < count && status == 0; index++) {
        double original = work[index];
        double plus_loss = 0.0;
        double minus_loss = 0.0;
        work[index] = original + fd_eps;
        status = ssm_objective(cfg, params, work, tokens, initial_tangent,
                               target, &plus_loss);
        work[index] = original - fd_eps;
        if (status == 0) {
            status = ssm_objective(cfg, params, work, tokens, initial_tangent,
                                   target, &minus_loss);
        }
        work[index] = original;
        if (status == 0) {
            grad_x[index] = (plus_loss - minus_loss) / (2.0 * fd_eps);
        }
    }
    if (status == 0 && loss_out) *loss_out = base_loss;
    free(work);
    return status;
}

double wubu_ball_ssm_deltanet_spectral_radius(double beta)
{
    if (!isfinite(beta) || beta < 0.0 || beta > 1.0) return -1.0;
    return fabs(1.0 - beta);
}

int wubu_ball_ssm_deltanet_gated_step(const WuBuBallSsmCfg *cfg,
                                      double *ball_state,
                                      const double *ball_target,
                                      double beta, double forget)
{
    if (!cfg || !ball_state || !ball_target ||
        !isfinite(beta) || !(beta >= 0.0 && beta <= 1.0) ||
        !isfinite(forget) || !(forget >= 0.0 && forget <= 1.0) ||
        wubu_ball_ssm_cfg_validate(cfg) != 0 ||
        !ssm_finite_array(ball_state, cfg->dim) ||
        !ssm_finite_array(ball_target, cfg->dim)) return SSM_ERR_INVALID;
    if (forget * fabs(1.0 - beta) > 1.0 + cfg->eps) return SSM_ERR_DIVERGED;
    size_t dim = (size_t)cfg->dim;
    double *state_tangent = (double *)calloc(dim, sizeof(double));
    double *target_tangent = (double *)calloc(dim, sizeof(double));
    double *output_ball = (double *)calloc(dim, sizeof(double));
    if (!state_tangent || !target_tangent || !output_ball) {
        free(state_tangent);
        free(target_tangent);
        free(output_ball);
        return SSM_ERR_OVERFLOW;
    }
    int status = wubu_ball_ssm_log0(cfg, ball_state, state_tangent);
    if (status == 0) {
        status = wubu_ball_ssm_log0(cfg, ball_target, target_tangent);
    }
    if (status == 0) {
        for (size_t index = 0; index < dim; index++) {
            double previous = forget * state_tangent[index];
            state_tangent[index] = previous +
                beta * (target_tangent[index] - previous);
        }
        double zeroed = 0.0;
        if (ssm_clamp_tangent_norm(cfg, state_tangent, &zeroed) < 0.0) {
            status = SSM_ERR_NONFINITE;
        }
    }
    if (status == 0) status = wubu_ball_ssm_exp0(cfg, state_tangent,
                                                output_ball);
    if (status == 0) memcpy(ball_state, output_ball, dim * sizeof(double));
    free(state_tangent);
    free(target_tangent);
    free(output_ball);
    return status;
}

int wubu_ball_ssm_deltanet_step(const WuBuBallSsmCfg *cfg,
                                double *ball_state,
                                const double *ball_target, double beta)
{
    return wubu_ball_ssm_deltanet_gated_step(cfg, ball_state, ball_target,
                                             beta, 1.0);
}

double wubu_ball_ssm_householder_spectral_radius(const WuBuBallSsmCfg *cfg,
                                                 double gate)
{
    if (!cfg || wubu_ball_ssm_cfg_validate(cfg) != 0 || !isfinite(gate) ||
        gate < 0.0 || gate > 2.0) return -1.0;
    double reflected = fabs(1.0 - gate);
    return reflected > 1.0 ? reflected : 1.0;
}

int wubu_ball_ssm_householder_reflect(const WuBuBallSsmCfg *cfg,
                                      const double *normal_tangent,
                                      const double *in_tangent,
                                      double gate, double *out_tangent)
{
    if (!cfg || !normal_tangent || !in_tangent || !out_tangent ||
        !(gate >= 0.0 && gate <= 2.0) || !isfinite(gate) ||
        wubu_ball_ssm_cfg_validate(cfg) != 0 ||
        !ssm_finite_array(normal_tangent, cfg->dim) ||
        !ssm_finite_array(in_tangent, cfg->dim)) return SSM_ERR_INVALID;
    size_t dim = (size_t)cfg->dim;
    double normal_norm = ssm_norm(normal_tangent, dim);
    if (!(normal_norm > cfg->eps)) return SSM_ERR_INVALID;
    double *unit = (double *)malloc(dim * sizeof(double));
    double *temporary = (double *)malloc(dim * sizeof(double));
    if (!unit || !temporary) {
        free(unit);
        free(temporary);
        return SSM_ERR_OVERFLOW;
    }
    double dot = 0.0;
    for (size_t index = 0; index < dim; index++) {
        unit[index] = normal_tangent[index] / normal_norm;
        dot += unit[index] * in_tangent[index];
    }
    for (size_t index = 0; index < dim; index++) {
        temporary[index] = in_tangent[index] - gate * dot * unit[index];
    }
    if (!ssm_finite_array(temporary, dim)) {
        free(unit);
        free(temporary);
        return SSM_ERR_NONFINITE;
    }
    memcpy(out_tangent, temporary, dim * sizeof(double));
    free(unit);
    free(temporary);
    return SSM_STATUS_OK;
}

int wubu_ball_ssm_householder_state_gated(const WuBuBallSsmCfg *cfg,
                                          double *state, size_t rows, size_t cols,
                                          const double *normal_tangent,
                                          double gate, double forget)
{
    if (!cfg || !state || !normal_tangent || rows == 0u || cols == 0u ||
        !(gate >= 0.0 && gate <= 2.0) || !isfinite(gate) ||
        !isfinite(forget) || !(forget >= 0.0 && forget <= 1.0) ||
        wubu_ball_ssm_cfg_validate(cfg) != 0 ||
        rows != (size_t)cfg->dim ||
        !ssm_finite_array(normal_tangent, rows)) return SSM_ERR_INVALID;
    size_t span = 0u;
    if (ssm_checked_span(rows, cols, &span) != 0) return SSM_ERR_OVERFLOW;
    if (!ssm_finite_array(state, span)) return SSM_ERR_INVALID;
    double normal_norm = ssm_norm(normal_tangent, rows);
    if (!(normal_norm > cfg->eps)) return SSM_ERR_INVALID;
    if (forget * wubu_ball_ssm_householder_spectral_radius(cfg, gate) >
        1.0 + cfg->eps) return SSM_ERR_DIVERGED;
    double *unit = (double *)malloc(rows * sizeof(double));
    double *column = (double *)malloc(rows * sizeof(double));
    if (!unit || !column) {
        free(unit);
        free(column);
        return SSM_ERR_OVERFLOW;
    }
    for (size_t row = 0; row < rows; row++) {
        unit[row] = normal_tangent[row] / normal_norm;
    }
    for (size_t col = 0; col < cols; col++) {
        double dot = 0.0;
        for (size_t row = 0; row < rows; row++) {
            column[row] = forget * state[row * cols + col];
            dot += unit[row] * column[row];
        }
        for (size_t row = 0; row < rows; row++) {
            column[row] -= gate * dot * unit[row];
        }
        if (ssm_clamp_tangent_norm(cfg, column, NULL) < 0.0) {
            free(unit);
            free(column);
            return SSM_ERR_NONFINITE;
        }
        for (size_t row = 0; row < rows; row++) {
            state[row * cols + col] = column[row];
        }
    }
    free(unit);
    free(column);
    return SSM_STATUS_OK;
}

int wubu_ball_ssm_householder_state(const WuBuBallSsmCfg *cfg,
                                    double *state, size_t rows, size_t cols,
                                    const double *normal_tangent, double gate)
{
    return wubu_ball_ssm_householder_state_gated(cfg, state, rows, cols,
                                                 normal_tangent, gate, 1.0);
}

double wubu_ball_ssm_rope_frequency(const WuBuBallSsmCfg *cfg,
                                    uint32_t pair, uint32_t pairs)
{
    if (!cfg || pairs == 0u || pair >= pairs ||
        wubu_ball_ssm_cfg_validate(cfg) != 0) return -1.0;
    double dimension = 2.0 * (double)pairs;
    double base_frequency = pow(cfg->rope_base,
                                -2.0 * (double)pair / dimension);
    double ntk_exponent = pairs > 1u
        ? 2.0 * (double)pair / (dimension - 2.0)
        : 0.0;
    double ntk_frequency = base_frequency *
                           pow(cfg->ntk_scale, -ntk_exponent);
    double context_scale = cfg->max_context / cfg->train_context;
    if (context_scale < 1.0) context_scale = 1.0;
    double interpolated_frequency = base_frequency / context_scale;
    double wavelength = 2.0 * ssm_pi() / base_frequency;
    double ramp = ssm_smoothstep(cfg->yarn_beta_slow,
                                 cfg->yarn_beta_fast, wavelength) *
                  cfg->yarn_extrapolation;
    return ntk_frequency * (1.0 - ramp) +
           interpolated_frequency * ramp;
}

int wubu_ball_ssm_gyrorope_tangent(const WuBuBallSsmCfg *cfg,
                                   const double *in_tangent, uint64_t position,
                                   double *out_tangent)
{
    if (!cfg || !in_tangent || !out_tangent ||
        wubu_ball_ssm_cfg_validate(cfg) != 0 ||
        !ssm_finite_array(in_tangent, cfg->dim)) return -1;
    size_t dim = (size_t)cfg->dim;
    uint32_t pairs = (uint32_t)(dim / 2u);
    double *temporary = (double *)malloc(dim * sizeof(double));
    if (!temporary) return -1;
    if (pairs == 0u) {
        memcpy(temporary, in_tangent, dim * sizeof(double));
    } else {
        double period = 2.0 * ssm_pi();
        for (uint32_t pair = 0; pair < pairs; pair++) {
            double frequency = wubu_ball_ssm_rope_frequency(cfg, pair, pairs);
            double angle = remainder((double)position * frequency, period);
            double cosine = cos(angle);
            double sine = sin(angle);
            double first = in_tangent[2u * pair];
            double second = in_tangent[2u * pair + 1u];
            temporary[2u * pair] = first * cosine - second * sine;
            temporary[2u * pair + 1u] = first * sine + second * cosine;
        }
        if ((dim & 1u) != 0u) temporary[dim - 1u] = in_tangent[dim - 1u];
    }
    memcpy(out_tangent, temporary, dim * sizeof(double));
    free(temporary);
    return 0;
}

int wubu_ball_ssm_gyrorope_ball(const WuBuBallSsmCfg *cfg,
                                const double *in_ball, uint64_t position,
                                double *out_ball)
{
    if (!cfg || !in_ball || !out_ball ||
        wubu_ball_ssm_cfg_validate(cfg) != 0 ||
        !ssm_finite_array(in_ball, cfg->dim)) return -1;
    size_t dim = (size_t)cfg->dim;
    double *tangent = (double *)calloc(dim, sizeof(double));
    double *rotated = (double *)calloc(dim, sizeof(double));
    double *result = (double *)calloc(dim, sizeof(double));
    if (!tangent || !rotated || !result) {
        free(tangent);
        free(rotated);
        free(result);
        return -1;
    }
    int status = wubu_ball_ssm_log0(cfg, in_ball, tangent);
    if (status == 0) {
        status = wubu_ball_ssm_gyrorope_tangent(cfg, tangent, position,
                                                rotated);
    }
    if (status == 0) status = wubu_ball_ssm_exp0(cfg, rotated, result);
    if (status == 0) memcpy(out_ball, result, dim * sizeof(double));
    free(tangent);
    free(rotated);
    free(result);
    return status;
}

int wubu_ball_ssm_local_attention(const WuBuBallSsmCfg *cfg,
                                  const double *x, size_t tokens,
                                  double *out)
{
    if (!cfg || !x || !out || tokens == 0u ||
        wubu_ball_ssm_cfg_validate(cfg) != 0) return SSM_ERR_INVALID;
    size_t span = 0u;
    if (!ssm_span_within_capacity(cfg, tokens, &span)) {
        return SSM_ERR_OVERFLOW;
    }
    if (!ssm_finite_array(x, span)) return SSM_ERR_INVALID;
    size_t dim = (size_t)cfg->dim;
    size_t capacity = cfg->attention_window;
    if (capacity > tokens) capacity = tokens;
    double *scores = (double *)malloc(capacity * sizeof(double));
    double *result = (double *)malloc(dim * sizeof(double));
    if (!scores || !result) {
        free(scores);
        free(result);
        return SSM_ERR_OVERFLOW;
    }
    double scale = 1.0 /
        (sqrt((double)dim) * cfg->attention_temperature);
    int status = SSM_STATUS_OK;
    for (size_t token = 0; token < tokens && status == 0; token++) {
        size_t window = (size_t)cfg->attention_window;
        if (window > token + 1u) window = token + 1u;
        size_t start = token + 1u - window;
        const double *query = x + token * dim;
        double maximum = cfg->attention_sink;
        for (size_t offset = 0; offset < window; offset++) {
            const double *key = x + (start + offset) * dim;
            double dot = 0.0;
            for (size_t index = 0; index < dim; index++) {
                dot += query[index] * key[index];
            }
            scores[offset] = dot * scale;
            if (!isfinite(scores[offset])) {
                status = SSM_ERR_NONFINITE;
                break;
            }
            if (scores[offset] > maximum) maximum = scores[offset];
        }
        if (status != 0) break;
        double denominator = exp(cfg->attention_sink - maximum);
        if (!(denominator > cfg->eps) || !isfinite(denominator)) {
            status = SSM_ERR_NONFINITE;
            break;
        }
        memset(result, 0, dim * sizeof(double));
        for (size_t offset = 0; offset < window; offset++) {
            double weight = exp(scores[offset] - maximum);
            denominator += weight;
            const double *value = x + (start + offset) * dim;
            for (size_t index = 0; index < dim; index++) {
                result[index] += weight * value[index];
            }
        }
        if (!(denominator > cfg->eps) || !isfinite(denominator)) {
            status = SSM_ERR_NONFINITE;
            break;
        }
        for (size_t index = 0; index < dim; index++) {
            out[token * dim + index] = result[index] / denominator;
        }
        if (!ssm_finite_array(out + token * dim, dim)) {
            status = SSM_ERR_NONFINITE;
        }
    }
    free(scores);
    free(result);
    return status;
}

/* Attention is usable only while every value stays finite and inside the
 * configured tangent envelope.  The hybrid path falls back to the pure
 * recurrent branch when this fails, which keeps long-context runs stable. */
static int ssm_attention_is_stable(const WuBuBallSsmCfg *cfg,
                                   const double *attention, size_t count)
{
    if (!attention) return 0;
    for (size_t index = 0; index < count; index++) {
        if (!isfinite(attention[index])) return 0;
        if (fabs(attention[index]) > cfg->state_clip) return 0;
    }
    return 1;
}

int wubu_ball_ssm_hybrid_forward(const WuBuBallSsmCfg *cfg,
                                 const WuBuBallSsmParams *params,
                                 const double *x, size_t tokens,
                                 WuBuBallSsmState *state, double *out)
{
    if (!cfg || !params || !x || !out || !state || tokens == 0u ||
        !state->tangent || state->dim != cfg->dim ||
        wubu_ball_ssm_cfg_validate(cfg) != 0) return SSM_ERR_INVALID;
    size_t span = 0u;
    if (!ssm_span_within_capacity(cfg, tokens, &span)) {
        return SSM_ERR_OVERFLOW;
    }
    if (!ssm_params_finite(params, cfg->dim) ||
        !ssm_finite_array(x, span)) return SSM_ERR_INVALID;
    size_t dim = (size_t)cfg->dim;
    double *attention = (double *)malloc(span * sizeof(double));
    double *ssm_output = (double *)malloc(dim * sizeof(double));
    if (!attention || !ssm_output) {
        free(attention);
        free(ssm_output);
        return SSM_ERR_OVERFLOW;
    }
    int status = wubu_ball_ssm_local_attention(cfg, x, tokens, attention);
    double mix = cfg->attention_mix;
    if (status != 0 || !ssm_attention_is_stable(cfg, attention, span)) {
        /* Stable-hybrid fallback: drop the local-attention branch. */
        mix = 0.0;
        status = SSM_STATUS_OK;
    }
    for (size_t token = 0; token < tokens && status == 0; token++) {
        status = wubu_ball_ssm_step(cfg, params, state,
                                    x + token * dim, ssm_output);
        if (status == 0) {
            double *destination = out + token * dim;
            for (size_t index = 0; index < dim; index++) {
                double recurrent = ssm_output[index];
                double local = attention[token * dim + index];
                destination[index] =
                    (1.0 - mix) * recurrent + mix * local;
            }
            if (ssm_clamp_tangent_norm(cfg, destination, NULL) < 0.0) {
                status = SSM_ERR_NONFINITE;
            }
        }
    }
    free(attention);
    free(ssm_output);
    return status;
}

int wubu_ball_ssm_stream_benchmark(const WuBuBallSsmCfg *cfg,
                                   const WuBuBallSsmParams *params,
                                   const double *x, size_t tokens,
                                   size_t repeats,
                                   WuBuBallSsmBenchReport *report)
{
    if (!cfg || !params || !x || !report || tokens == 0u || repeats == 0u ||
        wubu_ball_ssm_cfg_validate(cfg) != 0) return SSM_ERR_INVALID;
    size_t span = 0u;
    if (!ssm_span_within_capacity(cfg, tokens, &span)) {
        return SSM_ERR_OVERFLOW;
    }
    if (!ssm_params_finite(params, cfg->dim) ||
        !ssm_finite_array(x, span)) return SSM_ERR_INVALID;
    if (repeats > SIZE_MAX / tokens) return SSM_ERR_OVERFLOW;
    WuBuBallSsmState state;
    if (wubu_ball_ssm_state_init(&state, cfg) != 0) return SSM_ERR_OVERFLOW;
    clock_t start = clock();
    int status = 0;
    for (size_t repeat = 0; repeat < repeats && status == 0; repeat++) {
        wubu_ball_ssm_state_reset(&state, cfg);
        for (size_t token = 0; token < tokens; token++) {
            status = wubu_ball_ssm_step(cfg, params, &state,
                                        x + token * (size_t)cfg->dim, NULL);
            if (status != 0) break;
        }
    }
    clock_t finish = clock();
    if (status == 0) {
        double elapsed = (double)(finish - start) / (double)CLOCKS_PER_SEC;
        if (elapsed <= 0.0) elapsed = 1.0 / (double)CLOCKS_PER_SEC;
        report->elapsed_seconds = elapsed;
        report->tokens = tokens * repeats;
        report->tokens_per_second = (double)report->tokens / elapsed;
        report->state_bytes = wubu_ball_ssm_state_bytes(cfg);
    }
    wubu_ball_ssm_state_free(&state);
    return status;
}

/* ---- Long-context diagnostics ------------------------------------------ */

typedef struct {
    size_t tokens;
    size_t state_bytes;
    double state_norm;
    double state_drift;
    double position_angle;
    double elapsed_seconds;
} WuBuBallSsmContextPoint;

static void ssm_sweep_input(const WuBuBallSsmCfg *cfg, size_t token,
                            uint32_t index, double *value)
{
    /* Bounded, eventually periodic drive so the state converges to a known
     * steady orbit; long-context drift then measures numerical rather than
     * phase-sampling error. */
    double amplitude = cfg->state_clip / (double)(cfg->dim + 1u);
    double phase = 0.23 * (double)(index + 1u) +
                   0.13 * (double)(token & 1u);
    *value = amplitude * sin(phase);
}

/* Streaming context-length sweep.  Feed one synthetic token stream through the
 * O(1)-memory recurrence, recording state size, tangent norm, drift against
 * the first checkpoint, and the accumulated rotary angle at every checkpoint.
 * memory is constant for the whole sweep: only the recurrent state and one
 * input row are allocated regardless of the longest length. */
int wubu_ball_ssm_context_sweep(const WuBuBallSsmCfg *cfg,
                                const WuBuBallSsmParams *params,
                                const size_t *lengths, size_t length_count,
                                WuBuBallSsmContextPoint *points)
{
    if (!cfg || !params || !lengths || !points || length_count == 0u ||
        wubu_ball_ssm_cfg_validate(cfg) != 0 ||
        !ssm_params_finite(params, cfg->dim)) return SSM_ERR_INVALID;
    size_t longest = 0u;
    for (size_t item = 0; item < length_count; item++) {
        if (lengths[item] == 0u) return SSM_ERR_INVALID;
        if (item > 0u && lengths[item] < lengths[item - 1u]) {
            return SSM_ERR_INVALID;
        }
        if (lengths[item] > longest) longest = lengths[item];
    }
    if (!ssm_capacity_ok(cfg, longest)) return SSM_ERR_OVERFLOW;
    size_t total_bytes = wubu_ball_ssm_state_bytes(cfg);
    if (total_bytes == 0u) return SSM_ERR_INVALID;
    WuBuBallSsmState state;
    if (wubu_ball_ssm_state_init(&state, cfg) != 0) return SSM_ERR_OVERFLOW;
    double *row = (double *)malloc((size_t)cfg->dim * sizeof(double));
    if (!row) {
        wubu_ball_ssm_state_free(&state);
        return SSM_ERR_OVERFLOW;
    }
    uint32_t pairs = (uint32_t)((size_t)cfg->dim / 2u);
    double frequency = pairs > 0u
        ? wubu_ball_ssm_rope_frequency(cfg, 0u, pairs)
        : 0.0;
    clock_t start = clock();
    size_t next = 0u;
    double baseline = 0.0;
    int status = SSM_STATUS_OK;
    for (size_t token = 0; token < longest && status == 0; token++) {
        for (uint32_t index = 0; index < cfg->dim; index++) {
            ssm_sweep_input(cfg, token, index, row + index);
        }
        status = wubu_ball_ssm_step(cfg, params, &state, row, NULL);
        while (status == 0 && next < length_count &&
               lengths[next] == token + 1u) {
            clock_t now = clock();
            double elapsed = (double)(now - start) / (double)CLOCKS_PER_SEC;
            if (elapsed < 0.0) elapsed = 0.0;
            points[next].tokens = lengths[next];
            points[next].state_bytes = total_bytes;
            points[next].state_norm = state.norm;
            points[next].elapsed_seconds = elapsed;
            if (next == 0u) baseline = state.norm;
            double scale = baseline > cfg->eps ? baseline : 1.0;
            points[next].state_drift = fabs(state.norm - baseline) / scale;
            points[next].position_angle =
                (double)(lengths[next] - 1u) * frequency;
            next++;
        }
    }
    free(row);
    wubu_ball_ssm_state_free(&state);
    return status;
}

/* ---- Deterministic in-file self-test suite ----------------------------- */

static WuBuBallSsmCfg ssm_self_test_cfg(uint32_t dim)
{
    WuBuBallSsmCfg cfg;
    wubu_ball_ssm_default_cfg(&cfg, dim);
    cfg.chunk_size = 3u;
    cfg.curvature = 0.75;
    cfg.curvature_min = 0.35;
    cfg.curvature_max = 1.4;
    cfg.max_norm_ratio = 0.82;
    cfg.eps = 1e-12;
    cfg.contraction_min = 0.45;
    cfg.contraction_max = 0.96;
    cfg.decay_min = 0.55;
    cfg.decay_max = 0.97;
    cfg.state_clip = 4.0;
    cfg.output_gain = 0.9;
    cfg.tangent_scale = 0.65;
    cfg.param_init_scale = 0.08;
    cfg.param_init_bias = 0.03;
    cfg.attention_window = 4u;
    cfg.attention_mix = 0.25;
    cfg.attention_temperature = 0.8;
    cfg.attention_sink = 0.2;
    cfg.yarn_beta_fast = 8.0;
    cfg.yarn_beta_slow = 1.0;
    cfg.train_context = 4096.0;
    cfg.max_context = 1048576.0;
    return cfg;
}

static double ssm_self_test_value(size_t token, uint32_t index)
{
    return 0.31 * sin(0.37 * (double)(token + 1u) +
                      0.23 * (double)(index + 1u)) +
           0.11 * cos(0.19 * (double)(token + 2u) -
                      0.41 * (double)(index + 1u));
}

static int ssm_self_test_boundaries(void)
{
    const uint32_t dims[] = {1u, 2u, 3u, 5u, 8u};
    const size_t lengths[] = {1u, 2u, 3u, 7u, 8u, 9u, 31u, 32u, 33u};
    for (size_t dim_index = 0; dim_index < sizeof(dims) / sizeof(dims[0]);
         dim_index++) {
        uint32_t dim = dims[dim_index];
        WuBuBallSsmCfg cfg = ssm_self_test_cfg(dim);
        WuBuBallSsmParamSet set;
        if (wubu_ball_ssm_params_init(&cfg, &set, 17u + dim_index) != 0) {
            return -1;
        }
        WuBuBallSsmParams params = wubu_ball_ssm_params_view(&set);
        for (size_t item = 0; item < sizeof(lengths) / sizeof(lengths[0]);
             item++) {
            size_t tokens = lengths[item];
            size_t span = tokens * (size_t)dim;
            double *raw = (double *)malloc((span + 1u) * sizeof(double));
            double *recurrent = (double *)malloc(span * sizeof(double));
            double *parallel = (double *)malloc(span * sizeof(double));
            double *coeff_a = (double *)malloc(span * sizeof(double));
            double *coeff_u = (double *)malloc(span * sizeof(double));
            double *sequence = (double *)malloc(span * sizeof(double));
            double *brute = (double *)malloc(span * sizeof(double));
            double initial[8] = {0.0};
            double final_scan[8] = {0.0};
            double final_parallel[8] = {0.0};
            if (!raw || !recurrent || !parallel || !coeff_a || !coeff_u ||
                !sequence || !brute) {
                free(raw); free(recurrent); free(parallel);
                free(coeff_a); free(coeff_u); free(sequence); free(brute);
                wubu_ball_ssm_params_free(&set);
                return -1;
            }
            /* Unaligned view: offset the input row by one double. */
            double *x = raw + 1;
            for (size_t token = 0; token < tokens; token++) {
                for (uint32_t index = 0; index < dim; index++) {
                    x[token * dim + index] =
                        ssm_self_test_value(token, index);
                }
            }
            for (uint32_t index = 0; index < dim; index++) {
                initial[index] = 0.05 - 0.01 * (double)index;
            }
            WuBuBallSsmState state;
            if (wubu_ball_ssm_state_init(&state, &cfg) != 0) {
                free(raw); free(recurrent); free(parallel);
                free(coeff_a); free(coeff_u); free(sequence); free(brute);
                wubu_ball_ssm_params_free(&set);
                return -1;
            }
            memcpy(state.tangent, initial, (size_t)dim * sizeof(double));
            int status = wubu_ball_ssm_forward_recurrent(
                &cfg, &params, x, tokens, &state, recurrent);
            if (status == 0) {
                status = wubu_ball_ssm_forward_parallel(
                    &cfg, &params, x, tokens, initial, parallel,
                    final_parallel);
            }
            for (size_t token = 0; token < tokens && status == 0; token++) {
                status = wubu_ball_ssm_affine_coefficients(
                    &cfg, &params, x + token * dim,
                    coeff_a + token * dim, coeff_u + token * dim,
                    NULL, NULL, NULL);
            }
            if (status == 0) {
                status = wubu_ball_ssm_parallel_scan(
                    &cfg, coeff_a, coeff_u, tokens, initial,
                    sequence, final_scan);
            }
            if (status == 0) {
                double running[8];
                for (uint32_t index = 0; index < dim; index++) {
                    running[index] = initial[index];
                }
                for (size_t token = 0; token < tokens; token++) {
                    for (uint32_t index = 0; index < dim; index++) {
                        running[index] =
                            coeff_a[token * dim + index] * running[index] +
                            coeff_u[token * dim + index];
                        brute[token * dim + index] = running[index];
                    }
                }
                if (ssm_max_abs_difference(recurrent, parallel, span) >
                    1e-6) status = SSM_ERR_DIVERGED;
                if (status == 0 &&
                    ssm_max_abs_difference(sequence, brute, span) > 1e-9) {
                    status = SSM_ERR_DIVERGED;
                }
                for (uint32_t index = 0; index < dim && status == 0;
                     index++) {
                    if (fabs(final_scan[index] - final_parallel[index]) >
                        1e-9) status = SSM_ERR_DIVERGED;
                    if (fabs(final_scan[index] - state.tangent[index]) >
                        1e-6) status = SSM_ERR_DIVERGED;
                    if (fabs(final_scan[index] - running[index]) > 1e-9) {
                        status = SSM_ERR_DIVERGED;
                    }
                }
            }
            wubu_ball_ssm_state_free(&state);
            free(raw); free(recurrent); free(parallel);
            free(coeff_a); free(coeff_u); free(sequence); free(brute);
            if (status != 0) {
                wubu_ball_ssm_params_free(&set);
                return -1;
            }
        }
        /* Empty inputs and over-capacity inputs are deterministic errors. */
        double dummy[8] = {0.0};
        if (wubu_ball_ssm_parallel_scan(&cfg, dummy, dummy, 0u,
                                        NULL, NULL, NULL) == 0) {
            wubu_ball_ssm_params_free(&set);
            return -1;
        }
        WuBuBallSsmState empty_state;
        if (wubu_ball_ssm_state_init(&empty_state, &cfg) != 0) {
            wubu_ball_ssm_params_free(&set);
            return -1;
        }
        WuBuBallSsmCfg small = cfg;
        small.train_context = 4.0;
        small.max_context = 4.0;
        double *small_x = (double *)calloc(5u * (size_t)dim, sizeof(double));
        if (!small_x) {
            wubu_ball_ssm_state_free(&empty_state);
            wubu_ball_ssm_params_free(&set);
            return -1;
        }
        int ok = 1;
        if (wubu_ball_ssm_forward_recurrent(&cfg, &params, dummy, 0u,
                                            &empty_state, dummy) == 0) {
            ok = 0;
        }
        if (wubu_ball_ssm_forward_parallel(&cfg, &params, dummy, 0u,
                                           NULL, dummy, NULL) == 0) {
            ok = 0;
        }
        if (wubu_ball_ssm_forward_parallel(&small, &params, small_x, 5u,
                                           NULL, small_x, NULL) !=
            SSM_ERR_OVERFLOW) {
            ok = 0;
        }
        free(small_x);
        wubu_ball_ssm_state_free(&empty_state);
        wubu_ball_ssm_params_free(&set);
        if (!ok) return -1;
    }
    return 0;
}

static int ssm_self_test_oracles(void)
{
    WuBuBallSsmCfg cfg = ssm_self_test_cfg(4u);
    WuBuBallSsmParamSet set;
    if (wubu_ball_ssm_params_init(&cfg, &set, 23u) != 0) return -1;
    const size_t tokens = 64u;
    double *a = (double *)malloc(tokens * cfg.dim * sizeof(double));
    double *u = (double *)malloc(tokens * cfg.dim * sizeof(double));
    double *b = (double *)malloc(tokens * cfg.dim * sizeof(double));
    if (!a || !u || !b) {
        free(a); free(u); free(b);
        wubu_ball_ssm_params_free(&set);
        return -1;
    }
    for (size_t token = 0; token < tokens; token++) {
        for (uint32_t index = 0; index < cfg.dim; index++) {
            a[token * cfg.dim + index] =
                0.62 + 0.03 * (double)(token % 5u) +
                0.01 * (double)index;
            u[token * cfg.dim + index] =
                0.16 * sin(0.41 * (double)(token + 1u) +
                           0.27 * (double)(index + 1u));
            b[token * cfg.dim + index] =
                0.12 * cos(0.31 * (double)(token + 1u) -
                           0.19 * (double)(index + 1u));
        }
    }
    double initial[4] = {0.15, -0.08, 0.03, 0.11};
    double *full = (double *)malloc(tokens * cfg.dim * sizeof(double));
    double *chunked = (double *)malloc(tokens * cfg.dim * sizeof(double));
    double *brute = (double *)malloc(tokens * cfg.dim * sizeof(double));
    if (!full || !chunked || !brute) {
        free(a); free(u); free(b); free(full); free(chunked); free(brute);
        wubu_ball_ssm_params_free(&set);
        return -1;
    }
    double final_full[4], final_chunked[4];
    if (ssm_scan_block(&cfg, a, u, tokens, initial,
                       full, final_full) != 0 ||
        wubu_ball_ssm_parallel_scan(&cfg, a, u, tokens, initial,
                                    chunked, final_chunked) != 0) {
        free(a); free(u); free(b); free(full); free(chunked); free(brute);
        wubu_ball_ssm_params_free(&set);
        return -1;
    }
    double state[4];
    for (uint32_t index = 0; index < cfg.dim; index++) state[index] = initial[index];
    for (size_t token = 0; token < tokens; token++) {
        for (uint32_t index = 0; index < cfg.dim; index++) {
            state[index] = a[token * cfg.dim + index] * state[index] +
                           u[token * cfg.dim + index];
            brute[token * cfg.dim + index] = state[index];
        }
    }
    for (size_t index = 0; index < tokens * cfg.dim; index++) {
        if (fabs(brute[index] - full[index]) > 1e-9) {
            free(a); free(u); free(b); free(full); free(chunked); free(brute);
            wubu_ball_ssm_params_free(&set);
            return -1;
        }
        if (fabs(brute[index] - chunked[index]) > 1e-9) {
            free(a); free(u); free(b); free(full); free(chunked); free(brute);
            wubu_ball_ssm_params_free(&set);
            return -1;
        }
    }
    /* DeltaNet spectral radius and gated midpoint oracle. */
    for (int step = 0; step <= 20; step++) {
        double beta = 0.05 * (double)step;
        double radius = wubu_ball_ssm_deltanet_spectral_radius(beta);
        if (!(radius >= 0.0 && radius <= 1.0 + cfg.eps)) return -1;
    }
    double state_ball[4], target_ball[4];
    double state_tangent[4] = {0.08, -0.04, 0.03, 0.02};
    double target_tangent[4] = {0.20, 0.05, -0.11, 0.09};
    if (wubu_ball_ssm_exp0(&cfg, state_tangent, state_ball) != 0 ||
        wubu_ball_ssm_exp0(&cfg, target_tangent, target_ball) != 0) return -1;
    memcpy(b, state_ball, sizeof(state_ball));
    if (wubu_ball_ssm_deltanet_gated_step(&cfg, b, target_ball, 0.5, 0.5) != 0) {
        return -1;
    }
    double midpoint[4], midpoint_ball[4];
    for (uint32_t index = 0; index < cfg.dim; index++) {
        midpoint[index] = 0.5 * (0.5 * state_tangent[index] +
                                 target_tangent[index]);
    }
    if (wubu_ball_ssm_exp0(&cfg, midpoint, midpoint_ball) != 0) return -1;
    if (ssm_max_abs_difference(b, midpoint_ball, cfg.dim) > 1e-10) {
        return -1;
    }
    /* Householder spectral radius and involution oracle. */
    double normal[4] = {0.5, -0.5, 0.5, -0.5};
    for (int step = 0; step <= 4; step++) {
        double gate = 0.5 * (double)step;
        double radius = wubu_ball_ssm_householder_spectral_radius(&cfg, gate);
        if (!(radius <= 1.0 + cfg.eps)) return -1;
    }
    double reflected[4], twice[4];
    double input[4] = {0.12, 0.07, -0.04, 0.09};
    if (wubu_ball_ssm_householder_reflect(&cfg, normal, input, 2.0,
                                          reflected) != 0 ||
        wubu_ball_ssm_householder_reflect(&cfg, normal, reflected, 2.0,
                                          twice) != 0) return -1;
    if (ssm_max_abs_difference(twice, input, cfg.dim) > 1e-12) return -1;
    double matrix[8] = {0.10, -0.20, 0.05, 0.15, -0.07, 0.03, 0.01, -0.02};
    double matrix2[8];
    memcpy(matrix2, matrix, sizeof(matrix));
    if (wubu_ball_ssm_householder_state_gated(&cfg, matrix, 4u, 2u,
                                             normal, 1.5, 0.5) != 0) return -1;
    for (size_t index = 0; index < 8u; index++) {
        if (!isfinite(matrix[index])) return -1;
    }
    /* Analytic backward vs central finite difference oracle. */
    {
        WuBuBallSsmCfg fd_cfg = ssm_self_test_cfg(3u);
        WuBuBallSsmParamSet fd_set;
        if (wubu_ball_ssm_params_init(&fd_cfg, &fd_set, 19u) != 0) return -1;
        WuBuBallSsmParams fd_params = wubu_ball_ssm_params_view(&fd_set);
        double x[12], target[12], analytic[12], numeric[12];
        for (size_t token = 0; token < 4u; token++) {
            for (uint32_t index = 0; index < 3u; index++) {
                x[token * 3u + index] =
                    ssm_self_test_value(token, index);
                target[token * 3u + index] =
                    0.25 * ssm_self_test_value(token + 3u, index);
            }
        }
        double start[3] = {0.04, -0.01, 0.02};
        double analytic_loss = 0.0, numeric_loss = 0.0;
        if (wubu_ball_ssm_backward(&fd_cfg, &fd_params, x, 4u, start,
                                   target, analytic, NULL,
                                   &analytic_loss) != 0 ||
            wubu_ball_ssm_central_fd_grad(&fd_cfg, &fd_params, x, 4u, start,
                                          target, 1e-6, numeric,
                                          &numeric_loss) != 0) {
            wubu_ball_ssm_params_free(&fd_set);
            return -1;
        }
        if (ssm_max_abs_difference(analytic, numeric, 12u) > 1e-6) {
            wubu_ball_ssm_params_free(&fd_set);
            return -1;
        }
        wubu_ball_ssm_params_free(&fd_set);
    }
    free(a); free(u); free(b); free(full); free(chunked); free(brute);
    wubu_ball_ssm_params_free(&set);
    return 0;
}

static int ssm_self_test_fuzz(void)
{
    uint64_t random_state = 0x9e3779b97f4a7c15ULL;
    const uint32_t dims[] = {1u, 2u, 3u, 4u, 5u, 7u};
    const double scales[] = {0.0, 1e-12, 1.0, 1e6, 1e-6};
    for (size_t iteration = 0; iteration < 1000u; iteration++) {
        uint32_t dim = dims[ssm_random_next(&random_state) %
                            (sizeof(dims) / sizeof(dims[0]))];
        size_t tokens = 1u + (size_t)(ssm_random_next(&random_state) % 48u);
        size_t span = tokens * (size_t)dim;
        double *x = (double *)malloc(span * sizeof(double));
        double *first = (double *)malloc(span * sizeof(double));
        double *second = (double *)malloc(span * sizeof(double));
        if (!x || !first || !second) {
            free(x); free(first); free(second);
            return -1;
        }
        WuBuBallSsmCfg cfg = ssm_self_test_cfg(dim);
        cfg.chunk_size = (uint32_t)(1u +
            ssm_random_next(&random_state) % 7u);
        WuBuBallSsmParamSet set;
        if (wubu_ball_ssm_params_init(&cfg, &set,
                                      1u + (iteration % 31u)) != 0) {
            free(x); free(first); free(second);
            return -1;
        }
        WuBuBallSsmParams params = wubu_ball_ssm_params_view(&set);
        double scale = scales[ssm_random_next(&random_state) %
                              (sizeof(scales) / sizeof(scales[0]))];
        for (size_t index = 0; index < span; index++) {
            double unit = ssm_random_signed(&random_state);
            x[index] = scale * unit;
        }
        WuBuBallSsmState state;
        if (wubu_ball_ssm_state_init(&state, &cfg) != 0) {
            wubu_ball_ssm_params_free(&set);
            free(x); free(first); free(second);
            return -1;
        }
        int status_a = wubu_ball_ssm_forward_recurrent(
            &cfg, &params, x, tokens, &state, first);
        wubu_ball_ssm_state_reset(&state, &cfg);
        int status_b = wubu_ball_ssm_forward_recurrent(
            &cfg, &params, x, tokens, &state, second);
        int ok = 1;
        if (status_a != status_b) ok = 0;
        if (status_a == 0) {
            for (size_t index = 0; index < span; index++) {
                if (!isfinite(first[index]) ||
                    first[index] != second[index]) {
                    ok = 0;
                    break;
                }
            }
            double *parallel = (double *)malloc(span * sizeof(double));
            if (!parallel) ok = 0;
            if (ok && wubu_ball_ssm_forward_parallel(
                          &cfg, &params, x, tokens, NULL, parallel,
                          NULL) != 0) ok = 0;
            if (ok) {
                double tolerance = 1e-5 * (1.0 + scale);
                for (size_t index = 0; index < span; index++) {
                    if (!isfinite(parallel[index]) ||
                        fabs(parallel[index] - first[index]) > tolerance) {
                        ok = 0;
                        break;
                    }
                }
            }
            free(parallel);
        }
        wubu_ball_ssm_state_free(&state);
        wubu_ball_ssm_params_free(&set);
        free(x); free(first); free(second);
        if (!ok) return -1;
    }
    /* Malformed inputs must be rejected deterministically. */
    WuBuBallSsmCfg cfg = ssm_self_test_cfg(3u);
    WuBuBallSsmParamSet set;
    if (wubu_ball_ssm_params_init(&cfg, &set, 5u) != 0) return -1;
    WuBuBallSsmParams params = wubu_ball_ssm_params_view(&set);
    WuBuBallSsmState state;
    if (wubu_ball_ssm_state_init(&state, &cfg) != 0) return -1;
    double bad[3] = {0.1, NAN, 0.2};
    double out[3];
    if (wubu_ball_ssm_step(&cfg, &params, &state, bad, out) !=
        SSM_ERR_INVALID) return -1;
    if (wubu_ball_ssm_parallel_scan(&cfg, bad, bad, 1u, NULL, out, NULL) !=
        SSM_ERR_INVALID) return -1;
    wubu_ball_ssm_state_free(&state);
    wubu_ball_ssm_params_free(&set);
    return 0;
}

static int ssm_self_test_stability(void)
{
    WuBuBallSsmCfg cfg = ssm_self_test_cfg(2u);
    WuBuBallSsmParamSet set;
    if (wubu_ball_ssm_params_init(&cfg, &set, 31u) != 0) return -1;
    WuBuBallSsmParams params = wubu_ball_ssm_params_view(&set);
    WuBuBallSsmState state;
    if (wubu_ball_ssm_state_init(&state, &cfg) != 0) return -1;
    /* 1M-step stream: no divergence, norm stays inside the clip. */
    double max_norm = 0.0;
    int status = SSM_STATUS_OK;
    for (size_t token = 0; token < 1000000u && status == 0; token++) {
        double row[2];
        for (uint32_t index = 0; index < cfg.dim; index++) {
            row[index] = ssm_self_test_value(token, index);
        }
        status = wubu_ball_ssm_step(&cfg, &params, &state, row, NULL);
        if (status == 0 && state.norm > max_norm) max_norm = state.norm;
        if (status == 0 && (!isfinite(state.norm) ||
                            state.norm > cfg.state_clip + 1e-9)) {
            status = SSM_ERR_DIVERGED;
        }
    }
    wubu_ball_ssm_state_free(&state);
    /* Stable-hybrid fallback: attention beyond the tangent envelope is
     * dropped in favour of the recurrent branch. */
    if (status == 0) {
        const size_t tokens = 4u;
        double x[8] = {20.0, -20.0, 20.0, -20.0, 20.0, -20.0, 20.0, -20.0};
        double hybrid[8], recurrent[8];
        WuBuBallSsmCfg fallback_cfg = cfg;
        fallback_cfg.attention_mix = 0.5;
        WuBuBallSsmState hybrid_state, recurrent_state;
        if (wubu_ball_ssm_state_init(&hybrid_state, &fallback_cfg) != 0 ||
            wubu_ball_ssm_state_init(&recurrent_state, &fallback_cfg) != 0) {
            status = SSM_ERR_INVALID;
        } else {
            if (wubu_ball_ssm_hybrid_forward(&fallback_cfg, &params, x,
                                             tokens, &hybrid_state,
                                             hybrid) != 0) {
                status = SSM_ERR_INVALID;
            }
            fallback_cfg.attention_mix = 0.0;
            if (status == 0 &&
                wubu_ball_ssm_forward_recurrent(&fallback_cfg, &params, x,
                                                tokens, &recurrent_state,
                                                recurrent) != 0) {
                status = SSM_ERR_INVALID;
            }
            if (status == 0 &&
                ssm_max_abs_difference(hybrid, recurrent, 8u) > 1e-12) {
                status = SSM_ERR_DIVERGED;
            }
            wubu_ball_ssm_state_free(&hybrid_state);
            wubu_ball_ssm_state_free(&recurrent_state);
        }
    }
    wubu_ball_ssm_params_free(&set);
    (void)max_norm;
    return status == 0 ? 0 : -1;
}

static int ssm_self_test_long_context(void)
{
    WuBuBallSsmCfg cfg = ssm_self_test_cfg(2u);
    cfg.chunk_size = 64u;
    WuBuBallSsmParamSet set;
    if (wubu_ball_ssm_params_init(&cfg, &set, 41u) != 0) return -1;
    WuBuBallSsmParams params = wubu_ball_ssm_params_view(&set);
    const size_t tokens = 65536u;
    size_t span = tokens * (size_t)cfg.dim;
    double *x = (double *)malloc(span * sizeof(double));
    double *recurrent = (double *)malloc(span * sizeof(double));
    double *parallel = (double *)malloc(span * sizeof(double));
    if (!x || !recurrent || !parallel) {
        free(x); free(recurrent); free(parallel);
        wubu_ball_ssm_params_free(&set);
        return -1;
    }
    for (size_t token = 0; token < tokens; token++) {
        for (uint32_t index = 0; index < cfg.dim; index++) {
            x[token * cfg.dim + index] =
                0.05 * ssm_self_test_value(token, index);
        }
    }
    WuBuBallSsmState state;
    if (wubu_ball_ssm_state_init(&state, &cfg) != 0) {
        free(x); free(recurrent); free(parallel);
        wubu_ball_ssm_params_free(&set);
        return -1;
    }
    int status = wubu_ball_ssm_forward_recurrent(&cfg, &params, x, tokens,
                                                 &state, recurrent);
    if (status == 0) {
        status = wubu_ball_ssm_forward_parallel(&cfg, &params, x, tokens,
                                                NULL, parallel, NULL);
    }
    if (status == 0) {
        double error = ssm_max_abs_difference(recurrent, parallel, span);
        if (error > 1e-5) status = SSM_ERR_DIVERGED;
    }
    wubu_ball_ssm_state_free(&state);
    free(x); free(recurrent); free(parallel);

    /* Context-length sweep: fixed memory, RoPE scaling, bounded drift. */
    if (status == 0) {
        WuBuBallSsmCfg sweep_cfg = ssm_self_test_cfg(2u);
        sweep_cfg.contraction_min = 0.95;
        sweep_cfg.contraction_max = 0.98;
        sweep_cfg.decay_min = 0.95;
        sweep_cfg.decay_max = 0.99;
        WuBuBallSsmParamSet sweep_set;
        if (wubu_ball_ssm_params_init(&sweep_cfg, &sweep_set, 43u) != 0) {
            wubu_ball_ssm_params_free(&set);
            return -1;
        }
        WuBuBallSsmParams sweep_params =
            wubu_ball_ssm_params_view(&sweep_set);
        const size_t lengths[3] = {32768u, 131072u, 1048576u};
        WuBuBallSsmContextPoint points[3];
        if (wubu_ball_ssm_context_sweep(&sweep_cfg, &sweep_params, lengths,
                                        3u, points) != 0) {
            wubu_ball_ssm_params_free(&sweep_set);
            wubu_ball_ssm_params_free(&set);
            return -1;
        }
        for (size_t item = 0; item < 3u; item++) {
            if (points[item].state_bytes > 2u * 1024u * 1024u) return -1;
            if (!isfinite(points[item].state_norm) ||
                !isfinite(points[item].state_drift) ||
                !isfinite(points[item].position_angle)) return -1;
            if (points[item].state_drift > 0.05) {
                wubu_ball_ssm_params_free(&sweep_set);
                wubu_ball_ssm_params_free(&set);
                return -1;
            }
        }
        wubu_ball_ssm_params_free(&sweep_set);
    }
    wubu_ball_ssm_params_free(&set);
    return status == 0 ? 0 : -1;
}

int wubu_ball_ssm_self_test(void)
{
    if (ssm_self_test_boundaries() != 0) return -1;
    if (ssm_self_test_oracles() != 0) return -1;
    if (ssm_self_test_fuzz() != 0) return -1;
    if (ssm_self_test_stability() != 0) return -1;
    if (ssm_self_test_long_context() != 0) return -1;
    return 0;
}
