/*
 * test_ball_ssm.c -- Numerical and behavioral regression suite for the
 * hyperbolic state-space and hybrid recurrent-attention module.
 */
#include "wubu_ball_ssm.h"
#include "wubu_model.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* Throughput is only meaningful in an optimized build: ASan/UBSan runs are
 * intentionally slow, so the 1M tok/s gate is compiled out there. */
#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_UNDEFINED__)
#define WUBU_BALL_SSM_PERF_GATE 0
#else
#define WUBU_BALL_SSM_PERF_GATE 1
#endif

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(condition, fmt, ...) do { \
    if (condition) { \
        g_pass++; \
    } else { \
        g_fail++; \
        fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", \
                __FILE__, __LINE__, ##__VA_ARGS__); \
    } \
} while (0)

#define CHECK_CLOSE(actual, expected, tolerance, label) do { \
    double check_actual = (actual); \
    double check_expected = (expected); \
    double check_error = fabs(check_actual - check_expected); \
    CHECK(check_error <= (tolerance), \
          "%s actual=%.12g expected=%.12g err=%.3e tol=%.3e", \
          (label), check_actual, check_expected, check_error, \
          (double)(tolerance)); \
} while (0)

static double vector_norm(const double *values, uint32_t dim)
{
    double sum = 0.0;
    for (uint32_t index = 0; index < dim; index++) {
        sum += values[index] * values[index];
    }
    return sqrt(sum);
}

static double vector_max_abs_difference(const double *left,
                                        const double *right, size_t count)
{
    double maximum = 0.0;
    for (size_t index = 0; index < count; index++) {
        double difference = fabs(left[index] - right[index]);
        if (difference > maximum) maximum = difference;
    }
    return maximum;
}

static double all_finite(const double *values, size_t count)
{
    for (size_t index = 0; index < count; index++) {
        if (!isfinite(values[index])) return 0.0;
    }
    return 1.0;
}

static WuBuBallSsmCfg make_cfg(uint32_t dim)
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
    cfg.rope_base = 10000.0;
    cfg.ntk_scale = 1.0;
    cfg.yarn_extrapolation = 1.0;
    cfg.yarn_beta_fast = 8.0;
    cfg.yarn_beta_slow = 1.0;
    cfg.train_context = 4096.0;
    cfg.max_context = 1000000.0;
    return cfg;
}

static void fill_input(double *x, size_t tokens, uint32_t dim, double phase)
{
    for (size_t token = 0; token < tokens; token++) {
        for (uint32_t index = 0; index < dim; index++) {
            x[token * dim + index] =
                0.31 * sin(0.37 * (double)(token + 1u) +
                           0.23 * (double)(index + 1u) + phase) +
                0.11 * cos(0.19 * (double)(token + 2u) -
                           0.41 * (double)(index + 1u));
        }
    }
}

static void test_geometry_exp0(void)
{
    printf("[Test 1] Poincare exp0 bounded mapping\n");
    WuBuBallSsmCfg cfg = make_cfg(4u);
    double tangent[4] = {0.12, -0.23, 0.31, 0.07};
    double ball[4] = {0.0};
    CHECK(wubu_ball_ssm_exp0(&cfg, tangent, ball) == 0, "exp0 succeeds");
    double radius = sqrt(cfg.curvature) * vector_norm(ball, cfg.dim);
    CHECK(radius <= cfg.max_norm_ratio + 1e-12,
          "exp0 stays interior radius=%.9f", radius);
    double zero_tangent[4] = {0.0};
    double zero_ball[4] = {1.0, 1.0, 1.0, 1.0};
    CHECK(wubu_ball_ssm_exp0(&cfg, zero_tangent, zero_ball) == 0,
          "exp0 zero succeeds");
    CHECK(vector_norm(zero_ball, cfg.dim) < 1e-15,
          "exp0 zero maps to origin");
}

static void test_geometry_log0(void)
{
    printf("[Test 2] Poincare log0 inverse mapping\n");
    WuBuBallSsmCfg cfg = make_cfg(5u);
    double tangent[5] = {0.17, -0.29, 0.11, 0.35, -0.08};
    double ball[5], recovered[5];
    CHECK(wubu_ball_ssm_exp0(&cfg, tangent, ball) == 0, "exp0 succeeds");
    CHECK(wubu_ball_ssm_log0(&cfg, ball, recovered) == 0, "log0 succeeds");
    double error = vector_max_abs_difference(tangent, recovered, cfg.dim);
    CHECK(error < 1e-10, "exp0/log0 roundtrip error=%.3e", error);
}

static void test_geometry_clamp(void)
{
    printf("[Test 3] interior ball clamping\n");
    WuBuBallSsmCfg cfg = make_cfg(3u);
    double ball[3] = {5.0, -7.0, 9.0};
    double original[3] = {5.0, -7.0, 9.0};
    CHECK(wubu_ball_ssm_clamp(&cfg, ball) == 0, "clamp succeeds");
    double radius = sqrt(cfg.curvature) * vector_norm(ball, cfg.dim);
    CHECK_CLOSE(radius, cfg.max_norm_ratio, 1e-10, "clamped radius");
    double dot = 0.0;
    for (uint32_t index = 0; index < cfg.dim; index++) {
        dot += ball[index] * original[index];
    }
    CHECK_CLOSE(dot, vector_norm(ball, cfg.dim) *
                vector_norm(original, cfg.dim), 1e-9,
                "clamp preserves direction");
}

static void test_geometry_distance(void)
{
    printf("[Test 4] geodesic distance symmetry\n");
    WuBuBallSsmCfg cfg = make_cfg(4u);
    double left[4] = {0.06, -0.09, 0.05, 0.02};
    double right[4] = {-0.04, 0.08, 0.03, -0.06};
    double forward = wubu_ball_ssm_distance(&cfg, left, right);
    double reverse = wubu_ball_ssm_distance(&cfg, right, left);
    double self = wubu_ball_ssm_distance(&cfg, left, left);
    CHECK(forward > 0.0, "distance positive");
    CHECK_CLOSE(forward, reverse, 1e-12, "distance symmetry");
    CHECK(fabs(self) < 1e-12, "distance self zero err=%.3e", self);
}

static void test_geometry_mobius(void)
{
    printf("[Test 5] Mobius addition inverse and aliasing\n");
    WuBuBallSsmCfg cfg = make_cfg(4u);
    double point[4] = {0.07, -0.05, 0.04, 0.03};
    double inverse[4] = {-0.07, 0.05, -0.04, -0.03};
    double result[4];
    CHECK(wubu_ball_ssm_mobius_add(&cfg, point, inverse, result) == 0,
          "mobius addition succeeds");
    CHECK(vector_norm(result, cfg.dim) < 1e-10,
          "x (+) (-x) = 0 norm=%.3e", vector_norm(result, cfg.dim));
    double alias[4];
    memcpy(alias, point, sizeof(alias));
    CHECK(wubu_ball_ssm_mobius_add(&cfg, alias, inverse, alias) == 0,
          "mobius addition aliases safely");
    CHECK(vector_max_abs_difference(alias, result, cfg.dim) < 1e-12,
          "aliased mobius matches");
}

static void test_curvature_schedule(void)
{
    printf("[Test 6] curvature annealing schedule\n");
    WuBuBallSsmCfg cfg = make_cfg(3u);
    double start = wubu_ball_ssm_curvature_phase(&cfg, 0.0);
    double middle = wubu_ball_ssm_curvature_phase(&cfg, 0.5);
    double finish = wubu_ball_ssm_curvature_phase(&cfg, 1.0);
    CHECK_CLOSE(start, cfg.curvature_min, 1e-12, "curvature phase zero");
    CHECK_CLOSE(finish, cfg.curvature_max, 1e-12, "curvature phase one");
    CHECK(middle > start && middle < finish,
          "curvature schedule monotone %.9f", middle);
}

static void test_selective_contraction(void)
{
    printf("[Test 7] input-dependent contraction\n");
    WuBuBallSsmCfg cfg = make_cfg(3u);
    WuBuBallSsmParamSet set;
    CHECK(wubu_ball_ssm_params_init(&cfg, &set, 11u) == 0,
          "parameter init succeeds");
    WuBuBallSsmParams params = wubu_ball_ssm_params_view(&set);
    double left_input[3] = {-1.5, 0.2, 1.7};
    double right_input[3] = {1.9, -1.1, -0.8};
    double a[3], u[3], contraction_left[3], contraction_right[3];
    double decay[3], gate[3];
    CHECK(wubu_ball_ssm_affine_coefficients(
              &cfg, &params, left_input, a, u,
              contraction_left, decay, gate) == 0,
          "left coefficients succeed");
    CHECK(wubu_ball_ssm_affine_coefficients(
              &cfg, &params, right_input, a, u,
              contraction_right, decay, gate) == 0,
          "right coefficients succeed");
    CHECK(contraction_left[0] >= cfg.contraction_min &&
          contraction_left[0] <= cfg.contraction_max,
          "contraction remains configured");
    CHECK(fabs(contraction_left[0] - contraction_right[0]) > 1e-5,
          "contraction is input dependent");
    wubu_ball_ssm_params_free(&set);
}

static void test_selective_decay(void)
{
    printf("[Test 8] input-dependent decay\n");
    WuBuBallSsmCfg cfg = make_cfg(3u);
    WuBuBallSsmParamSet set;
    CHECK(wubu_ball_ssm_params_init(&cfg, &set, 12u) == 0,
          "parameter init succeeds");
    WuBuBallSsmParams params = wubu_ball_ssm_params_view(&set);
    double left_input[3] = {-1.3, 0.6, 1.1};
    double right_input[3] = {1.4, -0.9, -0.4};
    double a[3], u[3], contraction[3], decay_left[3], decay_right[3], gate[3];
    CHECK(wubu_ball_ssm_affine_coefficients(
              &cfg, &params, left_input, a, u,
              contraction, decay_left, gate) == 0,
          "left coefficients succeed");
    CHECK(wubu_ball_ssm_affine_coefficients(
              &cfg, &params, right_input, a, u,
              contraction, decay_right, gate) == 0,
          "right coefficients succeed");
    CHECK(decay_left[0] >= cfg.decay_min &&
          decay_left[0] <= cfg.decay_max,
          "decay remains configured");
    CHECK(fabs(decay_left[0] - decay_right[0]) > 1e-5,
          "decay is input dependent");
    wubu_ball_ssm_params_free(&set);
}

static void test_selective_gate(void)
{
    printf("[Test 9] input-dependent recurrent gate\n");
    WuBuBallSsmCfg cfg = make_cfg(3u);
    WuBuBallSsmParamSet set;
    CHECK(wubu_ball_ssm_params_init(&cfg, &set, 13u) == 0,
          "parameter init succeeds");
    WuBuBallSsmParams params = wubu_ball_ssm_params_view(&set);
    double x[3] = {0.8, -0.4, 1.2};
    double a[3], u[3], contraction[3], decay[3], gate[3];
    CHECK(wubu_ball_ssm_affine_coefficients(
              &cfg, &params, x, a, u, contraction, decay, gate) == 0,
          "coefficients succeed");
    for (uint32_t index = 0; index < cfg.dim; index++) {
        CHECK(gate[index] > 0.0 && gate[index] < 1.0,
              "gate bounded index=%u value=%.6f", index, gate[index]);
        CHECK(a[index] >= 0.0 && a[index] <= 1.0,
              "affine contraction bounded index=%u value=%.6f", index, a[index]);
    }
    wubu_ball_ssm_params_free(&set);
}

static void test_selective_recurrence(void)
{
    printf("[Test 10] selective tangent recurrence\n");
    WuBuBallSsmCfg cfg = make_cfg(3u);
    WuBuBallSsmParamSet set;
    WuBuBallSsmState state;
    CHECK(wubu_ball_ssm_params_init(&cfg, &set, 14u) == 0,
          "parameter init succeeds");
    WuBuBallSsmParams params = wubu_ball_ssm_params_view(&set);
    CHECK(wubu_ball_ssm_state_init(&state, &cfg) == 0, "state init succeeds");
    double x[3] = {0.4, -0.7, 0.2};
    double a[3], u[3], out[3];
    CHECK(wubu_ball_ssm_affine_coefficients(
              &cfg, &params, x, a, u, NULL, NULL, NULL) == 0,
          "coefficients succeed");
    CHECK(wubu_ball_ssm_step(&cfg, &params, &state, x, out) == 0,
          "step succeeds");
    double error = vector_max_abs_difference(state.tangent, u, cfg.dim);
    CHECK(error < 1e-14, "first tangent update matches u error=%.3e", error);
    CHECK(state.steps == 1u && state.position == 1u,
          "step counters advance");
    wubu_ball_ssm_state_free(&state);
    wubu_ball_ssm_params_free(&set);
}

static void test_ball_output_projection(void)
{
    printf("[Test 11] bounded Poincare-ball output projection\n");
    WuBuBallSsmCfg cfg = make_cfg(3u);
    WuBuBallSsmParamSet set;
    WuBuBallSsmState state;
    CHECK(wubu_ball_ssm_params_init(&cfg, &set, 15u) == 0,
          "parameter init succeeds");
    WuBuBallSsmParams params = wubu_ball_ssm_params_view(&set);
    CHECK(wubu_ball_ssm_state_init(&state, &cfg) == 0, "state init succeeds");
    state.tangent[0] = 80.0;
    state.tangent[1] = -55.0;
    state.tangent[2] = 35.0;
    double x[3] = {0.0, 0.0, 0.0};
    double out[3];
    CHECK(wubu_ball_ssm_step(&cfg, &params, &state, x, out) == 0,
          "huge state step succeeds");
    double radius = sqrt(cfg.curvature) * vector_norm(out, cfg.dim);
    CHECK(radius <= cfg.max_norm_ratio + 1e-12,
          "projected output interior radius=%.9f", radius);
    CHECK(state.norm > cfg.max_norm_ratio,
          "tangent state retains its chart value");
    wubu_ball_ssm_state_free(&state);
    wubu_ball_ssm_params_free(&set);
}

static void test_parallel_scan(void)
{
    printf("[Test 12] parallel associative scan\n");
    WuBuBallSsmCfg cfg = make_cfg(3u);
    const size_t tokens = 7u;
    double a[21], u[21], sequence[21], final[3];
    double initial[3] = {0.2, -0.1, 0.05};
    for (size_t token = 0; token < tokens; token++) {
        for (uint32_t index = 0; index < cfg.dim; index++) {
            a[token * cfg.dim + index] =
                0.60 + 0.03 * (double)token +
                0.02 * (double)index;
            u[token * cfg.dim + index] =
                0.15 * sin(0.4 * (double)(token + 1u) +
                           0.3 * (double)(index + 1u));
        }
    }
    CHECK(wubu_ball_ssm_parallel_scan(
              &cfg, a, u, tokens, initial, sequence, final) == 0,
          "parallel scan succeeds");
    double reference[3] = {initial[0], initial[1], initial[2]};
    double maximum = 0.0;
    for (size_t token = 0; token < tokens; token++) {
        for (uint32_t index = 0; index < cfg.dim; index++) {
            reference[index] = a[token * cfg.dim + index] * reference[index] +
                               u[token * cfg.dim + index];
            double error = fabs(reference[index] -
                                sequence[token * cfg.dim + index]);
            if (error > maximum) maximum = error;
        }
    }
    CHECK(maximum < 1e-6, "parallel scan matches recurrence err=%.3e < 1e-6",
          maximum);
    CHECK(vector_max_abs_difference(reference, final, cfg.dim) < 1e-6,
          "parallel scan final state matches < 1e-6");
}

static void test_chunk_prefix_carry(void)
{
    printf("[Test 13] chunkwise prefix carry\n");
    WuBuBallSsmCfg cfg = make_cfg(3u);
    const size_t tokens = 8u;
    double x[24], initial[3] = {0.1, 0.0, -0.05};
    double out[24], final_parallel[3], a[24], u[24], sequence[24];
    double final_scan[3];
    fill_input(x, tokens, cfg.dim, 0.2);
    WuBuBallSsmParamSet set;
    CHECK(wubu_ball_ssm_params_init(&cfg, &set, 16u) == 0,
          "parameter init succeeds");
    WuBuBallSsmParams params = wubu_ball_ssm_params_view(&set);
    CHECK(wubu_ball_ssm_forward_parallel(
              &cfg, &params, x, tokens, initial, out, final_parallel) == 0,
          "chunked forward succeeds");
    for (size_t token = 0; token < tokens; token++) {
        CHECK(wubu_ball_ssm_affine_coefficients(
                  &cfg, &params, x + token * cfg.dim,
                  a + token * cfg.dim, u + token * cfg.dim,
                  NULL, NULL, NULL) == 0,
              "coefficient token=%zu", token);
    }
    CHECK(wubu_ball_ssm_parallel_scan(
              &cfg, a, u, tokens, initial, sequence, final_scan) == 0,
          "full scan succeeds");
    CHECK(vector_max_abs_difference(final_parallel, final_scan,
                                    cfg.dim) < 1e-12,
          "chunk carry matches full scan");
    CHECK(all_finite(out, tokens * cfg.dim) > 0.5, "chunk output finite");
    wubu_ball_ssm_params_free(&set);
}

static void test_recurrent_parallel_parity(void)
{
    printf("[Test 14] recurrent versus chunkwise parallel parity\n");
    WuBuBallSsmCfg cfg = make_cfg(4u);
    cfg.chunk_size = 8u;
    const size_t tokens = 1024u;
    double *x = (double *)malloc(tokens * cfg.dim * sizeof(double));
    double *recurrent = (double *)malloc(tokens * cfg.dim * sizeof(double));
    double *parallel = (double *)malloc(tokens * cfg.dim * sizeof(double));
    CHECK(x && recurrent && parallel, "parity buffers allocated");
    if (!x || !recurrent || !parallel) {
        free(x); free(recurrent); free(parallel);
        return;
    }
    fill_input(x, tokens, cfg.dim, 0.45);
    WuBuBallSsmParamSet set;
    WuBuBallSsmState state;
    CHECK(wubu_ball_ssm_params_init(&cfg, &set, 17u) == 0,
          "parameter init succeeds");
    WuBuBallSsmParams params = wubu_ball_ssm_params_view(&set);
    CHECK(wubu_ball_ssm_state_init(&state, &cfg) == 0, "state init succeeds");
    CHECK(wubu_ball_ssm_forward_recurrent(
              &cfg, &params, x, tokens, &state, recurrent) == 0,
          "recurrent forward succeeds");
    CHECK(wubu_ball_ssm_forward_parallel(
              &cfg, &params, x, tokens, NULL, parallel, NULL) == 0,
          "parallel forward succeeds");
    double error = vector_max_abs_difference(recurrent, parallel,
                                             tokens * cfg.dim);
    CHECK(error < 1e-6, "chunk/recurrent parity err=%.3e < 1e-6", error);
    printf("METRIC recurrent_chunk_parity_max_abs=%.12g\n", error);
    printf("METRIC recurrent_chunk_parity_tokens=%zu\n", tokens);
    wubu_ball_ssm_state_free(&state);
    wubu_ball_ssm_params_free(&set);
    free(x);
    free(recurrent);
    free(parallel);
}

/* Long-horizon associative scan versus explicit sequential recurrence. */
static void test_long_horizon_scan_parity(void)
{
    printf("[Test 36] 1024-step associative scan vs sequential recurrence\n");
    WuBuBallSsmCfg cfg = make_cfg(4u);
    const size_t tokens = 1024u;
    const uint32_t dim = cfg.dim;
    double *a = (double *)malloc(tokens * dim * sizeof(double));
    double *u = (double *)malloc(tokens * dim * sizeof(double));
    double *reference = (double *)malloc(tokens * dim * sizeof(double));
    double *sequence = (double *)malloc(tokens * dim * sizeof(double));
    double *final = (double *)malloc(dim * sizeof(double));
    CHECK(a && u && reference && sequence && final, "scan buffers allocated");
    if (!a || !u || !reference || !sequence || !final) {
        free(a); free(u); free(reference); free(sequence); free(final);
        return;
    }
    for (size_t t = 0; t < tokens; t++) {
        for (uint32_t j = 0; j < dim; j++) {
            a[t * dim + j] = 0.70 + 0.02 * (double)(t % 7u) +
                             0.01 * (double)j;
            u[t * dim + j] = 0.12 * sin(0.37 * (double)(t + 1u) +
                                        0.29 * (double)(j + 1u));
        }
    }
    double initial[4] = {0.15, -0.08, 0.03, 0.11};
    double state[4];
    for (uint32_t j = 0; j < dim; j++) state[j] = initial[j];
    for (size_t t = 0; t < tokens; t++) {
        for (uint32_t j = 0; j < dim; j++) {
            state[j] = a[t * dim + j] * state[j] + u[t * dim + j];
            reference[t * dim + j] = state[j];
        }
    }
    CHECK(wubu_ball_ssm_parallel_scan(&cfg, a, u, tokens, initial,
                                      sequence, final) == 0,
          "1024-step parallel scan succeeds");
    double error = vector_max_abs_difference(reference, sequence,
                                             tokens * dim);
    double final_error = vector_max_abs_difference(state, final, dim);
    CHECK(error < 1e-6, "1024-step sequential recurrence err=%.3e < 1e-6",
          error);
    CHECK(final_error < 1e-6,
          "1024-step final state err=%.3e < 1e-6", final_error);
    printf("METRIC parallel_scan_1024_max_abs=%.12g\n", error);
    free(a); free(u); free(reference); free(sequence); free(final);
}

/* Multi-key associative recall across 640 tokens with non-zero distractor
 * tokens and sub-unit decay.  Keys are one-hot slot dimensions; each slot
 * stores a distinct value at its key position while the remaining 636 tokens
 * inject non-zero distractors.  Recall must recover every stored value after
 * real decay (state strictly smaller than the write), reject distractor-only
 * slots, and agree across the recurrent and parallel paths. */
static void test_long_range_recall(void)
{
    printf("[Test 37] multi-key associative recall at 640 tokens (decay < 1)\n");
    const uint32_t dim = 8u;
    const size_t tokens = 640u;
    const uint32_t n_keys = 4u;
    const size_t key_pos[4] = {40u, 180u, 320u, 460u};
    const double key_val[4] = {1.0, 0.8, 0.6, 0.4};
    const double decay = 0.999;

    WuBuBallSsmCfg cfg = make_cfg(dim);
    cfg.contraction_min = 1.0;
    cfg.contraction_max = 1.0;
    cfg.decay_min = decay;
    cfg.decay_max = decay;
    cfg.state_clip = 16.0;

    WuBuBallSsmParamSet set;
    CHECK(wubu_ball_ssm_params_init(&cfg, &set, 4242u) == 0,
          "recall parameter init succeeds");
    for (uint32_t i = 0; i < dim; i++) {
        set.contraction_w[i] = 0.0;
        set.contraction_b[i] = 0.0;
        set.decay_w[i] = 0.0;
        set.decay_b[i] = 0.0;
        set.gate_w[i] = 80.0;
        set.gate_b[i] = -20.0;
        set.in_w[i] = 1.0;
        set.in_b[i] = 0.0;
    }
    WuBuBallSsmParams params = wubu_ball_ssm_params_view(&set);

    double *x = (double *)malloc(tokens * (size_t)dim * sizeof(double));
    double *y = (double *)malloc(tokens * (size_t)dim * sizeof(double));
    double *final_parallel = (double *)malloc((size_t)dim * sizeof(double));
    double *final_recurrent = (double *)malloc((size_t)dim * sizeof(double));
    CHECK(x && y && final_parallel && final_recurrent,
          "recall buffers allocated");
    if (!x || !y || !final_parallel || !final_recurrent) {
        free(x); free(y); free(final_parallel); free(final_recurrent);
        wubu_ball_ssm_params_free(&set);
        return;
    }

    /* Every token carries a non-zero distractor stream. */
    for (size_t t = 0u; t < tokens; t++) {
        for (uint32_t j = 0u; j < dim; j++) {
            x[t * dim + j] = 0.05 * sin(0.37 * (double)(t + 1u) +
                                        1.13 * (double)(j + 1u)) +
                             0.02 * cos(0.19 * (double)(t + 3u) -
                                        0.71 * (double)(j + 1u));
        }
    }
    /* Write each key/value into its own slot at a distinct position. */
    for (uint32_t k = 0u; k < n_keys; k++) {
        x[key_pos[k] * dim + k] = key_val[k];
    }

    WuBuBallSsmState state;
    CHECK(wubu_ball_ssm_state_init(&state, &cfg) == 0, "recall state init");
    CHECK(wubu_ball_ssm_forward_recurrent(&cfg, &params, x, tokens,
                                          &state, y) == 0,
          "recurrent multi-key pass succeeds");
    memcpy(final_recurrent, state.tangent, (size_t)dim * sizeof(double));
    CHECK(wubu_ball_ssm_forward_parallel(&cfg, &params, x, tokens, NULL,
                                         y, final_parallel) == 0,
          "parallel multi-key pass succeeds");

    int recalled = 0;
    int rejected = 0;
    int decayed = 0;
    for (uint32_t k = 0u; k < n_keys; k++) {
        size_t steps_after = tokens - 1u - key_pos[k];
        double retention = pow(decay, (double)steps_after);
        double expected = key_val[k] * retention;
        double got = final_recurrent[k];
        if (fabs(got - expected) <= 0.02 * expected) recalled++;
        if (got < key_val[k] * 0.95 && got > 0.15) decayed++;
    }
    for (uint32_t k = n_keys; k < dim; k++) {
        if (fabs(final_recurrent[k]) < 0.01) rejected++;
    }
    double max_parity = 0.0;
    for (uint32_t j = 0u; j < dim; j++) {
        double d = fabs(final_recurrent[j] - final_parallel[j]);
        if (d > max_parity) max_parity = d;
    }
    CHECK(recalled == (int)n_keys,
          "all %u stored keys recalled within 2%% (%d/%u)", n_keys,
          recalled, n_keys);
    CHECK(decayed == (int)n_keys,
          "sub-unit decay visibly attenuates every key (%d/%u)", decayed,
          n_keys);
    CHECK(rejected == (int)(dim - n_keys),
          "distractor-only slots stay near zero (%d/%u)", rejected,
          dim - n_keys);
    CHECK(max_parity < 1e-9,
          "recurrent/parallel final-state parity (err=%.3e)", max_parity);

    printf("METRIC multi_key_recall=%d/%u\n", recalled, n_keys);
    printf("METRIC multi_key_distractor_slots_rejected=%d/%u\n",
           rejected, dim - n_keys);
    printf("METRIC multi_key_recall_tokens=%zu\n", tokens);
    printf("METRIC multi_key_recall_decay=%.6f\n", decay);

    wubu_ball_ssm_state_free(&state);
    free(x);
    free(y);
    free(final_parallel);
    free(final_recurrent);
    wubu_ball_ssm_params_free(&set);
}

static void test_analytic_backward(void)
{
    printf("[Test 15] reverse-mode analytic backward\n");
    WuBuBallSsmCfg cfg = make_cfg(3u);
    const size_t tokens = 5u;
    double x[15], target[15], grad_x[15], grad_initial[3];
    fill_input(x, tokens, cfg.dim, 0.1);
    fill_input(target, tokens, cfg.dim, 0.9);
    for (size_t index = 0; index < tokens * cfg.dim; index++) {
        target[index] *= 0.3;
    }
    double initial[3] = {0.05, -0.02, 0.01};
    WuBuBallSsmParamSet set;
    CHECK(wubu_ball_ssm_params_init(&cfg, &set, 18u) == 0,
          "parameter init succeeds");
    WuBuBallSsmParams params = wubu_ball_ssm_params_view(&set);
    double loss = -1.0;
    CHECK(wubu_ball_ssm_backward(
              &cfg, &params, x, tokens, initial, target,
              grad_x, grad_initial, &loss) == 0,
          "backward succeeds");
    CHECK(loss >= 0.0 && isfinite(loss), "loss finite=%.9g", loss);
    CHECK(all_finite(grad_x, tokens * cfg.dim) > 0.5,
          "input gradients finite");
    CHECK(all_finite(grad_initial, cfg.dim) > 0.5,
          "initial-state gradients finite");
    double norm = vector_norm(grad_x, (uint32_t)(tokens * cfg.dim));
    CHECK(norm > 1e-8, "input gradient is nontrivial norm=%.9g", norm);
    wubu_ball_ssm_params_free(&set);
}

static void test_central_fd_gradient(void)
{
    printf("[Test 16] analytic versus central finite-difference gradient\n");
    WuBuBallSsmCfg cfg = make_cfg(3u);
    const size_t tokens = 4u;
    double x[12], target[12], analytic[12], finite_difference[12];
    fill_input(x, tokens, cfg.dim, 0.25);
    fill_input(target, tokens, cfg.dim, 0.85);
    for (size_t index = 0; index < tokens * cfg.dim; index++) {
        target[index] *= 0.25;
    }
    double initial[3] = {0.04, -0.01, 0.02};
    WuBuBallSsmParamSet set;
    CHECK(wubu_ball_ssm_params_init(&cfg, &set, 19u) == 0,
          "parameter init succeeds");
    WuBuBallSsmParams params = wubu_ball_ssm_params_view(&set);
    double analytic_loss = 0.0;
    double finite_difference_loss = 0.0;
    CHECK(wubu_ball_ssm_backward(
              &cfg, &params, x, tokens, initial, target,
              analytic, NULL, &analytic_loss) == 0,
          "analytic backward succeeds");
    CHECK(wubu_ball_ssm_central_fd_grad(
              &cfg, &params, x, tokens, initial, target, 1e-6,
              finite_difference, &finite_difference_loss) == 0,
          "central finite-difference succeeds");
    CHECK_CLOSE(analytic_loss, finite_difference_loss, 1e-12,
                "analytic and FD loss");
    double error = vector_max_abs_difference(
        analytic, finite_difference, tokens * cfg.dim);
    CHECK(error < 1e-6, "analytic/FD gradient err=%.3e", error);
    printf("METRIC central_fd_max_abs=%.12g\n", error);
    wubu_ball_ssm_params_free(&set);
}

static double eval_ssm_loss(const WuBuBallSsmCfg *cfg,
                            const WuBuBallSsmParams *params,
                            const double *x, size_t tokens,
                            const double *initial, const double *target)
{
    double *grad_x = (double *)calloc(tokens * (size_t)cfg->dim, sizeof(double));
    if (!grad_x) return NAN;
    double loss = NAN;
    if (wubu_ball_ssm_backward_full(cfg, params, x, tokens, initial, target,
                                    grad_x, NULL, &loss, NULL) != 0) {
        loss = NAN;
    }
    free(grad_x);
    return loss;
}

static void test_param_fd_gradient(void)
{
    printf("[Test 16b] analytic versus central FD parameter gradient\n");
    const uint32_t dim = 3u;
    WuBuBallSsmCfg cfg = make_cfg(dim);
    const size_t tokens = 4u;
    double x[12], target[12];
    fill_input(x, tokens, dim, 0.25);
    fill_input(target, tokens, dim, 0.85);
    for (size_t index = 0; index < tokens * dim; index++) target[index] *= 0.25;
    double initial[3] = {0.04, -0.01, 0.02};
    WuBuBallSsmParamSet set;
    CHECK(wubu_ball_ssm_params_init(&cfg, &set, 23u) == 0,
          "parameter init succeeds");
    WuBuBallSsmParams params = wubu_ball_ssm_params_view(&set);

    double *g[8];
    for (int k = 0; k < 8; k++) g[k] = (double *)calloc(dim, sizeof(double));
    WuBuBallSsmGrad grads;
    grads.contraction_w = g[0];
    grads.contraction_b = g[1];
    grads.decay_w = g[2];
    grads.decay_b = g[3];
    grads.gate_w = g[4];
    grads.gate_b = g[5];
    grads.in_w = g[6];
    grads.in_b = g[7];
    double *grad_x = (double *)calloc(tokens * dim, sizeof(double));
    double loss = 0.0;
    int rc = wubu_ball_ssm_backward_full(&cfg, &params, x, tokens, initial, target,
                                         grad_x, NULL, &loss, &grads);
    CHECK(rc == 0, "backward_full succeeds");

    double *arrays[8] = { set.contraction_w, set.contraction_b,
                          set.decay_w, set.decay_b,
                          set.gate_w, set.gate_b,
                          set.in_w, set.in_b };
    const double eps = 1e-6;
    const size_t idx = 1u;
    double max_error = 0.0;
    for (int k = 0; k < 8; k++) {
        double saved = arrays[k][idx];
        arrays[k][idx] = saved + eps;
        double loss_plus = eval_ssm_loss(&cfg, &params, x, tokens, initial, target);
        arrays[k][idx] = saved - eps;
        double loss_minus = eval_ssm_loss(&cfg, &params, x, tokens, initial, target);
        arrays[k][idx] = saved;
        double numeric = (loss_plus - loss_minus) / (2.0 * eps);
        double error = fabs(numeric - g[k][idx]);
        if (error > max_error) max_error = error;
    }
    CHECK(max_error < 1e-5, "parameter FD max err=%.3e", max_error);
    printf("METRIC ssm_param_fd_max_abs=%.12g\n", max_error);

    for (int k = 0; k < 8; k++) free(g[k]);
    free(grad_x);
    wubu_ball_ssm_params_free(&set);
}

static double nested_loss(const WuBuBallSsmCfg *cfg,
                          const WuBuBallSsmParams *params,
                          const WuBuBallSsmNested *nested,
                          const double *x, size_t tokens,
                          const double *target)
{
    double *out = (double *)calloc(tokens * (size_t)cfg->dim, sizeof(double));
    if (!out) return NAN;
    double loss = NAN;
    if (wubu_ball_ssm_nested_forward(cfg, params, nested, x, tokens, out) == 0) {
        loss = 0.0;
        for (size_t index = 0; index < tokens * (size_t)cfg->dim; index++) {
            double difference = out[index] - target[index];
            loss += 0.5 * difference * difference;
        }
    }
    free(out);
    return loss;
}

/* Independent single-ball reference written directly from the documented
 * recurrence (not a call into wubu_ball_ssm_forward_recurrent). */
static void nested_reference_single_forward(const WuBuBallSsmCfg *cfg,
                                            const WuBuBallSsmParams *params,
                                            double curvature,
                                            const double *x, size_t tokens,
                                            double *out)
{
    double tangent[16];
    double ball[16];
    if (cfg->dim > 16u) return;
    for (uint32_t index = 0; index < cfg->dim; index++) tangent[index] = 0.0;
    double contraction_range = cfg->contraction_max - cfg->contraction_min;
    double decay_range = cfg->decay_max - cfg->decay_min;
    double root = sqrt(curvature);
    for (size_t token = 0; token < tokens; token++) {
        for (uint32_t index = 0; index < cfg->dim; index++) {
            double value = x[token * cfg->dim + index];
            double c_pre = params->contraction_w[index] * value +
                           params->contraction_b[index];
            double d_pre = params->decay_w[index] * value +
                           params->decay_b[index];
            double g_pre = params->gate_w[index] * value +
                           params->gate_b[index];
            double drive = params->in_w[index] * value + params->in_b[index];
            double c_value = cfg->contraction_min +
                             contraction_range / (1.0 + exp(-c_pre));
            double d_value = cfg->decay_min +
                             decay_range / (1.0 + exp(-d_pre));
            double g_value = 1.0 / (1.0 + exp(-g_pre));
            tangent[index] = (c_value * d_value) * tangent[index] +
                             drive * g_value;
        }
        double norm = vector_norm(tangent, cfg->dim);
        if (norm > cfg->state_clip && norm > cfg->eps) {
            double alpha = cfg->state_clip / norm;
            for (uint32_t index = 0; index < cfg->dim; index++) {
                tangent[index] *= alpha;
            }
            norm = cfg->state_clip;
        }
        double scaled_norm = cfg->tangent_scale * norm;
        double factor = (scaled_norm > cfg->eps)
            ? cfg->tangent_scale * tanh(0.5 * root * scaled_norm) /
              (root * scaled_norm)
            : 0.0;
        double ball_norm2 = 0.0;
        for (uint32_t index = 0; index < cfg->dim; index++) {
            ball[index] = tangent[index] * factor;
            ball_norm2 += ball[index] * ball[index];
        }
        double ball_norm = sqrt(ball_norm2);
        double allowed = cfg->max_norm_ratio / root;
        double rescale = (ball_norm > cfg->eps && ball_norm > allowed)
            ? allowed / ball_norm : 1.0;
        for (uint32_t index = 0; index < cfg->dim; index++) {
            out[token * cfg->dim + index] =
                cfg->output_gain * ball[index] * rescale;
        }
    }
}

static void test_nested_multiball(void)
{
    printf("[Test 16c] nested multi-ball chain, gating and analytic backward\n");
    const uint32_t dim = 3u;
    WuBuBallSsmCfg cfg = make_cfg(dim);
    const size_t tokens = 4u;
    double x[12], target[12], grad_x[12], zero_x[12];
    fill_input(x, tokens, dim, 0.2);
    fill_input(target, tokens, dim, 0.7);
    for (size_t index = 0; index < tokens * dim; index++) target[index] *= 0.2;
    WuBuBallSsmParamSet set;
    CHECK(wubu_ball_ssm_params_init(&cfg, &set, 29u) == 0,
          "nested param init succeeds");
    WuBuBallSsmParams params = wubu_ball_ssm_params_view(&set);

    double curv4[4], scale4[4];
    CHECK(wubu_ball_ssm_golden_chain(cfg.curvature, 4u, curv4, scale4) == 0,
          "golden chain K=4 initialises");
    CHECK(wubu_ball_ssm_golden_invariant_check(curv4, scale4, 4u) == 0,
          "golden invariant check accepts constructed chain");
    double broken_scale[4], broken_curv[4];
    memcpy(broken_scale, scale4, sizeof(broken_scale));
    memcpy(broken_curv, curv4, sizeof(broken_curv));
    broken_scale[1] *= 1.0005;
    broken_curv[2] *= 0.9995;
    CHECK(wubu_ball_ssm_golden_invariant_check(curv4, broken_scale, 4u) != 0,
          "golden invariant check rejects mutated scale");
    CHECK(wubu_ball_ssm_golden_invariant_check(broken_curv, scale4, 4u) != 0,
          "golden invariant check rejects mutated curvature");
    CHECK_CLOSE(curv4[1] / curv4[0], 1.6180339887498949, 1e-12,
                "golden chain ratio");
    double curv1[1], scale1[1];
    CHECK(wubu_ball_ssm_golden_chain(cfg.curvature, 1u, curv1, scale1) == 0,
          "golden chain K=1 initialises");
    CHECK_CLOSE(curv1[0], cfg.curvature, 1e-15, "K=1 keeps base curvature");

    double single_out[12], nested_out[12];
    WuBuBallSsmState state;
    CHECK(wubu_ball_ssm_state_init(&state, &cfg) == 0, "state init");
    CHECK(wubu_ball_ssm_forward_recurrent(&cfg, &params, x, tokens, &state,
                                          single_out) == 0,
          "single ball forward");
    wubu_ball_ssm_state_free(&state);
    double gates1[1] = {0.0};
    WuBuBallSsmNested nested1 = {1u, curv1, gates1};
    CHECK(wubu_ball_ssm_nested_forward(&cfg, &params, &nested1, x, tokens,
                                       nested_out) == 0,
          "nested K=1 forward");
    double reference_out[12];
    nested_reference_single_forward(&cfg, &params, curv1[0], x, tokens,
                                    reference_out);
    double k1_ref_diff = vector_max_abs_difference(reference_out, nested_out, 12);
    CHECK(k1_ref_diff <= 1e-12,
          "K=1 nested equals independent reference err=%.3e", k1_ref_diff);
    double k1_diff = vector_max_abs_difference(single_out, nested_out, 12);
    CHECK(k1_diff <= 1e-14, "K=1 nested equals single ball err=%.3e", k1_diff);
    printf("METRIC nested_k1_ref_max_abs=%.12g\n", k1_ref_diff);

    double curv2[2], scale2[2];
    CHECK(wubu_ball_ssm_golden_chain(cfg.curvature, 2u, curv2, scale2) == 0,
          "golden chain K=2 initialises");
    double gates[2] = {0.25, -0.15};
    WuBuBallSsmNested nested = {2u, curv2, gates};
    double grad_curv[2] = {0.0, 0.0};
    double grad_gate[2] = {0.0, 0.0};
    double loss = 0.0;
    CHECK(wubu_ball_ssm_nested_backward_full(
              &cfg, &params, &nested, x, tokens, target, grad_x,
              grad_curv, grad_gate, &loss, NULL) == 0,
          "nested backward succeeds");
    CHECK(isfinite(loss) && loss >= 0.0, "nested loss finite=%.9g", loss);
    double forward_loss = nested_loss(&cfg, &params, &nested, x, tokens, target);
    CHECK_CLOSE(forward_loss, loss, 1e-12, "nested forward/backward loss");

    const double eps = 1e-6;
    double max_x_err = 0.0;
    double numeric_grad_x[12];
    for (size_t index = 0; index < tokens * dim; index++) {
        double saved = x[index];
        x[index] = saved + eps;
        double plus = nested_loss(&cfg, &params, &nested, x, tokens, target);
        x[index] = saved - eps;
        double minus = nested_loss(&cfg, &params, &nested, x, tokens, target);
        x[index] = saved;
        double numeric = (plus - minus) / (2.0 * eps);
        numeric_grad_x[index] = numeric;
        double err = fabs(numeric - grad_x[index]);
        if (err > max_x_err) max_x_err = err;
    }
    CHECK(max_x_err < 1e-6, "nested gradient wrt x err=%.3e", max_x_err);
    /* The FD harness must reject the classic double-tangent-scaling bug: a
     * backward that drops the tangent_scale factor on grad_scaled. */
    double tangent_mutation_err = 0.0;
    for (size_t index = 0; index < tokens * dim; index++) {
        double wrong_grad = grad_x[index] / cfg.tangent_scale;
        double err = fabs(numeric_grad_x[index] - wrong_grad);
        if (err > tangent_mutation_err) tangent_mutation_err = err;
    }
    CHECK(tangent_mutation_err > 1e-4,
          "tangent-scale mutation rejected by FD err=%.3e", tangent_mutation_err);
    printf("METRIC nested_tangent_scale_mutation_err=%.12g\n",
           tangent_mutation_err);

    for (uint32_t k = 0; k < 2u; k++) {
        double saved = curv2[k];
        curv2[k] = saved + eps;
        double plus = nested_loss(&cfg, &params, &nested, x, tokens, target);
        curv2[k] = saved - eps;
        double minus = nested_loss(&cfg, &params, &nested, x, tokens, target);
        curv2[k] = saved;
        double numeric = (plus - minus) / (2.0 * eps);
        CHECK_CLOSE(numeric, grad_curv[k], 1e-5, "nested curvature grad");
    }
    for (uint32_t k = 0; k < 2u; k++) {
        double saved = gates[k];
        gates[k] = saved + eps;
        double plus = nested_loss(&cfg, &params, &nested, x, tokens, target);
        gates[k] = saved - eps;
        double minus = nested_loss(&cfg, &params, &nested, x, tokens, target);
        gates[k] = saved;
        double numeric = (plus - minus) / (2.0 * eps);
        CHECK_CLOSE(numeric, grad_gate[k], 1e-5, "nested gate logit grad");
    }

    double saved_inb[8];
    memcpy(saved_inb, params.in_b, (size_t)dim * sizeof(double));
    memset((double *)params.in_b, 0, (size_t)dim * sizeof(double));
    for (size_t index = 0; index < tokens * dim; index++) zero_x[index] = 0.0;
    /* Zero the affine biases so the recurrence drive is exactly zero; the
     * geometric property under test is exp0(0) = 0 for every ball curvature. */
    double *const biases[4] = {set.contraction_b, set.decay_b, set.gate_b, set.in_b};
    double saved_bias[12];
    for (size_t item = 0; item < 4u; item++) {
        for (uint32_t index = 0; index < dim; index++) {
            saved_bias[item * dim + index] = biases[item][index];
            biases[item][index] = 0.0;
        }
    }
    CHECK(wubu_ball_ssm_nested_forward(&cfg, &params, &nested, zero_x, tokens,
                                       nested_out) == 0,
          "nested zero input forward");
    double zero_max = 0.0;
    for (size_t index = 0; index < tokens * dim; index++) {
        if (fabs(nested_out[index]) > zero_max) zero_max = fabs(nested_out[index]);
    }
    for (size_t item = 0; item < 4u; item++) {
        for (uint32_t index = 0; index < dim; index++) {
            biases[item][index] = saved_bias[item * dim + index];
        }
    }
    CHECK(zero_max <= 1e-15, "nested zero input output vanishes=%.3e", zero_max);
    memcpy((double *)params.in_b, saved_inb, (size_t)dim * sizeof(double));
    CHECK(wubu_ball_ssm_nested_forward(&cfg, &params, &nested, x, tokens,
                                       nested_out) == 0,
          "nested forward");
    double limit = cfg.max_norm_ratio / sqrt(curv2[0]);
    if (cfg.max_norm_ratio / sqrt(curv2[1]) > limit) {
        limit = cfg.max_norm_ratio / sqrt(curv2[1]);
    }
    for (size_t token = 0; token < tokens; token++) {
        double norm = vector_norm(nested_out + token * dim, dim);
        CHECK(norm <= limit + 1e-6, "nested ball boundary norm=%.6g limit=%.6g",
              norm, limit);
    }
    printf("METRIC nested_x_fd_max_abs=%.12g\n", max_x_err);
    wubu_ball_ssm_params_free(&set);
}

static void test_tangent_clipping(void)
{
    printf("[Test 17] tangent state norm clipping\n");
    WuBuBallSsmCfg cfg = make_cfg(3u);
    cfg.state_clip = 2.0;
    double tangent[3] = {3.0, 4.0, 0.0};
    double clipped = wubu_ball_ssm_clip_tangent(&cfg, tangent);
    CHECK_CLOSE(clipped, cfg.state_clip, 1e-12, "clip returns ceiling");
    CHECK_CLOSE(vector_norm(tangent, cfg.dim), cfg.state_clip, 1e-12,
                "clipped norm");
}

static void test_streaming_memory(void)
{
    printf("[Test 18] O(1)-memory streaming state\n");
    WuBuBallSsmCfg cfg = make_cfg(4u);
    WuBuBallSsmParamSet set;
    WuBuBallSsmState state;
    CHECK(wubu_ball_ssm_params_init(&cfg, &set, 20u) == 0,
          "parameter init succeeds");
    WuBuBallSsmParams params = wubu_ball_ssm_params_view(&set);
    CHECK(wubu_ball_ssm_state_init(&state, &cfg) == 0, "state init succeeds");
    size_t expected = sizeof(WuBuBallSsmState) +
                      (size_t)cfg.dim * sizeof(double);
    CHECK(wubu_ball_ssm_state_bytes(&cfg) == expected,
          "state bytes are dimension bounded");
    int stream_status = 0;
    for (size_t token = 0; token < 4096u; token++) {
        double input[4];
        for (uint32_t index = 0; index < cfg.dim; index++) {
            input[index] = 0.05 * sin(0.01 * (double)(token + 1u) +
                                      0.2 * (double)(index + 1u));
        }
        if (wubu_ball_ssm_step(&cfg, &params, &state, input, NULL) != 0) {
            stream_status = -1;
            break;
        }
    }
    CHECK(stream_status == 0, "4096 streaming steps succeed");
    CHECK(state.steps == 4096u, "all streaming tokens processed");
    wubu_ball_ssm_state_free(&state);
    wubu_ball_ssm_params_free(&set);
}

static void test_streaming_equivalence(void)
{
    printf("[Test 19] streaming recurrence equivalence\n");
    WuBuBallSsmCfg cfg = make_cfg(3u);
    const size_t tokens = 9u;
    double x[27], recurrent[27], streamed[27];
    fill_input(x, tokens, cfg.dim, 0.6);
    WuBuBallSsmParamSet set;
    CHECK(wubu_ball_ssm_params_init(&cfg, &set, 21u) == 0,
          "parameter init succeeds");
    WuBuBallSsmParams params = wubu_ball_ssm_params_view(&set);
    WuBuBallSsmState state;
    CHECK(wubu_ball_ssm_state_init(&state, &cfg) == 0, "state init succeeds");
    CHECK(wubu_ball_ssm_forward_recurrent(
              &cfg, &params, x, tokens, &state, recurrent) == 0,
          "recurrent forward succeeds");
    wubu_ball_ssm_state_reset(&state, &cfg);
    for (size_t token = 0; token < tokens; token++) {
        CHECK(wubu_ball_ssm_step(&cfg, &params, &state,
                                 x + token * cfg.dim,
                                 streamed + token * cfg.dim) == 0,
              "stream token=%zu", token);
    }
    double error = vector_max_abs_difference(recurrent, streamed,
                                             tokens * cfg.dim);
    CHECK(error < 1e-12, "stream/recurrent err=%.3e", error);
    printf("METRIC streaming_equivalence_max_abs=%.12g\n", error);
    wubu_ball_ssm_state_free(&state);
    wubu_ball_ssm_params_free(&set);
}

static void test_deltanet_tangent(void)
{
    printf("[Test 20] gated DeltaNet update in tangent space\n");
    WuBuBallSsmCfg cfg = make_cfg(4u);
    double state_tangent[4] = {0.08, -0.04, 0.03, 0.02};
    double target_tangent[4] = {0.20, 0.05, -0.11, 0.09};
    double ball_state[4], ball_target[4], expected_ball[4];
    CHECK(wubu_ball_ssm_exp0(&cfg, state_tangent, ball_state) == 0,
          "state lift succeeds");
    CHECK(wubu_ball_ssm_exp0(&cfg, target_tangent, ball_target) == 0,
          "target lift succeeds");
    CHECK(wubu_ball_ssm_deltanet_step(
              &cfg, ball_state, ball_target, 1.0) == 0,
          "delta step succeeds");
    double error = vector_max_abs_difference(
        ball_state, ball_target, cfg.dim);
    CHECK(error < 1e-10, "beta=1 reaches target err=%.3e", error);

    double half_state[4], half_target[4], midpoint[4], expected[4];
    memcpy(half_state, state_tangent, sizeof(half_state));
    memcpy(half_target, target_tangent, sizeof(half_target));
    for (uint32_t index = 0; index < cfg.dim; index++) {
        midpoint[index] = 0.5 * (half_state[index] + half_target[index]);
    }
    CHECK(wubu_ball_ssm_exp0(&cfg, state_tangent, ball_state) == 0,
          "state re-lift succeeds");
    CHECK(wubu_ball_ssm_exp0(&cfg, target_tangent, ball_target) == 0,
          "target re-lift succeeds");
    CHECK(wubu_ball_ssm_exp0(&cfg, midpoint, expected_ball) == 0,
          "midpoint lift succeeds");
    CHECK(wubu_ball_ssm_deltanet_step(
              &cfg, ball_state, ball_target, 0.5) == 0,
          "half delta step succeeds");
    error = vector_max_abs_difference(ball_state, expected_ball, cfg.dim);
    CHECK(error < 1e-10, "beta=0.5 tangent midpoint err=%.3e", error);
    (void)expected;
}

static void test_householder_reflection(void)
{
    printf("[Test 21] Householder tangent reflection\n");
    WuBuBallSsmCfg cfg = make_cfg(4u);
    double normal[4] = {0.5, -0.5, 0.5, -0.5};
    double input[4] = {0.12, 0.07, -0.04, 0.09};
    double reflected[4], twice[4];
    double original_norm = vector_norm(input, cfg.dim);
    CHECK(wubu_ball_ssm_householder_reflect(
              &cfg, normal, input, 2.0, reflected) == 0,
          "reflection succeeds");
    CHECK_CLOSE(vector_norm(reflected, cfg.dim), original_norm, 1e-12,
                "Householder isometry");
    CHECK(wubu_ball_ssm_householder_reflect(
              &cfg, normal, reflected, 2.0, twice) == 0,
          "second reflection succeeds");
    CHECK(vector_max_abs_difference(twice, input, cfg.dim) < 1e-12,
          "Householder involution");
    double partial[4];
    CHECK(wubu_ball_ssm_householder_reflect(
              &cfg, normal, input, 0.5, partial) == 0,
          "gated reflection succeeds");
    CHECK(vector_max_abs_difference(partial, reflected, cfg.dim) > 1e-3,
          "gated reflection differs");
}

static void test_householder_state(void)
{
    printf("[Test 22] gated Householder matrix-state update\n");
    WuBuBallSsmCfg cfg = make_cfg(3u);
    double normal[3] = {0.3, -0.4, 0.5};
    double state[6] = {
        0.10, -0.20,
        0.05,  0.15,
       -0.07,  0.03
    };
    double original[6];
    memcpy(original, state, sizeof(state));
    double column_norms[2] = {0.0, 0.0};
    for (size_t col = 0; col < 2u; col++) {
        double sum = 0.0;
        for (uint32_t row = 0; row < cfg.dim; row++) {
            sum += state[row * 2u + col] * state[row * 2u + col];
        }
        column_norms[col] = sqrt(sum);
    }
    CHECK(wubu_ball_ssm_householder_state(
              &cfg, state, cfg.dim, 2u, normal, 2.0) == 0,
          "matrix state update succeeds");
    for (size_t col = 0; col < 2u; col++) {
        double sum = 0.0;
        for (uint32_t row = 0; row < cfg.dim; row++) {
            sum += state[row * 2u + col] * state[row * 2u + col];
        }
        CHECK_CLOSE(sqrt(sum), column_norms[col], 1e-12,
                    "matrix column isometry");
    }
    CHECK(wubu_ball_ssm_householder_state(
              &cfg, state, cfg.dim, 2u, normal, 2.0) == 0,
          "second matrix update succeeds");
    CHECK(vector_max_abs_difference(state, original, 6u) < 1e-12,
          "matrix Householder involution");
}

static void test_hyperbolic_isometry(void)
{
    printf("[Test 23] Mobius and GyroRoPE distance isometry\n");
    WuBuBallSsmCfg cfg = make_cfg(4u);
    double point_a[4] = {0.06, 0.02, -0.03, 0.01};
    double point_b[4] = {-0.02, 0.07, 0.01, -0.04};
    double shift[4] = {0.03, -0.02, 0.015, 0.01};
    double shifted_a[4], shifted_b[4];
    CHECK(wubu_ball_ssm_mobius_add(&cfg, shift, point_a,
                                   shifted_a) == 0,
          "shift a succeeds");
    CHECK(wubu_ball_ssm_mobius_add(&cfg, shift, point_b,
                                   shifted_b) == 0,
          "shift b succeeds");
    double before = wubu_ball_ssm_distance(&cfg, point_a, point_b);
    double after = wubu_ball_ssm_distance(&cfg, shifted_a, shifted_b);
    CHECK_CLOSE(after, before, 1e-10, "Mobius distance isometry");
    CHECK(wubu_ball_ssm_gyrorope_ball(&cfg, point_a, 17u, shifted_a) == 0,
          "rotate a succeeds");
    CHECK(wubu_ball_ssm_gyrorope_ball(&cfg, point_b, 17u, shifted_b) == 0,
          "rotate b succeeds");
    after = wubu_ball_ssm_distance(&cfg, shifted_a, shifted_b);
    CHECK_CLOSE(after, before, 1e-10, "GyroRoPE distance isometry");
}

static void test_gyrorope_tangent(void)
{
    printf("[Test 24] GyroRoPE tangent rotation\n");
    WuBuBallSsmCfg cfg = make_cfg(4u);
    double input[4] = {0.11, -0.08, 0.04, 0.09};
    double rotated[4], identity[4];
    CHECK(wubu_ball_ssm_gyrorope_tangent(
              &cfg, input, 0u, identity) == 0,
          "position zero rotation succeeds");
    CHECK(vector_max_abs_difference(input, identity, cfg.dim) < 1e-12,
          "position zero is identity");
    CHECK(wubu_ball_ssm_gyrorope_tangent(
              &cfg, input, 13u, rotated) == 0,
          "position rotation succeeds");
    CHECK_CLOSE(vector_norm(rotated, cfg.dim),
                vector_norm(input, cfg.dim), 1e-12,
                "GyroRoPE tangent energy");
    CHECK(vector_max_abs_difference(input, rotated, cfg.dim) > 1e-4,
          "rotation changes tangent");
}

static void test_gyrorope_ball(void)
{
    printf("[Test 25] GyroRoPE Poincare-ball rotation\n");
    WuBuBallSsmCfg cfg = make_cfg(4u);
    double tangent[4] = {0.09, -0.05, 0.03, 0.07};
    double ball[4], rotated[4];
    CHECK(wubu_ball_ssm_exp0(&cfg, tangent, ball) == 0, "lift succeeds");
    CHECK(wubu_ball_ssm_gyrorope_ball(&cfg, ball, 21u, rotated) == 0,
          "ball rotation succeeds");
    double radius = sqrt(cfg.curvature) * vector_norm(rotated, cfg.dim);
    CHECK(radius <= cfg.max_norm_ratio + 1e-12,
          "rotated ball remains interior radius=%.9f", radius);
    double origin[4] = {0.0};
    double before = wubu_ball_ssm_distance(&cfg, origin, ball);
    double after = wubu_ball_ssm_distance(&cfg, origin, rotated);
    CHECK_CLOSE(after, before, 1e-10, "ball rotation preserves radius");
}

static void test_ntk_scaling(void)
{
    printf("[Test 26] NTK-aware frequency scaling\n");
    WuBuBallSsmCfg base = make_cfg(8u);
    base.yarn_extrapolation = 0.0;
    WuBuBallSsmCfg scaled = base;
    scaled.ntk_scale = 16.0;
    double base_low = wubu_ball_ssm_rope_frequency(&base, 0u, 4u);
    double scaled_low = wubu_ball_ssm_rope_frequency(&scaled, 0u, 4u);
    double base_high = wubu_ball_ssm_rope_frequency(&base, 3u, 4u);
    double scaled_high = wubu_ball_ssm_rope_frequency(&scaled, 3u, 4u);
    CHECK_CLOSE(scaled_low, base_low, 1e-15, "NTK preserves lowest pair");
    CHECK(scaled_high < base_high,
          "NTK compresses highest pair %.9g < %.9g",
          scaled_high, base_high);
}

static void test_yarn_ramp(void)
{
    printf("[Test 27] YaRN wavelength ramp\n");
    WuBuBallSsmCfg no_yarn = make_cfg(8u);
    no_yarn.yarn_extrapolation = 0.0;
    WuBuBallSsmCfg yarn = no_yarn;
    yarn.yarn_extrapolation = 1.0;
    double without = wubu_ball_ssm_rope_frequency(&no_yarn, 0u, 4u);
    double with_ramp = wubu_ball_ssm_rope_frequency(&yarn, 0u, 4u);
    CHECK(with_ramp < without,
          "YaRN lowers long-wavelength frequency %.9g < %.9g",
          with_ramp, without);
    yarn.yarn_extrapolation = 0.5;
    double halfway = wubu_ball_ssm_rope_frequency(&yarn, 0u, 4u);
    CHECK(halfway > with_ramp && halfway < without,
          "YaRN blend is monotone");
}

static void test_long_context_extension(void)
{
    printf("[Test 28] one-million-token context extension\n");
    WuBuBallSsmCfg cfg = make_cfg(8u);
    cfg.train_context = 4096.0;
    cfg.max_context = 1000000.0;
    double ratio = cfg.max_context / cfg.train_context;
    cfg.ntk_scale = pow(ratio, (double)cfg.dim / (double)(cfg.dim - 2u));
    cfg.yarn_extrapolation = 1.0;
    double tangent[8] = {0.05, -0.04, 0.03, 0.02,
                         -0.01, 0.06, -0.02, 0.04};
    double ball[8], rotated[8];
    CHECK(wubu_ball_ssm_exp0(&cfg, tangent, ball) == 0, "lift succeeds");
    uint64_t position = (uint64_t)(cfg.max_context - 1.0);
    CHECK(wubu_ball_ssm_gyrorope_ball(
              &cfg, ball, position, rotated) == 0,
          "million-token position succeeds");
    CHECK(all_finite(rotated, cfg.dim) > 0.5,
          "million-token rotation remains finite");
    double origin[8] = {0.0};
    double before = wubu_ball_ssm_distance(&cfg, origin, ball);
    double after = wubu_ball_ssm_distance(&cfg, origin, rotated);
    CHECK_CLOSE(after, before, 1e-9, "long-context radius preservation");
}

static void test_rotary_group_closure(void)
{
    printf("[Test 29] rotary position group closure\n");
    WuBuBallSsmCfg cfg = make_cfg(6u);
    double input[6] = {0.08, -0.03, 0.05, 0.02, -0.04, 0.06};
    double first[6], second[6], combined[6];
    CHECK(wubu_ball_ssm_gyrorope_tangent(
              &cfg, input, 5u, first) == 0,
          "first rotation succeeds");
    CHECK(wubu_ball_ssm_gyrorope_tangent(
              &cfg, first, 7u, second) == 0,
          "second rotation succeeds");
    CHECK(wubu_ball_ssm_gyrorope_tangent(
              &cfg, input, 12u, combined) == 0,
          "combined rotation succeeds");
    CHECK(vector_max_abs_difference(second, combined, cfg.dim) < 1e-11,
          "rotary composition is additive");
    CHECK_CLOSE(vector_norm(second, cfg.dim),
                vector_norm(input, cfg.dim), 1e-12,
                "rotary composition preserves norm");
}

static void test_causal_attention(void)
{
    printf("[Test 30] causal sliding-window attention\n");
    WuBuBallSsmCfg cfg = make_cfg(3u);
    cfg.attention_window = 4u;
    const size_t tokens = 6u;
    double baseline[18], perturbed[18], out_base[18], out_perturbed[18];
    fill_input(baseline, tokens, cfg.dim, 0.15);
    memcpy(perturbed, baseline, sizeof(perturbed));
    for (uint32_t index = 0; index < cfg.dim; index++) {
        perturbed[(tokens - 1u) * cfg.dim + index] += 2.5;
    }
    CHECK(wubu_ball_ssm_local_attention(
              &cfg, baseline, tokens, out_base) == 0,
          "baseline attention succeeds");
    CHECK(wubu_ball_ssm_local_attention(
              &cfg, perturbed, tokens, out_perturbed) == 0,
          "perturbed attention succeeds");
    double prefix_error = vector_max_abs_difference(
        out_base, out_perturbed, (tokens - 1u) * cfg.dim);
    CHECK(prefix_error < 1e-14,
          "future token cannot affect causal prefix err=%.3e", prefix_error);
    CHECK(all_finite(out_base, tokens * cfg.dim) > 0.5,
          "attention output finite");
}

static void test_hybrid_fusion(void)
{
    printf("[Test 31] hybrid recurrent-attention fusion\n");
    WuBuBallSsmCfg cfg = make_cfg(3u);
    const size_t tokens = 7u;
    double x[21], recurrent[21], attention[21], hybrid[21], expected[21];
    fill_input(x, tokens, cfg.dim, 0.35);
    WuBuBallSsmParamSet set;
    CHECK(wubu_ball_ssm_params_init(&cfg, &set, 22u) == 0,
          "parameter init succeeds");
    WuBuBallSsmParams params = wubu_ball_ssm_params_view(&set);
    WuBuBallSsmState state;
    CHECK(wubu_ball_ssm_state_init(&state, &cfg) == 0, "state init succeeds");
    cfg.attention_mix = 0.0;
    CHECK(wubu_ball_ssm_forward_recurrent(
              &cfg, &params, x, tokens, &state, recurrent) == 0,
          "recurrent branch succeeds");
    wubu_ball_ssm_state_reset(&state, &cfg);
    CHECK(wubu_ball_ssm_hybrid_forward(
              &cfg, &params, x, tokens, &state, hybrid) == 0,
          "hybrid mix zero succeeds");
    CHECK(vector_max_abs_difference(recurrent, hybrid,
                                    tokens * cfg.dim) < 1e-12,
          "mix zero matches recurrence");
    CHECK(wubu_ball_ssm_local_attention(
              &cfg, x, tokens, attention) == 0,
          "attention branch succeeds");
    cfg.attention_mix = 1.0;
    wubu_ball_ssm_state_reset(&state, &cfg);
    CHECK(wubu_ball_ssm_hybrid_forward(
              &cfg, &params, x, tokens, &state, hybrid) == 0,
          "hybrid mix one succeeds");
    CHECK(vector_max_abs_difference(attention, hybrid,
                                    tokens * cfg.dim) < 1e-12,
          "mix one matches local attention");
    cfg.attention_mix = 0.35;
    for (size_t index = 0; index < tokens * cfg.dim; index++) {
        expected[index] = 0.65 * recurrent[index] + 0.35 * attention[index];
    }
    wubu_ball_ssm_state_reset(&state, &cfg);
    CHECK(wubu_ball_ssm_hybrid_forward(
              &cfg, &params, x, tokens, &state, hybrid) == 0,
          "hybrid fractional mix succeeds");
    CHECK(vector_max_abs_difference(expected, hybrid,
                                    tokens * cfg.dim) < 1e-12,
          "fractional mix exact");
    wubu_ball_ssm_state_free(&state);
    wubu_ball_ssm_params_free(&set);
}

static void test_attention_sink(void)
{
    printf("[Test 32] attention sink weighting\n");
    WuBuBallSsmCfg cfg = make_cfg(3u);
    const size_t tokens = 5u;
    double x[15], no_sink[15], strong_sink[15];
    fill_input(x, tokens, cfg.dim, 0.55);
    cfg.attention_sink = 0.0;
    CHECK(wubu_ball_ssm_local_attention(&cfg, x, tokens, no_sink) == 0,
          "no-sink attention succeeds");
    cfg.attention_sink = 40.0;
    CHECK(wubu_ball_ssm_local_attention(&cfg, x, tokens, strong_sink) == 0,
          "strong-sink attention succeeds");
    double left_norm = vector_norm(no_sink + (tokens - 1u) * cfg.dim,
                                   cfg.dim);
    double right_norm = vector_norm(strong_sink + (tokens - 1u) * cfg.dim,
                                    cfg.dim);
    CHECK(right_norm < left_norm,
          "sink attenuates output %.9g < %.9g", right_norm, left_norm);
}

static void test_attention_window(void)
{
    printf("[Test 33] sliding attention horizon control\n");
    WuBuBallSsmCfg narrow = make_cfg(3u);
    WuBuBallSsmCfg wide = narrow;
    narrow.attention_window = 1u;
    wide.attention_window = 5u;
    const size_t tokens = 6u;
    double x[18], narrow_out[18], wide_out[18];
    fill_input(x, tokens, narrow.dim, 0.75);
    CHECK(wubu_ball_ssm_local_attention(
              &narrow, x, tokens, narrow_out) == 0,
          "narrow-window attention succeeds");
    CHECK(wubu_ball_ssm_local_attention(
              &wide, x, tokens, wide_out) == 0,
          "wide-window attention succeeds");
    CHECK_CLOSE(narrow_out[0], wide_out[0], 1e-15,
                "first token identical across windows");
    double later_difference = vector_max_abs_difference(
        narrow_out + 3u * narrow.dim, wide_out + 3u * narrow.dim,
        narrow.dim);
    CHECK(later_difference > 1e-4,
          "window horizon changes later token err=%.3e", later_difference);
}

static void test_invalid_inputs(void)
{
    printf("[Test 34] invalid input and configuration rejection\n");
    WuBuBallSsmCfg cfg = make_cfg(3u);
    WuBuBallSsmCfg invalid = cfg;
    invalid.curvature = 0.0;
    CHECK(wubu_ball_ssm_cfg_validate(&invalid) == -1,
          "zero curvature config rejected");
    invalid = cfg;
    invalid.max_norm_ratio = 1.0;
    CHECK(wubu_ball_ssm_cfg_validate(&invalid) == -1,
          "non-interior radius config rejected");
    invalid = cfg;
    invalid.attention_mix = 1.5;
    CHECK(wubu_ball_ssm_cfg_validate(&invalid) == -1,
          "invalid attention mix rejected");
    double tangent[3] = {0.1, 0.2, 0.3};
    double ball[3];
    tangent[1] = NAN;
    CHECK(wubu_ball_ssm_exp0(&cfg, tangent, ball) == -1,
          "NaN tangent rejected");
    double outside[3] = {2.0, 0.0, 0.0};
    CHECK(wubu_ball_ssm_log0(&cfg, outside, ball) == -1,
          "outside-ball log0 rejected");
    WuBuBallSsmParamSet set;
    WuBuBallSsmState state;
    CHECK(wubu_ball_ssm_params_init(&cfg, &set, 23u) == 0,
          "parameter init succeeds");
    WuBuBallSsmParams params = wubu_ball_ssm_params_view(&set);
    CHECK(wubu_ball_ssm_state_init(&state, &cfg) == 0, "state init succeeds");
    double x[3] = {0.1, NAN, 0.2};
    CHECK(wubu_ball_ssm_step(&cfg, &params, &state, x, ball) == -1,
          "NaN step input rejected");
    CHECK(wubu_ball_ssm_householder_reflect(
              &cfg, x, x, 2.0, ball) == -1,
          "NaN Householder input rejected");
    CHECK(wubu_ball_ssm_rope_frequency(&cfg, 3u, 3u) == -1.0,
          "out-of-range rotary pair rejected");
    wubu_ball_ssm_state_free(&state);
    wubu_ball_ssm_params_free(&set);
}

static void test_seeded_params_and_benchmark(void)
{
    printf("[Test 35] deterministic seeding and streaming throughput\n");
    WuBuBallSsmCfg cfg = make_cfg(8u);
    WuBuBallSsmParamSet first, second, other;
    CHECK(wubu_ball_ssm_params_init(&cfg, &first, 999u) == 0,
          "first parameter init succeeds");
    CHECK(wubu_ball_ssm_params_init(&cfg, &second, 999u) == 0,
          "second parameter init succeeds");
    CHECK(wubu_ball_ssm_params_init(&cfg, &other, 1000u) == 0,
          "other parameter init succeeds");
    CHECK(memcmp(first.contraction_w, second.contraction_w,
                 (size_t)cfg.dim * sizeof(double)) == 0,
          "same seed reproduces contraction weights");
    CHECK(memcmp(first.in_w, second.in_w,
                 (size_t)cfg.dim * sizeof(double)) == 0,
          "same seed reproduces input weights");
    CHECK(memcmp(first.contraction_w, other.contraction_w,
                 (size_t)cfg.dim * sizeof(double)) != 0,
          "different seeds produce different parameters");

    const size_t tokens = 256u;
    const size_t repeats = 16u;
    double *x = (double *)malloc(tokens * cfg.dim * sizeof(double));
    CHECK(x != NULL, "benchmark input allocation succeeds");
    if (x) {
        fill_input(x, tokens, cfg.dim, 0.4);
        WuBuBallSsmParams params = wubu_ball_ssm_params_view(&first);
        WuBuBallSsmBenchReport report;
        memset(&report, 0, sizeof(report));
        CHECK(wubu_ball_ssm_stream_benchmark(
                  &cfg, &params, x, tokens, repeats, &report) == 0,
              "streaming benchmark succeeds");
        CHECK(report.tokens == tokens * repeats,
              "benchmark token count=%zu", report.tokens);
        CHECK(report.elapsed_seconds > 0.0,
              "benchmark elapsed positive");
        CHECK(report.tokens_per_second > 0.0 &&
              isfinite(report.tokens_per_second),
              "benchmark throughput positive %.3f",
              report.tokens_per_second);
        CHECK(report.state_bytes == wubu_ball_ssm_state_bytes(&cfg),
              "benchmark reports bounded state bytes");
#if WUBU_BALL_SSM_PERF_GATE
        CHECK(report.tokens_per_second >= 1000000.0,
              "streaming throughput %.0f >= 1,000,000 tok/s under -O2",
              report.tokens_per_second);
#else
        printf("  (sanitizer build: throughput gate skipped, %.0f tok/s)\n",
               report.tokens_per_second);
#endif
        printf("METRIC streaming_state_bytes=%zu\n", report.state_bytes);
        printf("METRIC streaming_throughput_tokens_per_sec=%.3f\n",
               report.tokens_per_second);
    }
    free(x);
    wubu_ball_ssm_params_free(&first);
    wubu_ball_ssm_params_free(&second);
    wubu_ball_ssm_params_free(&other);
}

static double hybrid_now_seconds(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

static double hybrid_median_seconds(WuBuModel *m, const uint8_t *tokens,
                                    size_t n_tokens, double *loss_out)
{
    enum { HYBRID_WARMUP_RUNS = 1, HYBRID_TIMED_RUNS = 5 };
    double samples[HYBRID_TIMED_RUNS];
    for (int i = 0; i < HYBRID_WARMUP_RUNS; i++) {
        *loss_out = wubu_seq_forward_backward(m, tokens, n_tokens, NULL, NULL);
    }
    for (int i = 0; i < HYBRID_TIMED_RUNS; i++) {
        double t0 = hybrid_now_seconds();
        *loss_out = wubu_seq_forward_backward(m, tokens, n_tokens, NULL, NULL);
        double t1 = hybrid_now_seconds();
        samples[i] = t1 - t0;
    }
    for (int i = 1; i < HYBRID_TIMED_RUNS; i++) {
        double key = samples[i];
        int j = i - 1;
        while (j >= 0 && samples[j] > key) {
            samples[j + 1] = samples[j];
            j--;
        }
        samples[j + 1] = key;
    }
    return samples[HYBRID_TIMED_RUNS / 2];
}

static WuBuConfig hybrid_model_cfg(uint32_t n_layers, uint32_t ctx_len, uint32_t ssm_mask)
{
    WuBuConfig cfg = wubu_preset(WUBU_SCALE_TINY);
    cfg.n_layers = n_layers;
    cfg.ctx_len = ctx_len;
    cfg.ssm_mask = ssm_mask;
    return cfg;
}

/* The all-on preset enables geometric designs whose forward is intentionally
 * non-smooth (curvature router / top-1 MoE argmax routing) or stop-gradient
 * (Huginn truncated BPTT), so a finite-difference check is only defined on
 * the differentiable subset.  This test isolates the Ball-SSM core; the
 * all-on differentiable paths (transport, Einstein readout, product heads)
 * are exercised separately in test_allon_differentiable_fd. */
static WuBuConfig hybrid_fd_cfg(uint32_t n_layers, uint32_t ctx_len, uint32_t ssm_mask)
{
    WuBuConfig cfg = hybrid_model_cfg(n_layers, ctx_len, ssm_mask);
    cfg.n_loops = 1u;
    cfg.hyp_rmsnorm = 0u;
    cfg.hyp_rope = 0u;
    cfg.mobius_proj = 0u;
    cfg.einstein_readout = 0u;
    cfg.lorentz_readout = 0u;
    cfg.product_head_split = 0u;
    cfg.riem_embed_adam = 0u;
    cfg.curv_router = 0u;
    cfg.curv_moe_experts = 0u;
    cfg.curv_moe_topk = 0u;
    cfg.curv_moe_balance = 0.0f;
    cfg.nested_balls = 1u;
    cfg.loxorel = 0u;
    cfg.huginn = 0u;
    cfg.llb = 0u;
    cfg.layer_transport = 0u;
    cfg.shell_scale = 0.0f;
    cfg.geodesic_decode = 0u;
    cfg.shell_router = 0u;
    return cfg;
}

static void hybrid_fill_tokens(uint8_t *tokens, size_t count)
{
    for (size_t i = 0; i < count; i++)
        tokens[i] = (uint8_t)(33u + (i * 37u + 11u) % 90u);
}

static void test_hybrid_model_forward_backward(void)
{
    printf("[Test 38] hybrid Ball-SSM model forward + backward + FD gradient\n");
    WuBuConfig cfg = hybrid_fd_cfg(4u, 16u, 7u); /* 3:1 SSM:attention (layers 0,1,2 SSM) */
    WuBuModel m;
    CHECK(wubu_init(&m, &cfg, 4242u) == 0, "hybrid model init");
    uint8_t tokens[12];
    hybrid_fill_tokens(tokens, sizeof(tokens));
    double *grad = (double *)calloc(m.n_params, sizeof(double));
    double max_bn2 = 0.0;
    double loss = wubu_seq_forward_backward(&m, tokens, sizeof(tokens) - 1u, grad, &max_bn2);
    CHECK(isfinite(loss), "hybrid forward loss finite=%.6f", loss);
    CHECK(max_bn2 < 0.80, "hybrid max_bn2=%.4f < 0.80", max_bn2);

    size_t ssm_idx = m.off_layers + m.lo_ssm_in_w + 1u;
    CHECK(isfinite(grad[ssm_idx]) && fabs(grad[ssm_idx]) > 1e-12,
          "SSM input-weight gradient nonzero=%.6e", grad[ssm_idx]);

    double eps = 1e-2;
    double saved = (double)m.params[ssm_idx];
    m.params[ssm_idx] = (float)(saved + eps);
    double loss_plus = wubu_seq_forward_backward(&m, tokens, sizeof(tokens) - 1u, NULL, NULL);
    m.params[ssm_idx] = (float)(saved - eps);
    double loss_minus = wubu_seq_forward_backward(&m, tokens, sizeof(tokens) - 1u, NULL, NULL);
    m.params[ssm_idx] = (float)saved;
    double numeric = (loss_plus - loss_minus) / (2.0 * eps);
    double fd_err = fabs(numeric - grad[ssm_idx]);
    printf("METRIC hybrid_ssm_model_fd_max_abs=%.6e\n", fd_err);
    CHECK(fd_err < 1e-5, "hybrid model FD err=%.6e < 1e-5", fd_err);

    free(grad);
    wubu_free(&m);
}

/* All-on differentiable subset of the designs changed together on 2026-12-31:
 * Einstein midpoint readout (with head ball compaction + curvature gradeint),
 * out-of-ball curvature transport compaction, and product-head-split Euclidean
 * heads.  Hard routing (curvature router, top-1 MoE) and Huginn truncated BPTT
 * stay off because a central finite difference is undefined through their
 * argmax / stop-gradient. */
static WuBuConfig allon_fd_cfg(void)
{
    WuBuConfig cfg = hybrid_fd_cfg(4u, 16u, 7u);
    cfg.einstein_readout = 1u;
    cfg.product_head_split = 1u;
    cfg.layer_transport = 1u;
    return cfg;
}

static double allon_fd_alpha_err(const WuBuConfig *cfg_in, double eps, int head_curv)
{
    WuBuConfig cfg = *cfg_in;
    WuBuModel m;
    if (wubu_init(&m, &cfg, 9137u) != 0) return 1e9;
    uint8_t tokens[12];
    hybrid_fill_tokens(tokens, sizeof(tokens));
    double *grad = (double *)calloc(m.n_params, sizeof(double));
    (void)wubu_seq_forward_backward(&m, tokens, sizeof(tokens) - 1u, grad, NULL);
    double worst = 0.0;
    for (size_t layer = 0; layer < cfg.n_layers; layer++) {
        for (size_t h = 0; h < (size_t)cfg.n_heads; h++) {
            if (head_curv && h < (size_t)cfg.product_head_split) continue;
            const size_t idx = m.off_layers + layer * m.layer_stride +
                               (head_curv ? m.lo_alpha_c_heads + h : m.lo_alpha_c);
            const double an = grad[idx], saved = (double)m.params[idx];
            m.params[idx] = (float)(saved + eps);
            const double lp = wubu_seq_forward_backward(&m, tokens, sizeof(tokens) - 1u, NULL, NULL);
            m.params[idx] = (float)(saved - eps);
            const double lm = wubu_seq_forward_backward(&m, tokens, sizeof(tokens) - 1u, NULL, NULL);
            m.params[idx] = (float)saved;
            const double err = fabs((lp - lm) / (2.0 * eps) - an);
            if (err > worst) worst = err;
            if (!head_curv) break;
        }
    }
    free(grad);
    wubu_free(&m);
    return worst;
}

static void test_allon_differentiable_fd(void)
{
    printf("[Test 42] all-on differentiable subset FD (Einstein/transport/product)\n");
    WuBuConfig cfg = allon_fd_cfg();
    CHECK(cfg.einstein_readout != 0u && cfg.layer_transport != 0u &&
          cfg.product_head_split != 0u,
          "all-on FD config keeps Einstein/transport/product designs on");
    const double worst = allon_fd_alpha_err(&cfg, 1e-2, 0);
    printf("METRIC allon_model_fd_alpha_c_max_abs=%.6e\n", worst);
    CHECK(worst < 5e-4, "all-on FD alpha_c err=%.6e < 5e-4", worst);

    WuBuConfig hcfg = cfg;
    hcfg.per_head_curv = 1u;
    const double worst_h = allon_fd_alpha_err(&hcfg, 1e-2, 1);
    printf("METRIC allon_model_fd_alpha_c_heads_max_abs=%.6e\n", worst_h);
    CHECK(worst_h < 5e-4, "all-on FD alpha_c_heads err=%.6e < 5e-4", worst_h);
}

static void test_hybrid_model_save_reload(void)
{
    printf("[Test 39] hybrid Ball-SSM .wubu save/reload parity\n");
    WuBuConfig cfg = hybrid_model_cfg(4u, 16u, 7u);
    WuBuModel m;
    CHECK(wubu_init(&m, &cfg, 777u) == 0, "hybrid save/reload init");
    uint8_t tokens[12];
    hybrid_fill_tokens(tokens, sizeof(tokens));
    double bn2_a = 0.0, bn2_b = 0.0;
    double loss_a = wubu_seq_forward_backward(&m, tokens, sizeof(tokens) - 1u, NULL, &bn2_a);
    const char *path = "/tmp/test_ball_ssm_hybrid.wubu";
    CHECK(wubu_save(&m, path, true) == 0, "hybrid .wubu save");
    WuBuModel loaded;
    CHECK(wubu_load(&loaded, path) == 0, "hybrid .wubu load");
    CHECK(loaded.cfg.ssm_mask == cfg.ssm_mask, "ssm_mask round-trips");
    double loss_b = wubu_seq_forward_backward(&loaded, tokens, sizeof(tokens) - 1u, NULL, &bn2_b);
    CHECK(fabs(loss_a - loss_b) < 1e-6, "save/reload loss parity |delta|=%.3e < 1e-6",
          fabs(loss_a - loss_b));
    CHECK(fabs(bn2_a - bn2_b) < 1e-6, "save/reload max_bn2 parity |delta|=%.3e",
          fabs(bn2_a - bn2_b));
    remove(path);
    wubu_free(&m);
    wubu_free(&loaded);
}

static void test_nested_model_checkpoint(void)
{
    printf("[Test 39b] nested multi-ball model params and metadata round-trip\n");
    WuBuConfig base = hybrid_model_cfg(4u, 16u, 7u); /* 3 SSM layers */
    base.nested_balls = 1u; /* explicit K=1 control: preset now defaults to K=2 */
    WuBuModel control;
    CHECK(wubu_init(&control, &base, 3141u) == 0, "nested control init");
    WuBuConfig cfg = base;
    cfg.nested_balls = 2u;
    WuBuModel m;
    CHECK(wubu_init(&m, &cfg, 3141u) == 0, "nested model init");
    CHECK(m.n_params == control.n_params + (size_t)cfg.n_layers * 2u * cfg.nested_balls,
          "nested K=2 adds 2K params per SSM layer (delta=%zu)",
          m.n_params - control.n_params);
    uint8_t tokens[12];
    hybrid_fill_tokens(tokens, sizeof(tokens));
    double bn2 = 0.0;
    double loss_a = wubu_seq_forward_backward(&m, tokens, sizeof(tokens) - 1u, NULL, &bn2);
    CHECK(isfinite(loss_a), "nested model loss finite=%.6f", loss_a);
    CHECK(bn2 < 0.80, "nested model max_bn2=%.4f < 0.80", bn2);
    const char *path = "/tmp/test_ball_ssm_nested.wubu";
    CHECK(wubu_save(&m, path, true) == 0, "nested .wubu save");
    WuBuModel loaded;
    CHECK(wubu_load(&loaded, path) == 0, "nested .wubu load");
    CHECK(loaded.cfg.nested_balls == 2u, "nested_balls round-trips");
    CHECK(loaded.n_params == m.n_params, "nested param count round-trips");
    double loss_b = wubu_seq_forward_backward(&loaded, tokens, sizeof(tokens) - 1u, NULL, NULL);
    CHECK(fabs(loss_a - loss_b) < 1e-6,
          "nested save/reload loss parity |delta|=%.3e < 1e-6", fabs(loss_a - loss_b));
    remove(path);
    wubu_free(&control);
    wubu_free(&m);
    wubu_free(&loaded);
}

static void test_hybrid_model_training_drop(void)
{
    printf("[Test 40] hybrid Ball-SSM training reduces loss\n");
    WuBuConfig cfg = hybrid_model_cfg(4u, 16u, 7u);
    WuBuModel m;
    CHECK(wubu_init(&m, &cfg, 5u) == 0, "hybrid training init");
    const char *corpus = "wubu ball hyperbolic state space layer mixes with global attention. ";
    uint8_t data[256];
    size_t clen = strlen(corpus);
    for (size_t i = 0; i < sizeof(data); i++) data[i] = (uint8_t)corpus[i % clen];
    double loss_before = wubu_seq_forward_backward(&m, data, 32u, NULL, NULL);
    WuBuTrainConfig tc;
    memset(&tc, 0, sizeof(tc));
    tc.steps = 8; tc.batch_size = 2; tc.num_workers = 1;
    tc.lr_max = 3e-3; tc.lr_min = 3e-4; tc.weight_decay = 0.01;
    tc.grad_clip = 1.0; tc.hclip_riem = 2.0; tc.eval_every = 100; tc.eval_batches = 2;
    tc.seed = 42ULL; tc.opt_type = WUBU_OPT_ADAMW;
    tc.lr_schedule = WUBU_LR_COSINE;
    WuBuTrainStats st;
    int rc = wubu_train(&m, data, sizeof(data), data, sizeof(data), &tc, &st);
    CHECK(rc == 0, "hybrid training run completes");
    CHECK(isfinite(st.final_train_loss) && st.final_train_loss < loss_before,
          "hybrid training reduces loss (%.4f -> %.4f)", loss_before, st.final_train_loss);
    wubu_free(&m);
}

static void test_hybrid_model_linear_scaling(void)
{
    printf("[Test 41] Ball-SSM layers scale linearly O(N) with context length\n");
    WuBuConfig cfg = hybrid_model_cfg(2u, 256u, 3u); /* all layers Ball-SSM */
    WuBuModel m;
    CHECK(wubu_init(&m, &cfg, 909u) == 0, "hybrid scaling init");
    uint8_t tokens[260];
    hybrid_fill_tokens(tokens, sizeof(tokens));
    double loss_small = 0.0, loss_big = 0.0;
    double small = hybrid_median_seconds(&m, tokens, 64u, &loss_small);
    double big = hybrid_median_seconds(&m, tokens, 256u, &loss_big);
    double ratio = (small > 1e-9) ? (big / small) : 0.0;
    printf("METRIC ball_ssm_scaling_t64=%.6f ball_ssm_scaling_t256=%.6f ratio=%.3f\n",
           small, big, ratio);
    CHECK(isfinite(loss_small) && isfinite(loss_big), "scaling losses finite");
    CHECK(ratio < 8.0, "O(N) scaling ratio=%.3f < 8.0 for 4x tokens", ratio);
    wubu_free(&m);
}

int main(void)
{
    test_geometry_exp0();
    test_geometry_log0();
    test_geometry_clamp();
    test_geometry_distance();
    test_geometry_mobius();
    test_curvature_schedule();
    test_selective_contraction();
    test_selective_decay();
    test_selective_gate();
    test_selective_recurrence();
    test_ball_output_projection();
    test_parallel_scan();
    test_chunk_prefix_carry();
    test_recurrent_parallel_parity();
    test_analytic_backward();
    test_central_fd_gradient();
    test_param_fd_gradient();
    test_nested_multiball();
    test_tangent_clipping();
    test_streaming_memory();
    test_streaming_equivalence();
    test_deltanet_tangent();
    test_householder_reflection();
    test_householder_state();
    test_hyperbolic_isometry();
    test_gyrorope_tangent();
    test_gyrorope_ball();
    test_ntk_scaling();
    test_yarn_ramp();
    test_long_context_extension();
    test_rotary_group_closure();
    test_causal_attention();
    test_hybrid_fusion();
    test_attention_sink();
    test_attention_window();
    test_invalid_inputs();
    test_seeded_params_and_benchmark();
    test_long_horizon_scan_parity();
    test_long_range_recall();
    test_hybrid_model_forward_backward();
    test_allon_differentiable_fd();
    test_hybrid_model_save_reload();
    test_nested_model_checkpoint();
    test_hybrid_model_training_drop();
    test_hybrid_model_linear_scaling();
    printf("RESULT pass=%d fail=%d total=%d\n",
           g_pass, g_fail, g_pass + g_fail);
    return g_fail == 0 ? 0 : 1;
}
