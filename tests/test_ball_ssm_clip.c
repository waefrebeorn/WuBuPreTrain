/*
 * test_ball_ssm_clip.c -- Regression test for the tangent-norm clip contract
 * of the Ball-SSM recurrence.
 *
 * The per-step norm clip is a divisive normalization and is therefore not
 * associative, so it has to be replicated token-by-token in the chunked
 * parallel scan and differentiated in the backward pass.  This suite forces
 * the clip to fire and asserts:
 *   - chunked forward parity with the recurrent path,
 *   - analytic-vs-central-FD input gradients on the clipped trajectory,
 *   - analytic loss parity with the clipped forward loss,
 *   - the unclipped path is still exact.
 */
#include "wubu_ball_ssm.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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

static double max_abs_difference(const double *left, const double *right,
                                 size_t count)
{
    double maximum = 0.0;
    for (size_t index = 0; index < count; index++) {
        double difference = fabs(left[index] - right[index]);
        if (difference > maximum) maximum = difference;
    }
    return maximum;
}

static void fill_sequence(double *values, size_t tokens, uint32_t dim,
                          double phase)
{
    for (size_t token = 0; token < tokens; token++) {
        for (uint32_t index = 0; index < dim; index++) {
            values[token * dim + index] =
                0.42 * sin(0.33 * (double)(token + 1u) +
                           0.27 * (double)(index + 1u) + phase) +
                0.18 * cos(0.21 * (double)(token + 2u) -
                           0.37 * (double)(index + 1u));
        }
    }
}

static double forward_loss(const WuBuBallSsmCfg *cfg,
                           const WuBuBallSsmParams *params,
                           const double *x, size_t tokens,
                           const double *initial,
                           const double *target)
{
    size_t dim = (size_t)cfg->dim;
    double *out = (double *)calloc(tokens * dim, sizeof(double));
    if (!out) return NAN;
    WuBuBallSsmState state;
    if (wubu_ball_ssm_state_init(&state, cfg) != 0) {
        free(out);
        return NAN;
    }
    if (initial) memcpy(state.tangent, initial, dim * sizeof(double));
    double loss = NAN;
    if (wubu_ball_ssm_forward_recurrent(cfg, params, x, tokens, &state,
                                       out) == 0) {
        loss = 0.0;
        for (size_t index = 0; index < tokens * dim; index++) {
            double difference = out[index] - target[index];
            loss += 0.5 * difference * difference;
        }
    }
    wubu_ball_ssm_state_free(&state);
    free(out);
    return loss;
}

static void test_clip_is_active_and_parallel_matches(void)
{
    printf("[Clip 1] forced norm clip keeps parallel/recurrent parity\n");
    const uint32_t dim = 4u;
    const size_t tokens = 24u;
    WuBuBallSsmCfg cfg;
    wubu_ball_ssm_default_cfg(&cfg, dim);
    cfg.chunk_size = 5u;
    cfg.contraction_min = 0.90;
    cfg.contraction_max = 0.99;
    cfg.decay_min = 0.90;
    cfg.decay_max = 0.99;
    cfg.state_clip = 0.5;

    WuBuBallSsmParamSet set;
    CHECK(wubu_ball_ssm_params_init(&cfg, &set, 7001u) == 0,
          "parameter init succeeds");
    for (uint32_t index = 0; index < dim; index++) {
        set.in_w[index] = 1.0;
        set.in_b[index] = 0.35;
    }
    WuBuBallSsmParams params = wubu_ball_ssm_params_view(&set);

    double *x = (double *)calloc(tokens * dim, sizeof(double));
    double *recurrent = (double *)calloc(tokens * dim, sizeof(double));
    double *parallel = (double *)calloc(tokens * dim, sizeof(double));
    CHECK(x && recurrent && parallel, "buffers allocated");
    if (!x || !recurrent || !parallel) {
        free(x); free(recurrent); free(parallel);
        wubu_ball_ssm_params_free(&set);
        return;
    }
    fill_sequence(x, tokens, dim, 0.15);
    for (size_t index = 0; index < tokens * dim; index++) x[index] += 0.6;

    WuBuBallSsmState state;
    CHECK(wubu_ball_ssm_state_init(&state, &cfg) == 0, "state init");
    CHECK(wubu_ball_ssm_forward_recurrent(&cfg, &params, x, tokens,
                                          &state, recurrent) == 0,
          "recurrent forward succeeds");
    double final_parallel[4] = {0.0};
    CHECK(wubu_ball_ssm_forward_parallel(&cfg, &params, x, tokens, NULL,
                                         parallel, final_parallel) == 0,
          "parallel forward succeeds");

    /* The clip must actually have fired for this regression to be meaningful. */
    double max_norm = 0.0;
    WuBuBallSsmState probe;
    if (wubu_ball_ssm_state_init(&probe, &cfg) == 0) {
        for (size_t token = 0; token < tokens; token++) {
            wubu_ball_ssm_step(&cfg, &params, &probe,
                               x + token * dim, NULL);
            if (probe.norm > max_norm) max_norm = probe.norm;
        }
        wubu_ball_ssm_state_free(&probe);
    }
    CHECK(max_norm == cfg.state_clip,
          "clip fires: max step norm=%.12g clip=%.12g", max_norm,
          cfg.state_clip);

    double parity = max_abs_difference(recurrent, parallel, tokens * dim);
    double final_parity = max_abs_difference(state.tangent, final_parallel,
                                             dim);
    CHECK(parity < 1e-12, "clipped parallel/recurrent output err=%.3e",
          parity);
    CHECK(final_parity < 1e-12,
          "clipped parallel/recurrent final-state err=%.3e", final_parity);
    printf("METRIC clip_parallel_parity_max_abs=%.12g\n", parity);
    printf("METRIC clip_final_state_parity_max_abs=%.12g\n", final_parity);
    printf("METRIC clip_max_tangent_norm=%.12g\n", max_norm);

    wubu_ball_ssm_state_free(&state);
    free(x);
    free(recurrent);
    free(parallel);
    wubu_ball_ssm_params_free(&set);
}

static void test_clipped_analytic_gradient(void)
{
    printf("[Clip 2] analytic gradient matches central FD under clipping\n");
    const uint32_t dim = 3u;
    const size_t tokens = 16u;
    const double fd_eps = 1e-6;
    WuBuBallSsmCfg cfg;
    wubu_ball_ssm_default_cfg(&cfg, dim);
    cfg.contraction_min = 0.90;
    cfg.contraction_max = 0.99;
    cfg.decay_min = 0.90;
    cfg.decay_max = 0.99;
    cfg.state_clip = 0.5;

    WuBuBallSsmParamSet set;
    CHECK(wubu_ball_ssm_params_init(&cfg, &set, 7002u) == 0,
          "parameter init succeeds");
    for (uint32_t index = 0; index < dim; index++) {
        set.in_w[index] = 1.0;
        set.in_b[index] = 0.2;
    }
    WuBuBallSsmParams params = wubu_ball_ssm_params_view(&set);

    size_t span = tokens * (size_t)dim;
    double *x = (double *)calloc(span, sizeof(double));
    double *target = (double *)calloc(span, sizeof(double));
    double *analytic = (double *)calloc(span, sizeof(double));
    double *numeric = (double *)calloc(span, sizeof(double));
    double *work = (double *)calloc(span, sizeof(double));
    double initial[3] = {0.05, -0.02, 0.01};
    CHECK(x && target && analytic && numeric && work,
          "buffers allocated");
    if (!x || !target || !analytic || !numeric || !work) {
        free(x); free(target); free(analytic); free(numeric); free(work);
        wubu_ball_ssm_params_free(&set);
        return;
    }
    fill_sequence(x, tokens, dim, 0.2);
    for (size_t index = 0; index < span; index++) {
        x[index] += 0.7;
        target[index] = 0.08;
    }

    double analytic_loss = 0.0;
    CHECK(wubu_ball_ssm_backward(&cfg, &params, x, tokens, initial, target,
                                 analytic, NULL, &analytic_loss) == 0,
          "analytic backward succeeds");
    CHECK(wubu_ball_ssm_central_fd_grad(&cfg, &params, x, tokens, initial,
                                        target, fd_eps, numeric, NULL) == 0,
          "central FD gradient succeeds");
    double forward_loss_value = forward_loss(&cfg, &params, x, tokens,
                                             initial, target);
    CHECK(fabs(analytic_loss - forward_loss_value) < 1e-12,
          "analytic loss matches clipped forward loss |delta|=%.3e",
          fabs(analytic_loss - forward_loss_value));

    /* Independently recompute a few central differences from the forward
     * oracle to make sure the clipped trajectory is really differentiated. */
    memcpy(work, x, span * sizeof(double));
    double max_err = 0.0;
    for (size_t index = 0; index < span; index += 5) {
        double original = work[index];
        work[index] = original + fd_eps;
        double plus = forward_loss(&cfg, &params, work, tokens, initial,
                                   target);
        work[index] = original - fd_eps;
        double minus = forward_loss(&cfg, &params, work, tokens, initial,
                                    target);
        work[index] = original;
        double numeric_value = (plus - minus) / (2.0 * fd_eps);
        double error = fabs(numeric_value - analytic[index]);
        if (error > max_err) max_err = error;
    }
    double fd_error = max_abs_difference(analytic, numeric, span);
    CHECK(fd_error < 1e-6, "analytic/FD gradient err=%.3e < 1e-6",
          fd_error);
    CHECK(max_err < 1e-6,
          "analytic vs forward-oracle FD err=%.3e < 1e-6", max_err);
    printf("METRIC clip_grad_fd_max_abs=%.12g\n", fd_error);
    printf("METRIC clip_grad_oracle_max_abs=%.12g\n", max_err);

    free(x);
    free(target);
    free(analytic);
    free(numeric);
    free(work);
    wubu_ball_ssm_params_free(&set);
}

static void test_unclipped_path_unchanged(void)
{
    printf("[Clip 3] unclipped regime stays exact\n");
    const uint32_t dim = 4u;
    const size_t tokens = 32u;
    WuBuBallSsmCfg cfg;
    wubu_ball_ssm_default_cfg(&cfg, dim);
    cfg.chunk_size = 7u;
    cfg.state_clip = 1e9;
    WuBuBallSsmParamSet set;
    CHECK(wubu_ball_ssm_params_init(&cfg, &set, 7003u) == 0,
          "parameter init succeeds");
    WuBuBallSsmParams params = wubu_ball_ssm_params_view(&set);
    size_t span = tokens * (size_t)dim;
    double *x = (double *)calloc(span, sizeof(double));
    double *recurrent = (double *)calloc(span, sizeof(double));
    double *parallel = (double *)calloc(span, sizeof(double));
    CHECK(x && recurrent && parallel, "buffers allocated");
    if (!x || !recurrent || !parallel) {
        free(x); free(recurrent); free(parallel);
        wubu_ball_ssm_params_free(&set);
        return;
    }
    fill_sequence(x, tokens, dim, 0.4);
    WuBuBallSsmState state;
    wubu_ball_ssm_state_init(&state, &cfg);
    CHECK(wubu_ball_ssm_forward_recurrent(&cfg, &params, x, tokens,
                                          &state, recurrent) == 0,
          "recurrent forward succeeds");
    double final_parallel[4] = {0.0};
    CHECK(wubu_ball_ssm_forward_parallel(&cfg, &params, x, tokens, NULL,
                                         parallel, final_parallel) == 0,
          "parallel forward succeeds");
    double parity = max_abs_difference(recurrent, parallel, span);
    CHECK(parity < 1e-12, "unclipped parity err=%.3e", parity);
    printf("METRIC unclipped_parallel_parity_max_abs=%.12g\n", parity);
    wubu_ball_ssm_state_free(&state);
    free(x);
    free(recurrent);
    free(parallel);
    wubu_ball_ssm_params_free(&set);
}

int main(void)
{
    test_clip_is_active_and_parallel_matches();
    test_clipped_analytic_gradient();
    test_unclipped_path_unchanged();
    printf("RESULT pass=%d fail=%d total=%d\n", g_pass, g_fail,
           g_pass + g_fail);
    return g_fail == 0 ? 0 : 1;
}