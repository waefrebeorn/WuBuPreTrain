#define _POSIX_C_SOURCE 200809L

/*
 * test_omni_systems_tmrope.c -- Numeric regression for the standard
 * M-RoPE/TMRoPE frequency-slice contract in wubu_omni_systems.c.
 *
 * Each axis must take a contiguous frequency slice from the full rotary
 * half-dimension (global pair index), not restart at frequency index 0.
 */
#include "wubu_omni_systems.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg)                                                       \
    do {                                                                       \
        if (cond) {                                                            \
            g_pass++;                                                          \
        } else {                                                               \
            g_fail++;                                                          \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, msg);      \
        }                                                                      \
    } while (0)

#define CHECK_NEAR(actual, expected, tol, msg)                                 \
    do {                                                                       \
        double a_ = (actual);                                                  \
        double e_ = (expected);                                                \
        if (fabs(a_ - e_) <= (tol)) {                                          \
            g_pass++;                                                          \
        } else {                                                               \
            g_fail++;                                                          \
            fprintf(stderr, "FAIL %s:%d: %s (actual=%.12g expected=%.12g)\n",  \
                    __FILE__, __LINE__, msg, a_, e_);                          \
        }                                                                      \
    } while (0)

/* Reference standard M-RoPE frequency: theta_base^(-2 * global_pair / head_dim). */
static void reference_pair_output(const WuBuFusedManifoldCfg *cfg,
                                  uint32_t global_pair, uint32_t head_dim,
                                  double coord, double in_a, double in_b,
                                  double *out_a, double *out_b)
{
    double freq = pow(cfg->theta_base,
                      -2.0 * (double)global_pair / (double)head_dim);
    double angle = coord * freq;
    double c = cos(angle);
    double s = sin(angle);
    *out_a = in_a * c - in_b * s;
    *out_b = in_a * s + in_b * c;
}

static void test_tmrope_global_frequency_slices(void)
{
    WuBuFusedManifoldCfg cfg;
    wubu_sys_fused_manifold_default_cfg(&cfg, 8u);
    cfg.theta_base = 10000.0;
    cfg.scale_t = 1.0;
    cfg.scale_y = 1.0;
    cfg.scale_x = 1.0;
    cfg.pairs_t = 1u;
    cfg.pairs_y = 1u;
    cfg.pairs_x = 2u;

    double in[8] = {1.0, 0.0, 0.7, -0.2, 0.4, 0.9, -0.6, 0.3};
    double out[8] = {0.0};
    const int32_t coords[3] = {1, 2, 3};
    const uint32_t counts[3] = {cfg.pairs_t, cfg.pairs_y, cfg.pairs_x};
    CHECK(wubu_sys_tmrope_apply(&cfg, coords[0], coords[1], coords[2], 8u,
                                in, out) == WUBU_SYS_OK,
          "TMRoPE applies to a valid 3-axis partition");

    uint32_t global_pair = 0u;
    double max_err = 0.0;
    for (uint32_t axis = 0u; axis < 3u; axis++) {
        for (uint32_t p = 0u; p < counts[axis]; p++, global_pair++) {
            double exp_a = 0.0;
            double exp_b = 0.0;
            reference_pair_output(&cfg, global_pair, 8u,
                                  (double)coords[axis],
                                  in[2u * global_pair],
                                  in[2u * global_pair + 1u],
                                  &exp_a, &exp_b);
            double err_a = fabs(out[2u * global_pair] - exp_a);
            double err_b = fabs(out[2u * global_pair + 1u] - exp_b);
            if (err_a > max_err) {
                max_err = err_a;
            }
            if (err_b > max_err) {
                max_err = err_b;
            }
            CHECK_NEAR(out[2u * global_pair], exp_a, 1e-12,
                       "TMRoPE pair matches standard M-RoPE slice (real)");
            CHECK_NEAR(out[2u * global_pair + 1u], exp_b, 1e-12,
                       "TMRoPE pair matches standard M-RoPE slice (imag)");
        }
    }
    CHECK(max_err <= 1e-12, "TMRoPE max error against M-RoPE reference <= 1e-12");
    printf("[metric] TMRoPE-head8 max_abs_err=%.3e\n", max_err);
}

static void test_tmrope_frequency_continuity(void)
{
    WuBuFusedManifoldCfg cfg;
    wubu_sys_fused_manifold_default_cfg(&cfg, 64u);
    cfg.theta_base = 10000.0;
    cfg.scale_t = 1.0;
    cfg.scale_y = 1.0;
    cfg.scale_x = 1.0;

    double in[64];
    double out[64];
    memset(in, 0, sizeof(in));
    for (uint32_t i = 0u; i < 64u; i += 2u) {
        in[i] = 1.0;
    }
    CHECK(wubu_sys_tmrope_apply(&cfg, 1, 1, 1, 64u, in, out) == WUBU_SYS_OK,
          "TMRoPE default 64-dim partition applies");

    const uint32_t total_pairs = 64u / 2u;
    double prev_freq = 2.0;
    uint32_t strictly_decreasing = 0u;
    double max_freq_err = 0.0;
    for (uint32_t pair = 0u; pair < total_pairs; pair++) {
        double angle = atan2(out[2u * pair + 1u], out[2u * pair]);
        double freq = fabs(angle);
        double expected_freq =
            pow(cfg.theta_base, -2.0 * (double)pair / 64.0);
        double err = fabs(freq - expected_freq);
        if (err > max_freq_err) {
            max_freq_err = err;
        }
        if (pair > 0u && freq < prev_freq - 1e-15) {
            strictly_decreasing++;
        }
        prev_freq = freq;
    }
    CHECK(strictly_decreasing == total_pairs - 1u,
          "TMRoPE frequencies strictly decrease across all 32 pair slots");
    CHECK(max_freq_err <= 1e-12,
          "TMRoPE frequencies equal theta_base^(-2*pair/head_dim)");
    printf("[metric] TMRoPE-continuity pairs=%u strictly_decreasing=%u "
           "max_freq_err=%.3e\n",
           total_pairs, strictly_decreasing, max_freq_err);
}

static void test_tmrope_norm_and_fused_parity(void)
{
    WuBuFusedManifoldCfg cfg;
    wubu_sys_fused_manifold_default_cfg(&cfg, 12u);
    cfg.curvature = 0.5;
    cfg.tangent_beta = 0.75;
    cfg.theta_base = 1000.0;
    cfg.scale_t = 1.0;
    cfg.scale_y = 0.5;
    cfg.scale_x = 0.25;
    cfg.pairs_t = 2u;
    cfg.pairs_y = 2u;
    cfg.pairs_x = 2u;

    double in[12];
    for (uint32_t i = 0u; i < 12u; i++) {
        in[i] = 0.13 * (double)i - 0.7;
    }
    double rotated[12];
    double fused[12];
    double ref_tangent[12];
    double ref[12];
    CHECK(wubu_sys_tmrope_apply(&cfg, 4, 3, 2, 12u, in, rotated) ==
              WUBU_SYS_OK,
          "TMRoPE rotation runs in fused parity test");
    double norm_in = 0.0;
    double norm_rot = 0.0;
    for (uint32_t i = 0u; i < 12u; i++) {
        norm_in += in[i] * in[i];
        norm_rot += rotated[i] * rotated[i];
        ref_tangent[i] = rotated[i] * cfg.tangent_beta;
    }
    CHECK_NEAR(norm_rot, norm_in, 1e-12,
               "TMRoPE rotation preserves L2 norm");
    CHECK(wubu_sys_poincare_exp_zero(cfg.curvature, ref_tangent, 12u, ref) ==
              WUBU_SYS_OK,
          "Poincare exp_0 reference runs");
    CHECK(wubu_sys_fused_tmrope_exp_zero(&cfg, 4, 3, 2, 12u, in, fused) ==
              WUBU_SYS_OK,
          "fused tangent/TMRoPE/exp_0 runs");
    for (uint32_t i = 0u; i < 12u; i++) {
        CHECK_NEAR(fused[i], ref[i], 1e-12,
                   "fused output matches rotated Poincare reference");
    }

    double norm_ref = 0.0;
    double norm_fused = 0.0;
    for (uint32_t i = 0u; i < 12u; i++) {
        norm_ref += ref[i] * ref[i];
        norm_fused += fused[i] * fused[i];
    }
    CHECK_NEAR(sqrt(norm_fused), sqrt(norm_ref), 1e-12,
               "fused output preserves reference norm");
    double ball = sqrt(cfg.curvature * norm_fused);
    CHECK(ball < 1.0, "fused output stays inside the Poincare ball");
    CHECK(wubu_sys_tmrope_apply(&cfg, 0, 0, 0, 11u, in, rotated) ==
              WUBU_SYS_ERR_INVALID,
          "odd head_dim rejected");
    CHECK(wubu_sys_fused_tmrope_exp_zero(&cfg, 0, 0, 0, 0u, in, fused) ==
              WUBU_SYS_ERR_INVALID,
          "zero head_dim rejected");
    printf("[metric] TMRoPE-fused chi=%.6f norm_delta=%.3e\n", ball,
           fabs(norm_fused - norm_ref));
}

int main(void)
{
    test_tmrope_global_frequency_slices();
    test_tmrope_frequency_continuity();
    test_tmrope_norm_and_fused_parity();
    printf("pass=%d fail=%d total=%d\n", g_pass, g_fail, g_pass + g_fail);
    return g_fail == 0 ? 0 : 1;
}
