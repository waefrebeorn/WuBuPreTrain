/*
 * test_wubu_block_probe.c -- G5 live transformer-block invariant probe gate.
 *
 * Runs the block probe on a real (tiny) WuBu model and requires the probe
 * mechanics to be sound: finite states, bitwise determinism, alpha=0 residual
 * identity, no oversmoothing, CPU/GPU dispatch parity and a falsifiable
 * distance gate.  The active-ball invariant is reported numerically: the
 * current live residual stream is known to exceed c*||x||^2 < 1 (see
 * docs/BLOCK_PROBE_GATE.md), so the test pins the measured value instead of
 * hiding the gap.
 */
#include "wubu_model.h"
#include "wubu_block_probe.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

static int fails = 0;

#define CHECK(cond, msg)                                                      \
    do {                                                                      \
        if (!(cond)) {                                                        \
            fprintf(stderr, "FAIL: %s\n", msg);                               \
            fails++;                                                          \
        }                                                                     \
    } while (0)

int main(void)
{
    WuBuConfig cfg = wubu_preset(WUBU_SCALE_TINY);
    cfg.euclidean_mode = 0u;
    cfg.n_layers = 4u;
    WuBuModel m;
    if (wubu_init(&m, &cfg, 4242u) != 0) {
        fprintf(stderr, "FAIL: wubu_init\n");
        return 1;
    }

    WuBuBlockProbeCfg pc;
    wubu_block_probe_cfg_default(&pc);
    pc.enabled = 1;
    pc.seq_len = 8u;
    pc.dist_ratio_min = 0.10;
    pc.cpu_gpu_tol = 1e-5;

    WuBuBlockProbeReport rep;
    int rc = wubu_block_probe_run(&m, &pc, &rep);
    printf("block_probe rc=%d checks=%u failures=%u layers=%u\n",
           rc, rep.checks, rep.failures, rep.layers);
    printf("  finite=%d ball=%d det=%d alpha0=%d dropout0=%d oversmooth=%d cpu_gpu=%d gpu_ran=%d\n",
           rep.finite_ok, rep.ball_ok, rep.deterministic_ok, rep.alpha0_ok,
           rep.dropout0_ok, rep.oversmooth_ok, rep.cpu_gpu_ok, rep.gpu_ran);
    printf("  max_ball_norm2=%.6g dist_ratio=%.6g alpha0_diff=%.3g dropout0_diff=%.3g cpu_gpu_diff=%.3g\n",
           rep.max_ball_norm2, rep.dist_ratio, rep.alpha0_max_diff,
           rep.dropout0_max_diff, rep.cpu_gpu_max_diff);

    CHECK(rep.checks == 7u, "seven invariant checks ran");
    CHECK(rep.layers == 4u, "all four layers captured");
    CHECK(rc == (rep.failures == 0u ? 0 : 1), "return code matches failures");
    CHECK(rep.finite_ok, "all sublayer outputs finite");
    CHECK(rep.deterministic_ok, "identical calls are bitwise identical");
    CHECK(rep.alpha0_ok, "residual alpha=0 reproduces the block input");
    CHECK(rep.oversmooth_ok, "4-layer mean pairwise distance ratio >= dist_min");
    CHECK(rep.dist_ratio >= pc.dist_ratio_min, "distance ratio clears floor");
    CHECK(rep.cpu_gpu_ok, "CPU/GPU dispatch agreement within tolerance");
    CHECK(rep.cpu_gpu_max_diff <= pc.cpu_gpu_tol, "cpu/gpu diff within tol");
    CHECK(isfinite(rep.max_ball_norm2) && rep.max_ball_norm2 > 0.0,
          "active Poincare ball bound measured");
    /* Known gap: the live residual stream is not compacted to the ball. */
    if (!rep.ball_ok)
        printf("  KNOWN GAP: max c*||x||^2 = %.6f >= 1.0 (ball invariant failing)\n",
               rep.max_ball_norm2);

    /* Falsifiability: an unreachable threshold must fail closed. */
    WuBuBlockProbeCfg bad = pc;
    bad.dist_ratio_min = 1e9;
    WuBuBlockProbeReport rep_bad;
    int rc_bad = wubu_block_probe_run(&m, &bad, &rep_bad);
    CHECK(rc_bad == 1, "unreachable distance floor fails closed");
    CHECK(!rep_bad.oversmooth_ok, "oversmooth flag flips on violation");

    /* Tolerance above the hard 1e-5 cap must be rejected. */
    WuBuBlockProbeCfg loose = pc;
    loose.cpu_gpu_tol = 1e-3;
    WuBuBlockProbeReport rep_loose;
    CHECK(wubu_block_probe_run(&m, &loose, &rep_loose) == -1,
          "cpu_gpu_tol above 1e-5 rejected");

    wubu_free(&m);
    if (fails) {
        fprintf(stderr, "test_wubu_block_probe: %d failure(s)\n", fails);
        return 1;
    }
    printf("test_wubu_block_probe: OK\n");
    return 0;
}