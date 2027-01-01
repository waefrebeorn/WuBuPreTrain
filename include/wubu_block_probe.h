/*
 * wubu_block_probe.h -- Live WuBu transformer-block invariant probe (G5).
 *
 * Runs the real WuBuPreTrain block forward code on a deterministic seeded
 * token tensor and asserts the properties carried over from WuBuMath's
 * test_wubu_hblock.c / test_wubu_hstack.c / test_wubu_hdropout.c:
 *
 *   1. every captured sublayer output is finite and on the active Poincare
 *      ball:  c_l * ||x||^2 < 1  (||x|| < 1/sqrt(c_l));
 *   2. two identical calls are bitwise identical;
 *   3. residual alpha = 0 reproduces the block input;
 *   4. the live embedding-dropout rate = 0 is an identity (the training
 *      dropout scale returns 1.0; a rate > 0 positive control proves it is
 *      wired);
 *   5. the 4-layer mean pairwise distance ratio stays >= a config-injected
 *      floor (anti-oversmoothing, default 0.10);
 *   6. the configured dispatch backend (CPU vs GPU) agrees to cpu_gpu_tol
 *      (max abs diff <= 1e-5).
 *
 * Every threshold comes from WuBuBlockProbeCfg (CLI/config); nothing is
 * hardcoded in the training loop.  The probe is read-only: it never touches
 * parameters, optimizer state, RNG or training math.
 */
#ifndef WUBU_BLOCK_PROBE_H
#define WUBU_BLOCK_PROBE_H

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#ifdef __cplusplus
extern "C" {
#endif

struct WuBuModel;

typedef struct {
    int      enabled;         /* 1 = run the probe */
    uint32_t every_steps;     /* >0: also run every N optimizer steps (0 = start only) */
    uint32_t seq_len;         /* deterministic probe sequence length (<= ctx_len) */
    uint64_t seed;            /* deterministic generator seed */
    double   dist_ratio_min;  /* anti-oversmoothing mean-distance ratio floor */
    double   cpu_gpu_tol;     /* max abs CPU/GPU parity difference (<= 1e-5) */
} WuBuBlockProbeCfg;

typedef struct {
    uint32_t checks;
    uint32_t failures;
    int      finite_ok;
    int      ball_ok;
    int      deterministic_ok;
    int      alpha0_ok;
    int      dropout0_ok;
    int      oversmooth_ok;
    int      cpu_gpu_ok;
    int      gpu_ran;
    uint32_t layers;
    double   max_ball_norm2;   /* max c_l * ||x||^2 across captured sublayers */
    double   max_ball_radius;  /* max ||x|| across captured sublayers */
    double   dist_in;          /* mean pairwise distance of the block input */
    double   dist_out;         /* mean pairwise distance of the last layer output */
    double   dist_ratio;       /* dist_out / dist_in */
    double   alpha0_max_diff;  /* max |alpha0_out - input| */
    double   dropout0_max_diff;/* max |dropout(rate=0) x - x| on block inputs */
    double   cpu_gpu_max_diff; /* max abs CPU/GPU probe difference */
} WuBuBlockProbeReport;

void wubu_block_probe_cfg_default(WuBuBlockProbeCfg *cfg);

/* Scan all rows of a [rows x dim] buffer for the active-ball invariant
 * c * ||x||^2 < 1.  Never stops early: returns the maximum c * ||x||^2 over
 * every row and sets *all_inside to 0 when any row violates the bound. */
double wubu_block_probe_ball_max(const float *x, size_t rows, size_t dim,
                                 double c, int *all_inside);

/* Returns 0 when every invariant passes (or the probe is disabled), 1 on any
 * violation, -1 on invalid arguments/config.  The report is always filled. */
int  wubu_block_probe_run(const struct WuBuModel *m,
                          const WuBuBlockProbeCfg *cfg,
                          WuBuBlockProbeReport *out);

/* One compact JSONL record per probe run (stderr telemetry / gate logs). */
int  wubu_block_probe_write_json(FILE *fp, uint64_t step,
                                 const WuBuBlockProbeCfg *cfg,
                                 const WuBuBlockProbeReport *res);

#ifdef __cplusplus
}
#endif

#endif /* WUBU_BLOCK_PROBE_H */