/*
 * test_ssm_schedule_mask.c -- contiguous/interleaved Ball-SSM schedule gate.
 *
 * Exercises the existing --ssm-layers mask (cfg.ssm_mask) and ssm curvature in
 * the live forward/backward path at a fixed layer count:
 *   1. the default config selects Ball-SSM on every layer (mask all ones);
 *   2. every non-zero mask keeps the model parameter count identical;
 *   3. contiguous (0b0001, 0b0011) and interleaved (0b0101) masks produce
 *      distinct, finite losses and gradients, so the per-layer schedule is
 *      actually wired into the live path;
 *   4. ssm curvature changes the live loss on a masked schedule;
 *   5. the all-attention control (mask 0 with attn_window on) trains finite.
 */
#include "wubu_model.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int tests_run = 0;
static int tests_failed = 0;

#define CHECK(cond, msg) do { \
    tests_run++; \
    if (!(cond)) { \
        fprintf(stderr, "FAIL: %s\n", (msg)); \
        tests_failed++; \
    } \
} while (0)

#define SCHED_CTX 16u
#define SCHED_TOKENS 16u

static WuBuConfig schedule_cfg(uint32_t ssm_mask, float ssm_curvature)
{
    WuBuConfig c = wubu_preset(WUBU_SCALE_BASE);
    c.n_layers = 4u;
    c.d_model = 32u;
    c.n_heads = 4u;
    c.d_ff = 64u;
    c.ctx_len = SCHED_CTX;
    c.vocab_size = 256u;
    c.attn_window = SCHED_CTX;
    c.ssm_mask = ssm_mask;
    c.ssm_curvature = ssm_curvature;
    return c;
}

static void fill_tokens(uint8_t *toks)
{
    for (size_t i = 0u; i < SCHED_TOKENS; i++)
        toks[i] = (uint8_t)((i * 37u + 11u) % 251u);
}

typedef struct {
    size_t params;
    double loss;
    double max_bn2;
    double grad_max;
    int finite;
} SchedRun;

static SchedRun run_schedule(uint32_t ssm_mask, float ssm_curvature)
{
    SchedRun r;
    memset(&r, 0, sizeof(r));
    WuBuConfig c = schedule_cfg(ssm_mask, ssm_curvature);
    WuBuModel m;
    memset(&m, 0, sizeof(m));
    if (wubu_init(&m, &c, 42u) != 0) {
        r.finite = 0;
        return r;
    }
    uint8_t toks[SCHED_TOKENS];
    fill_tokens(toks);
    double *grad = (double *)calloc(m.n_params, sizeof(double));
    if (!grad) {
        wubu_free(&m);
        r.finite = 0;
        return r;
    }
    double bn2 = 0.0;
    double loss = wubu_seq_forward_backward(&m, toks, SCHED_TOKENS, grad, &bn2);
    double gmax = 0.0;
    int finite = isfinite(loss) && isfinite(bn2);
    for (size_t i = 0u; i < m.n_params && finite; i++) {
        if (!isfinite(grad[i])) { finite = 0; break; }
        double a = fabs(grad[i]);
        if (a > gmax) gmax = a;
    }
    r.params = m.n_params;
    r.loss = loss;
    r.max_bn2 = bn2;
    r.grad_max = gmax;
    r.finite = finite;
    free(grad);
    wubu_free(&m);
    return r;
}

int main(void)
{
    WuBuConfig def = wubu_preset(WUBU_SCALE_BASE);
    CHECK(def.ssm_mask == 0xFFFFFFFFu,
          "default config selects Ball-SSM on every layer");

    /* Fixed layer count: every non-zero schedule must keep the same params. */
    SchedRun all_ssm = run_schedule(0xFFFFFFFFu, 0.0f);
    SchedRun contig_1 = run_schedule(0x1u, 0.0f);
    SchedRun contig_2 = run_schedule(0x3u, 0.0f);
    SchedRun interleave = run_schedule(0x5u, 0.0f);
    SchedRun all_attn = run_schedule(0x0u, 0.0f);

    CHECK(all_ssm.finite, "all-SSM schedule forward/backward finite");
    CHECK(contig_1.finite, "contiguous single-layer schedule finite");
    CHECK(contig_2.finite, "contiguous two-layer schedule finite");
    CHECK(interleave.finite, "interleaved 0,2 schedule finite");
    CHECK(all_attn.finite, "all-attention control (mask 0, attn on) finite");

    CHECK(all_ssm.params > 0u &&
          all_ssm.params == contig_1.params &&
          all_ssm.params == contig_2.params &&
          all_ssm.params == interleave.params,
          "all non-zero SSM masks share the same parameter count");
    CHECK(all_ssm.params > all_attn.params,
          "all-attention control has fewer params (SSM block absent)");

    CHECK(fabs(contig_2.loss - interleave.loss) > 1e-7,
          "contiguous and interleaved schedules produce distinct live losses");
    CHECK(fabs(all_ssm.loss - contig_1.loss) > 1e-7,
          "all-SSM and single-SSM schedules produce distinct live losses");
    CHECK(fabs(contig_1.loss - all_attn.loss) > 1e-7,
          "SSM schedule and all-attention control produce distinct live losses");

    CHECK(all_ssm.max_bn2 < 0.95 && contig_1.max_bn2 < 0.95 &&
          contig_2.max_bn2 < 0.95 && interleave.max_bn2 < 0.95 &&
          all_attn.max_bn2 < 0.95,
          "every schedule stays inside the ball (max_bn2 < 0.95)");
    CHECK(all_ssm.grad_max > 0.0 && interleave.grad_max > 0.0,
          "SSM schedules receive non-zero gradients");

    SchedRun curv = run_schedule(0x5u, 0.7f);
    CHECK(curv.finite, "curvature-overridden interleaved schedule finite");
    CHECK(curv.params == interleave.params,
          "ssm curvature adds no parameters");
    CHECK(fabs(curv.loss - interleave.loss) > 1e-9,
          "ssm curvature changes the live loss on a masked schedule");

    printf("ssm_schedule_mask: %d checks, %d failed\n", tests_run, tests_failed);
    return tests_failed == 0 ? 0 : 1;
}