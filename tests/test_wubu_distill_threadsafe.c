/*
 * tests/test_wubu_distill_threadsafe.c
 *
 * Regression for the shared-state data race in wubu_seq_distill_grad.
 *
 * Hive workers call wubu_seq_distill_grad on the same model concurrently. The
 * learned tangent alignment projection P and the last-loss telemetry used to
 * be updated in place with no synchronisation (ThreadSanitizer data race;
 * lost updates). With the snapshot/additive commit fix, two concurrent calls
 * that both start from P0 can only produce one of two results:
 *
 *   - both snapshotted P0:   P_final = P0 + 2 * delta(P0)
 *   - serialized (one call snapshotted P0 + delta(P0)): P_final = P2
 *
 * where P1 = P0 + delta(P0) and P2 = P1 + delta(P1) are computed by two
 * sequential reference calls. The test asserts the final projection and the
 * reported losses are exactly one of those legal outcomes.
 */
#define _POSIX_C_SOURCE 200809L
#include "wubu_model.h"

#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, ...) do { \
    if (cond) g_pass++; \
    else { g_fail++; printf("FAIL: "); printf(__VA_ARGS__); printf("\n"); } \
} while (0)

typedef struct {
    const WuBuModel *model;
    const uint8_t   *tokens;
    size_t           seq_len;
    double          *grad;
    double           loss;
    double           bn2;
} DistillJob;

static void *distill_worker(void *arg)
{
    DistillJob *job = (DistillJob *)arg;
    const uint32_t loops = job->model->cfg.n_loops ? job->model->cfg.n_loops : 1u;
    job->loss = wubu_seq_distill_grad(job->model, job->tokens, job->seq_len,
                                      loops, job->grad, &job->bn2, 0.0,
                                      NULL, NULL);
    return NULL;
}

static int build_student_teacher(WuBuModel *student, WuBuModel *teacher,
                                 uint64_t seed)
{
    WuBuConfig tcfg = wubu_preset(WUBU_SCALE_TINY);
    tcfg.n_layers = 1u;
    tcfg.d_model = 24u;
    tcfg.n_heads = 2u;
    tcfg.d_ff = 32u;
    tcfg.ctx_len = 8u;
    WuBuConfig scfg = tcfg;
    scfg.d_model = 16u;
    scfg.n_heads = 2u;
    scfg.d_ff = 32u;
    if (wubu_init(teacher, &tcfg, seed) != 0) return -1;
    if (wubu_init(student, &scfg, seed) != 0) {
        wubu_free(teacher);
        return -1;
    }
    return 0;
}

static double max_abs_diff(const double *a, const double *b, size_t n)
{
    double worst = 0.0;
    for (size_t i = 0u; i < n; i++) {
        double d = fabs(a[i] - b[i]);
        if (d > worst) worst = d;
    }
    return worst;
}

static double vec_max_abs(const double *a, size_t n)
{
    double worst = 0.0;
    for (size_t i = 0u; i < n; i++) {
        double v = fabs(a[i]);
        if (v > worst) worst = v;
    }
    return worst;
}

static void test_concurrent_projection_outcomes(void)
{
    printf("[1] Concurrent wubu_seq_distill_grad projection updates stay serial-equivalent\n");
    WuBuModel ref, conc, tref, tconc;
    if (build_student_teacher(&ref, &tref, 7u) != 0 ||
        build_student_teacher(&conc, &tconc, 7u) != 0) {
        CHECK(0, "student/teacher model init");
        return;
    }

    WuBuDistillConfig dcfg;
    wubu_distill_default_cfg(&dcfg);
    dcfg.alpha = 0.5;
    dcfg.infonce = 1.0;
    dcfg.infonce_temp = 0.5;
    dcfg.infonce_neg = 2u;
    dcfg.proj_lr = 0.25;

    if (wubu_model_distill_attach(&ref, &tref, &dcfg) != 0 ||
        wubu_model_distill_attach(&conc, &tconc, &dcfg) != 0) {
        CHECK(0, "distillation attach");
        wubu_free(&conc); wubu_free(&tconc);
        wubu_free(&ref);  wubu_free(&tref);
        return;
    }

    const size_t ne = wubu_model_distill_proj_elems(&ref);
    CHECK(ne == 16u * 24u, "projection element count %zu", ne);

    float *p0 = (float *)malloc(ne * sizeof(float));
    float *p1 = (float *)malloc(ne * sizeof(float));
    float *p2 = (float *)malloc(ne * sizeof(float));
    float *pc = (float *)malloc(ne * sizeof(float));
    double *delta = (double *)malloc(ne * sizeof(double));
    double *ref_p2 = (double *)malloc(ne * sizeof(double));
    double *par_p2 = (double *)malloc(ne * sizeof(double));
    double *actual = (double *)malloc(ne * sizeof(double));
    double *grad_ref = (double *)calloc(ref.n_params, sizeof(double));
    if (!p0 || !p1 || !p2 || !pc || !delta || !ref_p2 || !par_p2 || !actual || !grad_ref) {
        CHECK(0, "buffers allocated");
        free(p0); free(p1); free(p2); free(pc); free(delta); free(ref_p2);
        free(par_p2); free(actual); free(grad_ref);
        wubu_free(&conc); wubu_free(&tconc);
        wubu_free(&ref);  wubu_free(&tref);
        return;
    }

    CHECK(wubu_model_distill_proj_read(&ref, p0, ne) == 0, "read initial projection");

    static const uint8_t tokens[9] = { 'w','u','b','u',' ','b','a','l','l' };
    const size_t T = 8u;
    double bn2_1 = 0.0, bn2_2 = 0.0;
    double loss1 = wubu_seq_distill_grad(&ref, tokens, T, 1u, grad_ref,
                                         &bn2_1, 0.0, NULL, NULL);
    CHECK(isfinite(loss1) && loss1 > 0.0, "reference loss #1 finite (%g)", loss1);
    CHECK(isfinite(bn2_1) && bn2_1 >= 0.0, "reference max_bn2 #1 finite (%g)", bn2_1);
    CHECK(wubu_model_distill_proj_read(&ref, p1, ne) == 0, "read projection after call #1");

    double delta_max = 0.0;
    for (size_t i = 0u; i < ne; i++) {
        delta[i] = (double)p1[i] - (double)p0[i];
        if (fabs(delta[i]) > delta_max) delta_max = fabs(delta[i]);
    }
    CHECK(delta_max > 1e-6, "one call moves the alignment projection (max |delta|=%.3e)",
          delta_max);

    /* Second serial reference call starts from P1. */
    double loss2 = wubu_seq_distill_grad(&ref, tokens, T, 1u, grad_ref,
                                         &bn2_2, 0.0, NULL, NULL);
    CHECK(isfinite(loss2) && loss2 > 0.0, "reference loss #2 finite (%g)", loss2);
    CHECK(wubu_model_distill_proj_read(&ref, p2, ne) == 0, "read projection after call #2");

    /* Legal outcomes for two overlapping calls starting at P0. */
    for (size_t i = 0u; i < ne; i++) {
        ref_p2[i] = (double)p2[i];
        par_p2[i] = (double)p0[i] + 2.0 * delta[i];
    }

    const int n_workers = 2;
    DistillJob jobs[2];
    pthread_t threads[2];
    memset(jobs, 0, sizeof jobs);
    int started = 0;
    for (int w = 0; w < n_workers; w++) {
        jobs[w].model = &conc;
        jobs[w].tokens = tokens;
        jobs[w].seq_len = T;
        jobs[w].grad = (double *)calloc(conc.n_params, sizeof(double));
        if (!jobs[w].grad) break;
        if (pthread_create(&threads[w], NULL, distill_worker, &jobs[w]) != 0) break;
        started++;
    }
    CHECK(started == n_workers, "spawned %d/%d distillation workers", started, n_workers);
    for (int w = 0; w < started; w++) pthread_join(threads[w], NULL);

    for (int w = 0; w < started; w++) {
        CHECK(isfinite(jobs[w].loss) && jobs[w].loss > 0.0,
              "worker %d loss finite (%g)", w, jobs[w].loss);
        const double tol = 1e-5 * (1.0 + fabs(loss1) + fabs(loss2));
        CHECK(fabs(jobs[w].loss - loss1) <= tol || fabs(jobs[w].loss - loss2) <= tol,
              "worker %d loss is a legal serial outcome (%.6f vs L1=%.6f L2=%.6f)",
              w, jobs[w].loss, loss1, loss2);
        free(jobs[w].grad);
    }
    CHECK(wubu_model_distill_proj_read(&conc, pc, ne) == 0, "read concurrent projection");

    for (size_t i = 0u; i < ne; i++) actual[i] = (double)pc[i];
    const double d_serial = max_abs_diff(actual, ref_p2, ne);
    const double d_parallel = max_abs_diff(actual, par_p2, ne);
    const double scale = 1.0 + vec_max_abs(actual, ne);
    CHECK(d_serial <= 1e-5 * scale || d_parallel <= 1e-5 * scale,
          "concurrent projection is a legal serial outcome "
          "(d_serial=%.3e d_parallel=%.3e scale=%.3e)", d_serial, d_parallel, scale);

    double kl = 0.0, infonce = 0.0;
    double last = wubu_model_distill_last_loss(&conc, &kl, &infonce);
    const double ltol = 1e-5 * (1.0 + fabs(loss1) + fabs(loss2));
    CHECK(isfinite(last) && (fabs(last - loss1) <= ltol || fabs(last - loss2) <= ltol),
          "thread-safe last_loss telemetry is a legal outcome (%.6f)", last);
    CHECK(isfinite(kl) && isfinite(infonce), "telemetry kl/infonce finite");

    free(p0); free(p1); free(p2); free(pc); free(delta); free(ref_p2);
    free(par_p2); free(actual); free(grad_ref);
    wubu_free(&conc); wubu_free(&tconc);
    wubu_free(&ref);  wubu_free(&tref);
}

int main(void)
{
    test_concurrent_projection_outcomes();
    printf("\n=== Distill Threadsafe Summary: %d passed, %d failed ===\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}

