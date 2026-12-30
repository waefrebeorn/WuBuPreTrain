/*
 * test_hive.c -- Correctness and numeric-oracle tests for WuBuComputeHive
 * (include/wubu_hive.h): elastic worker store, parallel parameter-slice
 * gradient reduction, non-finite isolation, worker bound, Einstein midpoint
 * sync, checkpoint round-trip and framed hive codec.
 *
 * The reduction oracle is an independent reconstruction of the documented
 * aggregation math; it must match agg_grad bit-for-bit regardless of worker
 * count or elastic drop/join, because the parallel reducer preserves the
 * per-element worker summation order.
 */
#define _POSIX_C_SOURCE 200809L

#include "wubu_hive.h"
#include "wubu_space.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, fmt, ...) do { \
    if (cond) { g_pass++; } \
    else { \
        g_fail++; \
        fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
    } \
} while (0)

static double now_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

/* ------------------------------------------------------------------ */
/* Deterministic worker + independent reduction oracle                 */
/* ------------------------------------------------------------------ */

typedef struct {
    size_t total_samples;
    size_t n_params;
    int    nan_rank;    /* -1: none */
    size_t nan_index;
    int    zero_rank;   /* -1: none */
    int    all_zero;
} OracleCtx;

static size_t oracle_lo(size_t tot, int rank, int active)
{
    return (tot * (size_t)rank) / (size_t)active;
}

static size_t oracle_hi(size_t tot, int rank, int active)
{
    return (tot * (size_t)(rank + 1)) / (size_t)active;
}

static double oracle_sample_grad(size_t j, size_t p)
{
    return ((double)((j * 131u + p * 17u) % 1009u) - 500.0) * 0.001;
}

static double oracle_sample_loss(size_t j)
{
    return 0.25 + 0.001 * (double)(j % 11u);
}

static void oracle_worker(int rank, int active, void *ctx_, double *g, size_t np,
                          double *loss, size_t *samples)
{
    OracleCtx *ctx = (OracleCtx *)ctx_;
    if (ctx->all_zero || rank == ctx->zero_rank) {
        *samples = 0;
        *loss = 999.0;
        for (size_t p = 0; p < np; p++) g[p] = 777.0;
        return;
    }
    size_t lo = oracle_lo(ctx->total_samples, rank, active);
    size_t hi = oracle_hi(ctx->total_samples, rank, active);
    double l = 0.0;
    for (size_t j = lo; j < hi; j++) {
        l += oracle_sample_loss(j);
        for (size_t p = 0; p < np; p++) g[p] += oracle_sample_grad(j, p);
    }
    *loss = l;
    *samples = hi - lo;
    if (rank == ctx->nan_rank && ctx->nan_index < np) {
        g[ctx->nan_index] = NAN;
    }
}

/* Independent reconstruction of the documented aggregation math. */
static void oracle_expected(const OracleCtx *ctx, int active, int weighted,
                            double *out_grad, double *out_loss, size_t *out_samples)
{
    size_t np = ctx->n_params;
    size_t total_s = 0;
    double total_l = 0.0;
    for (int w = 0; w < active; w++) {
        if (ctx->all_zero || w == ctx->zero_rank) continue;
        size_t lo = oracle_lo(ctx->total_samples, w, active);
        size_t hi = oracle_hi(ctx->total_samples, w, active);
        total_s += hi - lo;
        for (size_t j = lo; j < hi; j++) total_l += oracle_sample_loss(j);
    }
    if (total_s == 0) {
        for (size_t p = 0; p < np; p++) out_grad[p] = 0.0;
        if (out_loss) *out_loss = 0.0;
        if (out_samples) *out_samples = 0;
        return;
    }
    for (size_t p = 0; p < np; p++) {
        double acc = 0.0;
        for (int w = 0; w < active; w++) {
            if (ctx->all_zero || w == ctx->zero_rank) continue;
            size_t lo = oracle_lo(ctx->total_samples, w, active);
            size_t hi = oracle_hi(ctx->total_samples, w, active);
            size_t s = hi - lo;
            double gw = 0.0;
            for (size_t j = lo; j < hi; j++) gw += oracle_sample_grad(j, p);
            if (weighted) acc += gw * (double)s;
            else acc += gw;
        }
        out_grad[p] = acc * (1.0 / (double)total_s);
    }
    if (out_loss) *out_loss = total_l / (double)total_s;
    if (out_samples) *out_samples = total_s;
}

static double max_abs_diff(const double *a, const double *b, size_t n)
{
    double m = 0.0;
    for (size_t i = 0; i < n; i++) {
        double d = fabs(a[i] - b[i]);
        if (d > m) m = d;
    }
    return m;
}

static double l2_norm(const double *a, size_t n)
{
    double s = 0.0;
    for (size_t i = 0; i < n; i++) s += a[i] * a[i];
    return sqrt(s);
}

/* ------------------------------------------------------------------ */
/* 1. Stable-address store + freelist + generation counters            */
/* ------------------------------------------------------------------ */

typedef struct { int id; double val; } HiveEnt;

static void test_store_stability(void)
{
    WuBuHiveStore st;
    CHECK(wubu_hive_store_init(&st, sizeof(HiveEnt), 32) == 0, "store init");
    HiveEnt *ptrs[300];
    for (int i = 0; i < 300; i++) {
        ptrs[i] = (HiveEnt *)wubu_hive_emit(&st);
        CHECK(ptrs[i] != NULL, "emit %d", i);
        if (!ptrs[i]) return;
        ptrs[i]->id = i;
        ptrs[i]->val = (double)i * 1.5;
    }
    uint32_t gen0 = wubu_hive_slot_gen(&st, ptrs[0]);
    for (int i = 0; i < 300; i += 2) {
        CHECK(wubu_hive_drop(&st, ptrs[i]) == 0, "drop %d", i);
    }
    CHECK(wubu_hive_drop(&st, ptrs[0]) != 0, "double drop rejected");
    HiveEnt *reused = (HiveEnt *)wubu_hive_emit(&st);
    CHECK(reused != NULL && wubu_hive_slot_gen(&st, reused) > gen0,
          "generation incremented on slot reuse");
    for (int i = 1; i < 150; i++) {
        HiveEnt *e = (HiveEnt *)wubu_hive_emit(&st);
        CHECK(e != NULL, "reuse emit %d", i);
    }
    int intact = 0;
    for (int i = 1; i < 300; i += 2) {
        if (ptrs[i]->id == i && ptrs[i]->val == (double)i * 1.5) intact++;
    }
    CHECK(intact == 150, "all surviving pointers stable (%d)", intact);
    CHECK(wubu_hive_slot_gen(&st, (void *)(uintptr_t)1u) == 0u, "foreign pointer gen 0");
    wubu_hive_store_destroy(&st);
}

/* ------------------------------------------------------------------ */
/* 2. Reduction oracle across worker counts and weight modes           */
/* ------------------------------------------------------------------ */

static void test_reduction_oracle(void)
{
    const size_t np = 100000u;
    double *expected = (double *)malloc(np * sizeof(double));
    if (!expected) { CHECK(0, "alloc expected"); return; }

    const int worker_counts[] = { 1, 2, 4, 7 };
    for (int mode = 0; mode < 2; mode++) {
        for (size_t ci = 0; ci < sizeof(worker_counts) / sizeof(worker_counts[0]); ci++) {
            int W = worker_counts[ci];
            WuBuComputeHive hive;
            CHECK(wubu_compute_hive_init(&hive, W, np) == 0, "init W=%d", W);
            wubu_compute_hive_set_weight_mode(&hive, (WuBuHiveWeightMode)mode);

            OracleCtx ctx;
            memset(&ctx, 0, sizeof(ctx));
            ctx.total_samples = 97u;
            ctx.n_params = np;
            ctx.nan_rank = -1;
            ctx.zero_rank = -1;

            double avg_loss = -1.0;
            CHECK(wubu_compute_hive_step(&hive, oracle_worker, &ctx, &avg_loss) == 0,
                  "step W=%d mode=%d", W, mode);

            double exp_loss = 0.0;
            size_t exp_samples = 0;
            oracle_expected(&ctx, W, mode, expected, &exp_loss, &exp_samples);
            CHECK(memcmp(expected, hive.agg_grad, np * sizeof(double)) == 0,
                  "agg_grad bitwise matches serial oracle (W=%d mode=%d, maxdiff=%.3e)",
                  W, mode, max_abs_diff(expected, hive.agg_grad, np));
            CHECK(fabs(avg_loss - exp_loss) < 1e-12 && hive.last_samples == exp_samples,
                  "avg loss/samples match oracle (W=%d mode=%d: %.12f vs %.12f)",
                  W, mode, avg_loss, exp_loss);
            CHECK(fabs(l2_norm(expected, np) - hive.last_grad_norm) < 1e-9,
                  "grad norm matches oracle (W=%d mode=%d)", W, mode);
            wubu_compute_hive_destroy(&hive);
        }
    }
    free(expected);
}

/* ------------------------------------------------------------------ */
/* 3. Elastic drop/join keeps the aggregate bit-exact                  */
/* ------------------------------------------------------------------ */

static void test_elastic_exactness(void)
{
    const size_t np = 4096u;
    double *expected = (double *)malloc(np * sizeof(double));
    if (!expected) { CHECK(0, "alloc expected"); return; }
    WuBuComputeHive hive;
    CHECK(wubu_compute_hive_init(&hive, 4, np) == 0, "elastic init W=4");

    OracleCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.total_samples = 100u;
    ctx.n_params = np;
    ctx.nan_rank = -1;
    ctx.zero_rank = -1;

    double loss = 0.0;
    CHECK(wubu_compute_hive_step(&hive, oracle_worker, &ctx, &loss) == 0, "elastic W=4 step");
    oracle_expected(&ctx, 4, 0, expected, NULL, NULL);
    CHECK(memcmp(expected, hive.agg_grad, np * sizeof(double)) == 0, "W=4 exact");

    CHECK(wubu_compute_hive_drop_worker(&hive) == 0 && hive.active_workers == 3,
          "drop -> 3 workers");
    CHECK(wubu_compute_hive_step(&hive, oracle_worker, &ctx, &loss) == 0, "elastic W=3 step");
    oracle_expected(&ctx, 3, 0, expected, NULL, NULL);
    CHECK(memcmp(expected, hive.agg_grad, np * sizeof(double)) == 0, "W=3 exact after drop");

    CHECK(wubu_compute_hive_add_worker(&hive) == 0 && hive.active_workers == 4,
          "join -> 4 workers");
    CHECK(wubu_compute_hive_step(&hive, oracle_worker, &ctx, &loss) == 0, "elastic W=4 step again");
    oracle_expected(&ctx, 4, 0, expected, NULL, NULL);
    CHECK(memcmp(expected, hive.agg_grad, np * sizeof(double)) == 0, "W=4 exact after rejoin");
    wubu_compute_hive_destroy(&hive);
    free(expected);
}

/* ------------------------------------------------------------------ */
/* 4. Zero-sample exclusion in the parallel reducer                    */
/* ------------------------------------------------------------------ */

static void test_zero_sample_exclusion(void)
{
    const size_t np = 2048u;
    double *expected = (double *)malloc(np * sizeof(double));
    if (!expected) { CHECK(0, "alloc expected"); return; }
    WuBuComputeHive hive;
    CHECK(wubu_compute_hive_init(&hive, 4, np) == 0, "zero-sample init W=4");

    OracleCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.total_samples = 64u;
    ctx.n_params = np;
    ctx.nan_rank = -1;
    ctx.zero_rank = 1; /* rank 1 claims zero samples and fills junk grads */

    double loss = 0.0;
    CHECK(wubu_compute_hive_step(&hive, oracle_worker, &ctx, &loss) == 0, "zero-sample step");
    oracle_expected(&ctx, 4, 0, expected, NULL, NULL);
    CHECK(memcmp(expected, hive.agg_grad, np * sizeof(double)) == 0,
          "zero-sample worker excluded exactly");
    WuBuHiveStats st;
    wubu_compute_hive_stats(&hive, &st);
    CHECK(st.zero_sample_skips == 1u, "zero_sample_skips counted (%llu)",
          (unsigned long long)st.zero_sample_skips);

    ctx.all_zero = 1;
    CHECK(wubu_compute_hive_step(&hive, oracle_worker, &ctx, &loss) == 0 &&
              loss == 0.0 && hive.last_samples == 0u,
          "all-zero-sample step returns zero");
    bool all_zero = true;
    for (size_t p = 0; p < np; p++) if (hive.agg_grad[p] != 0.0) all_zero = false;
    CHECK(all_zero, "all-zero-sample agg_grad zeroed");
    wubu_compute_hive_destroy(&hive);
    free(expected);
}

/* ------------------------------------------------------------------ */
/* 5. Non-finite gradient in any reducer slice aborts the whole step   */
/* ------------------------------------------------------------------ */

static void test_nonfinite_parallel(void)
{
    const size_t np = 8192u;
    WuBuComputeHive hive;
    CHECK(wubu_compute_hive_init(&hive, 4, np) == 0, "nonfinite init W=4");

    OracleCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.total_samples = 48u;
    ctx.n_params = np;
    ctx.zero_rank = -1;

    /* Poison both the first and last parameter (different reducer slices). */
    ctx.nan_rank = 1;
    ctx.nan_index = 0;
    double loss = 0.0;
    CHECK(wubu_compute_hive_step(&hive, oracle_worker, &ctx, &loss) == -5,
          "NaN at index 0 aborts (rc=-5)");
    bool all_zero = true;
    for (size_t p = 0; p < np; p++) if (hive.agg_grad[p] != 0.0) all_zero = false;
    CHECK(all_zero, "agg_grad zeroed after NaN abort");

    ctx.nan_index = np - 1u;
    CHECK(wubu_compute_hive_step(&hive, oracle_worker, &ctx, &loss) == -5,
          "NaN at last index aborts (rc=-5)");
    all_zero = true;
    for (size_t p = 0; p < np; p++) if (hive.agg_grad[p] != 0.0) all_zero = false;
    CHECK(all_zero, "agg_grad zeroed after last-slice NaN abort");

    WuBuHiveStats st;
    wubu_compute_hive_stats(&hive, &st);
    CHECK(st.nonfinite_aborts == 2u, "nonfinite_aborts counted (%llu)",
          (unsigned long long)st.nonfinite_aborts);

    /* Clean step after the abort must still be exact. */
    ctx.nan_rank = -1;
    CHECK(wubu_compute_hive_step(&hive, oracle_worker, &ctx, &loss) == 0,
          "clean step after NaN abort succeeds");
    double *expected = (double *)malloc(np * sizeof(double));
    oracle_expected(&ctx, 4, 0, expected, NULL, NULL);
    CHECK(memcmp(expected, hive.agg_grad, np * sizeof(double)) == 0,
          "post-abort aggregate still exact");
    free(expected);
    wubu_compute_hive_destroy(&hive);
}

/* ------------------------------------------------------------------ */
/* 6. Elastic add_worker honours WUBU_HIVE_MAX_WORKERS                 */
/* ------------------------------------------------------------------ */

static void test_worker_bound(void)
{
    WuBuComputeHive hive;
    CHECK(wubu_compute_hive_init(&hive, WUBU_HIVE_MAX_WORKERS, 8u) == 0,
          "init at worker bound");
    CHECK(hive.active_workers == WUBU_HIVE_MAX_WORKERS, "active_workers at bound (%d)",
          hive.active_workers);
    CHECK(wubu_compute_hive_add_worker(&hive) != 0, "add beyond bound rejected");
    CHECK(hive.active_workers == WUBU_HIVE_MAX_WORKERS,
          "active_workers unchanged after rejected add (%d)", hive.active_workers);
    CHECK(wubu_compute_hive_drop_worker(&hive) == 0 &&
              hive.active_workers == WUBU_HIVE_MAX_WORKERS - 1,
          "drop from bound succeeds");
    CHECK(wubu_compute_hive_add_worker(&hive) == 0 &&
              hive.active_workers == WUBU_HIVE_MAX_WORKERS,
          "re-add to bound succeeds");
    wubu_compute_hive_destroy(&hive);
}

/* ------------------------------------------------------------------ */
/* 7. Einstein midpoint wrapper sanity vs an independent optimum       */
/* ------------------------------------------------------------------ */

/* Independent closed-form Einstein midpoint in Klein coordinates. */
static void einstein_reference(double c, const double *const *pts, const double *w,
                               int n, double *out, size_t d)
{
    double k_acc[8] = { 0 };
    double denom = 0.0;
    for (int i = 0; i < n; i++) {
        double xx = 0.0;
        for (size_t j = 0; j < d; j++) xx += pts[i][j] * pts[i][j];
        double gamma = (1.0 + c * xx) / (1.0 - c * xx);
        double scale = 2.0 / (1.0 + c * xx);
        double wg = w[i] * gamma;
        denom += wg;
        for (size_t j = 0; j < d; j++) k_acc[j] += wg * (scale * pts[i][j]);
    }
    double kk = 0.0;
    for (size_t j = 0; j < d; j++) k_acc[j] /= denom;
    for (size_t j = 0; j < d; j++) kk += k_acc[j] * k_acc[j];
    double inside = 1.0 - c * kk;
    if (inside < 1e-15) inside = 1e-15;
    double kp = 1.0 / (1.0 + sqrt(inside));
    for (size_t j = 0; j < d; j++) out[j] = kp * k_acc[j];
}

static void test_einstein_sync(void)
{
    const size_t d = 4u;
    const double c = 1.0;
    double p0[4] = { 0.10, -0.20, 0.05, 0.15 };
    double p1[4] = { -0.30, 0.10, 0.25, -0.05 };
    double p2[4] = { 0.20, 0.30, -0.10, 0.10 };
    const double *pts[3] = { p0, p1, p2 };
    double w3[3] = { 0.25, 0.50, 0.25 };
    double mid[4] = { 0 };

    /* Single point: midpoint is the point itself. */
    const double *one[1] = { p0 };
    double w1[1] = { 1.0 };
    double out1[4] = { 0 };
    wubu_hive_einstein_sync(c, one, w1, 1, out1, d);
    CHECK(max_abs_diff(out1, p0, d) < 1e-9, "Einstein midpoint of 1 point = point");

    /* Identical points: midpoint is that point. */
    const double *same[3] = { p1, p1, p1 };
    double out_same[4] = { 0 };
    wubu_hive_einstein_sync(c, same, w3, 3, out_same, d);
    CHECK(max_abs_diff(out_same, p1, d) < 1e-9, "Einstein midpoint of identical points");

    /* Opposite points with equal weights: midpoint is the origin. */
    double neg[4];
    for (size_t i = 0; i < d; i++) neg[i] = -p0[i];
    const double *opp[2] = { p0, neg };
    double w2[2] = { 1.0, 1.0 };
    double octx[4] = { 0, 0, 0, 0 };
    double out_opp[4] = { 0 };
    wubu_hive_einstein_sync(c, opp, w2, 2, out_opp, d);
    CHECK(max_abs_diff(out_opp, octx, d) < 1e-9,
          "symmetric pair midpoint at origin");

    /* General weighted 3-point case must match the independent Klein-coordinate
     * closed form (the defining Einstein-midpoint property). */
    double ref[4] = { 0 };
    wubu_hive_einstein_sync(c, pts, w3, 3, mid, d);
    einstein_reference(c, pts, w3, 3, ref, d);
    CHECK(max_abs_diff(mid, ref, d) < 1e-12,
          "weighted Einstein midpoint matches Klein closed form (maxdiff=%.3e)",
          max_abs_diff(mid, ref, d));

    /* Weight permutation leaves an equal-weight midpoint unchanged. */
    double weq[3] = { 1.0, 1.0, 1.0 };
    double m_abc[4] = { 0 }, m_cba[4] = { 0 };
    const double *pts_rev[3] = { p2, p1, p0 };
    wubu_hive_einstein_sync(c, pts, weq, 3, m_abc, d);
    wubu_hive_einstein_sync(c, pts_rev, weq, 3, m_cba, d);
    CHECK(max_abs_diff(m_abc, m_cba, d) < 1e-12,
          "equal-weight midpoint permutation invariant");
}

/* ------------------------------------------------------------------ */
/* 8. Checkpoint + framed codec round-trips and malformed rejection    */
/* ------------------------------------------------------------------ */

static void test_checkpoint_and_frame(void)
{
    double hp_in[8] = { 1.25, -2.5, 3.75, 0.5, -0.125, 8.0, -9.5, 0.0 };
    double hp_out[8] = { 0 };
    uint32_t sid = 0;
    uint64_t step = 0;
    const char *path = "/tmp/test_hive_ckpt.bin";
    CHECK(wubu_hive_checkpoint_save(path, 7u, 42u, hp_in, 8u) == 0, "ckpt save");
    CHECK(wubu_hive_checkpoint_load(path, &sid, &step, hp_out, 8u) == 0 &&
              sid == 7u && step == 42u &&
              memcmp(hp_in, hp_out, sizeof(hp_in)) == 0,
          "ckpt round-trip exact");
    /* Flip one payload byte on disk; the embedded FNV-1a checksum must reject it. */
    {
        FILE *fp = fopen(path, "r+b");
        CHECK(fp != NULL, "ckpt reopen for tamper");
        if (fp) {
            CHECK(fseek(fp, -(long)(sizeof(double) * 3u), SEEK_END) == 0, "ckpt seek");
            int ch = fgetc(fp);
            CHECK(ch != EOF, "ckpt read tamper byte");
            if (ch != EOF) {
                CHECK(fseek(fp, -1L, SEEK_CUR) == 0, "ckpt seek back");
                fputc(ch ^ 0x5a, fp);
            }
            fclose(fp);
            CHECK(wubu_hive_checkpoint_load(path, &sid, &step, hp_out, 8u) != 0,
                  "ckpt checksum rejects tampered payload");
        }
    }
    remove(path);
    CHECK(wubu_hive_checkpoint_load(path, &sid, &step, hp_out, 8u) != 0,
          "missing ckpt rejected");

    uint8_t payload[7] = { 1, 2, 3, 4, 5, 6, 7 };
    uint8_t frame[64];
    size_t written = 0;
    CHECK(wubu_hive_frame_encode(0x1234u, 9ull, payload, sizeof(payload), 64u,
                                 frame, sizeof(frame), &written) == 0 &&
              written == WUBU_HIVE_FRAME_HEADER_BYTES + sizeof(payload),
          "frame encode");
    WuBuHiveFrameHeader hdr;
    const uint8_t *pp = NULL;
    CHECK(wubu_hive_frame_decode(frame, written, 64u, &hdr, &pp) == 0 &&
              hdr.magic == WUBU_HIVE_FRAME_MAGIC && hdr.payload_len == sizeof(payload) &&
              hdr.msg_type == 0x1234u && hdr.version == 9ull &&
              memcmp(pp, payload, sizeof(payload)) == 0,
          "frame decode round-trip");
    CHECK(wubu_hive_frame_decode(frame, written - 1u, 64u, &hdr, &pp) != 0,
          "truncated frame rejected");
    frame[0] ^= 0xffu;
    CHECK(wubu_hive_frame_decode(frame, written, 64u, &hdr, &pp) != 0,
          "bad magic rejected");
}

/* ------------------------------------------------------------------ */
/* Optional benchmark mode: ./test_hive --bench                       */
/* ------------------------------------------------------------------ */

static void bench_worker(int rank, int active, void *ctx_, double *g, size_t np,
                         double *loss, size_t *samples)
{
    (void)rank; (void)active; (void)ctx_; (void)g; (void)np;
    *loss = 1.0;
    *samples = 1;
}

static void run_bench(void)
{
    const size_t np = 1000000u;
    const int worker_counts[] = { 1, 2, 4, 8 };
    int iters = 10;
    printf("WuBuHive reduction benchmark (n_params=%zu, iters=%d, min of 3 trials)\n",
           np, iters);
    for (size_t ci = 0; ci < sizeof(worker_counts) / sizeof(worker_counts[0]); ci++) {
        int W = worker_counts[ci];
        WuBuComputeHive hive;
        if (wubu_compute_hive_init(&hive, W, np) != 0) {
            printf("  W=%d init failed\n", W);
            continue;
        }
        double loss = 0.0;
        double best = 1e30;
        for (int trial = 0; trial < 3; trial++) {
            wubu_compute_hive_step(&hive, bench_worker, NULL, &loss);
            double t0 = now_ms();
            for (int i = 0; i < iters; i++) {
                wubu_compute_hive_step(&hive, bench_worker, NULL, &loss);
            }
            double dt = (now_ms() - t0) / (double)iters;
            if (dt < best) best = dt;
        }
        printf("  W=%2d: %.3f ms/step\n", W, best);
        wubu_compute_hive_destroy(&hive);
    }
}

int main(int argc, char **argv)
{
    if (argc > 1 && strcmp(argv[1], "--bench") == 0) {
        run_bench();
        return 0;
    }

    test_store_stability();
    test_reduction_oracle();
    test_elastic_exactness();
    test_zero_sample_exclusion();
    test_nonfinite_parallel();
    test_worker_bound();
    test_einstein_sync();
    test_checkpoint_and_frame();

    printf("\n=== WuBuHive Test Summary: %d passed, %d failed ===\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}