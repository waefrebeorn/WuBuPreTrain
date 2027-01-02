/*
 * test_wubu_tiling.c -- Dedicated regression suite for WuBuTiling
 * (src/wubu_tiling.c).
 *
 * Confirmed weakness locked in as a strict numeric check:
 *   The tile chooser used to charge the caller-owned C accumulator tile to
 *   max_scratch_bytes, shrinking mt/nt by 4-8x even though only the A/B panels
 *   are allocated scratch. Shapes are now selected with the scratch budget
 *   bounding the panels and a cache-derived cap bounding the C tile.
 *
 * Also verifies: boundary shapes + transposes + accumulate + bias parity,
 * non-finite guards (including accumulate into a non-finite C), named-budget
 * accounting, forced-shape overrides, and the WuBuNestLevel contract.
 */
#define _POSIX_C_SOURCE 200809L

#include "wubu_tiling.h"
#include "wubu_register.h"
#include "wubu_plato_key.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static int g_checks = 0;
static int g_failures = 0;

#define CHECK(cond, ...)                                                     \
    do {                                                                     \
        g_checks++;                                                          \
        if (!(cond)) {                                                       \
            g_failures++;                                                    \
            fprintf(stderr, "[FAIL] %s:%d: ", __FILE__, __LINE__);           \
            fprintf(stderr, __VA_ARGS__);                                    \
            fprintf(stderr, "\n");                                           \
        }                                                                    \
    } while (0)

static uint64_t g_rng = 0x9E3779B97F4A7C15ULL;

static float rng_signed(void)
{
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 7;
    g_rng ^= g_rng << 17;
    double u = (double)(g_rng >> 11) * (1.0 / 9007199254740992.0);
    return (float)(u * 2.0 - 1.0);
}

static void fill_random(float *p, size_t n, float scale)
{
    for (size_t i = 0; i < n; i++) p[i] = rng_signed() * scale;
}

static float max_abs_diff(const float *a, const float *b, size_t n)
{
    float m = 0.0f;
    for (size_t i = 0; i < n; i++) {
        float d = fabsf(a[i] - b[i]);
        if (d > m) m = d;
    }
    return m;
}

/* ------------------------------------------------------------------------- */
/* 1. Tile shape selection: scratch budget bounds panels, not the C tile      */
/* ------------------------------------------------------------------------- */
static void test_tile_shape_budget_contract(void)
{
    WuBuTileConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.max_scratch_bytes = 48u * 1024u;
    cfg.order = WUBU_TILE_Z_ORDER;

    size_t mt = 0, nt = 0, kt = 0, sb = 0;
    wubu_tile_choose_shape(512u, 512u, 512u, &cfg, &mt, &nt, &kt, &sb);

    CHECK(mt >= 1u && nt >= 1u && kt >= 1u, "shape non-degenerate (%zu,%zu,%zu)", mt, nt, kt);
    CHECK(mt <= 512u && nt <= 512u && kt <= 512u, "shape within matrix");
    CHECK(sb <= cfg.max_scratch_bytes,
          "reported scratch %zu exceeds budget %zu", sb, cfg.max_scratch_bytes);
    /* The panel scratch is the only allocated buffer; it must use a healthy
     * fraction of the budget rather than being shrunk for an unused C tile. */
    CHECK(sb >= cfg.max_scratch_bytes / 2u,
          "scratch %zu under-uses budget %zu", sb, cfg.max_scratch_bytes);
    /* Regression lock: the C accumulator tile is cache-bounded, not charged to
     * the 48 KiB scratch budget. Before the fix mt*nt*4 always stayed <= 48 KiB. */
    CHECK((size_t)mt * nt * sizeof(float) > cfg.max_scratch_bytes,
          "C tile %zu was charged to scratch budget %zu",
          (size_t)mt * nt * sizeof(float), cfg.max_scratch_bytes);
    /* The panel bytes reported must match the chosen mt/nt/kt panel geometry. */
    size_t panel_elems = mt * kt + kt * nt;
    size_t panel_bytes = panel_elems * sizeof(float);
    CHECK(panel_bytes <= sb && sb - panel_bytes < 128u,
          "reported scratch %zu vs panel bytes %zu", sb, panel_bytes);

    /* A tight budget must still produce a legal shape within the budget. */
    WuBuTileConfig tight;
    memset(&tight, 0, sizeof(tight));
    tight.max_scratch_bytes = 4096u;
    size_t tmt = 0, tnt = 0, tkt = 0, tsb = 0;
    wubu_tile_choose_shape(64u, 64u, 64u, &tight, &tmt, &tnt, &tkt, &tsb);
    CHECK(tmt >= 1u && tnt >= 1u && tkt >= 1u && tsb <= 4096u,
          "tight budget shape (%zu,%zu,%zu) scratch=%zu", tmt, tnt, tkt, tsb);

    /* Forced shape is honoured when it fits. */
    WuBuTileConfig forced;
    memset(&forced, 0, sizeof(forced));
    forced.max_scratch_bytes = 64u * 1024u;
    forced.force_mt = 8u;
    forced.force_nt = 16u;
    forced.force_kt = 4u;
    size_t fmt = 0, fnt = 0, fkt = 0, fsb = 0;
    wubu_tile_choose_shape(64u, 64u, 64u, &forced, &fmt, &fnt, &fkt, &fsb);
    CHECK(fmt == 8u && fnt == 16u && fkt == 4u && fsb <= forced.max_scratch_bytes,
          "forced shape (%zu,%zu,%zu) scratch=%zu", fmt, fnt, fkt, fsb);

    /* Degenerate dimensions zero the outputs instead of dividing by zero. */
    size_t zmt = 111, znt = 111, zkt = 111, zsb = 111;
    wubu_tile_choose_shape(0u, 32u, 32u, &cfg, &zmt, &znt, &zkt, &zsb);
    CHECK(zmt == 0u && znt == 0u && zkt == 0u && zsb == 0u, "zero-M shape cleared");
}

/* ------------------------------------------------------------------------- */
/* 2. Boundary shapes, transposes, accumulate, bias, Z vs row order parity    */
/* ------------------------------------------------------------------------- */
static void run_parity_case(size_t M, size_t N, size_t K, bool trans_a, bool trans_b,
                            bool accumulate, bool z_order)
{
    size_t a_n = M * K, b_n = K * N, c_n = M * N;
    float *A = (float *)wubu_aligned_alloc(64u, a_n * sizeof(float));
    float *B = (float *)wubu_aligned_alloc(64u, b_n * sizeof(float));
    float *C = (float *)calloc(c_n, sizeof(float));
    float *R = (float *)calloc(c_n, sizeof(float));
    CHECK(A && B && C && R, "allocation for %zux%zux%zu", M, N, K);
    if (!A || !B || !C || !R) return;

    fill_random(A, a_n, 0.5f);
    fill_random(B, b_n, 0.5f);
    if (accumulate) {
        fill_random(C, c_n, 1.0f);
        memcpy(R, C, c_n * sizeof(float));
    }

    WuBuTileConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.max_scratch_bytes = 4096u;
    cfg.order = z_order ? WUBU_TILE_Z_ORDER : WUBU_TILE_ROW_MAJOR;

    int tir = wubu_tiled_gemm(M, N, K, A, trans_a, B, trans_b, C, accumulate, &cfg, NULL);
    wubu_ref_gemm(M, N, K, A, trans_a, B, trans_b, R, accumulate);
    CHECK(tir == 0, "tiled gemm rc=%d (%zux%zux%zu ta=%d tb=%d acc=%d)",
          tir, M, N, K, (int)trans_a, (int)trans_b, (int)accumulate);

    float ref_max = 1.0f;
    for (size_t i = 0; i < c_n; i++) {
        if (fabsf(R[i]) > ref_max) ref_max = fabsf(R[i]);
    }
    float diff = max_abs_diff(C, R, c_n);
    CHECK(diff <= 1e-4f * ref_max, "parity diff=%g (relative %g) %zux%zux%zu",
          diff, diff / ref_max, M, N, K);

    for (size_t i = 0; i < c_n; i++) {
        if (!isfinite(C[i])) { CHECK(false, "non-finite output at %zu", i); break; }
    }

    /* Bias fusion must equal reference plus bias. */
    float *bias = (float *)malloc(N * sizeof(float));
    float *BiasR = (float *)calloc(c_n, sizeof(float));
    float *BiasC = (float *)calloc(c_n, sizeof(float));
    if (bias && BiasR && BiasC) {
        fill_random(bias, N, 0.25f);
        wubu_ref_gemm(M, N, K, A, trans_a, B, trans_b, BiasR, false);
        for (size_t i = 0; i < M; i++)
            for (size_t j = 0; j < N; j++) BiasR[i * N + j] += bias[j];
        int bir = wubu_tiled_gemm_bias(M, N, K, A, trans_a, B, trans_b, bias,
                                       BiasC, false, &cfg, NULL);
        CHECK(bir == 0, "bias gemm rc=%d", bir);
        float bdiff = max_abs_diff(BiasC, BiasR, c_n);
        CHECK(bdiff <= 2e-4f * ref_max, "bias parity diff=%g", bdiff);
    }
    free(bias);
    free(BiasR);
    free(BiasC);

    wubu_aligned_free(A);
    wubu_aligned_free(B);
    free(C);
    free(R);
}

static void test_gemm_parity_matrix(void)
{
    const size_t shapes[][3] = {
        {1u, 1u, 1u}, {1u, 9u, 5u}, {9u, 1u, 5u}, {5u, 9u, 1u},
        {13u, 17u, 19u}, {37u, 53u, 71u}, {64u, 96u, 128u}
    };
    for (size_t s = 0; s < sizeof(shapes) / sizeof(shapes[0]); s++) {
        run_parity_case(shapes[s][0], shapes[s][1], shapes[s][2], false, false, false, true);
        run_parity_case(shapes[s][0], shapes[s][1], shapes[s][2], true,  false, false, false);
        run_parity_case(shapes[s][0], shapes[s][1], shapes[s][2], false, true,  false, true);
        run_parity_case(shapes[s][0], shapes[s][1], shapes[s][2], true,  true,  false, false);
        run_parity_case(shapes[s][0], shapes[s][1], shapes[s][2], false, false, true,  true);
    }

    /* Z-order and row-major traversals must produce identical arithmetic. */
    {
        const size_t M = 37u, N = 53u, K = 71u;
        float *A = (float *)malloc(M * K * sizeof(float));
        float *B = (float *)malloc(K * N * sizeof(float));
        float *Cz = (float *)calloc(M * N, sizeof(float));
        float *Cr = (float *)calloc(M * N, sizeof(float));
        fill_random(A, M * K, 0.5f);
        fill_random(B, K * N, 0.5f);
        WuBuTileConfig cz, cr;
        memset(&cz, 0, sizeof(cz));
        memset(&cr, 0, sizeof(cr));
        cz.max_scratch_bytes = 8192u; cz.order = WUBU_TILE_Z_ORDER;
        cr.max_scratch_bytes = 8192u; cr.order = WUBU_TILE_ROW_MAJOR;
        CHECK(wubu_tiled_gemm(M, N, K, A, false, B, false, Cz, false, &cz, NULL) == 0, "z gemm");
        CHECK(wubu_tiled_gemm(M, N, K, A, false, B, false, Cr, false, &cr, NULL) == 0, "row gemm");
        CHECK(max_abs_diff(Cz, Cr, M * N) == 0.0f, "Z-order vs row-major bit-identical");
        free(A); free(B); free(Cz); free(Cr);
    }
}

/* ------------------------------------------------------------------------- */
/* 3. Non-finite and argument guards                                          */
/* ------------------------------------------------------------------------- */
static void test_guards(void)
{
    const size_t M = 8u, N = 8u, K = 8u;
    float A[64], B[64], C[64];
    fill_random(A, 64, 0.5f);
    fill_random(B, 64, 0.5f);
    memset(C, 0, sizeof(C));
    WuBuTileConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.max_scratch_bytes = 8192u;

    CHECK(wubu_tiled_gemm(M, N, K, NULL, false, B, false, C, false, &cfg, NULL) < 0,
          "NULL A rejected");
    CHECK(wubu_tiled_gemm(M, N, K, A, false, NULL, false, C, false, &cfg, NULL) < 0,
          "NULL B rejected");
    CHECK(wubu_tiled_gemm(M, N, K, A, false, B, false, NULL, false, &cfg, NULL) < 0,
          "NULL C rejected");
    CHECK(wubu_tiled_gemm(0u, N, K, A, false, B, false, C, false, &cfg, NULL) < 0,
          "zero M rejected");

    /* A NaN anywhere (including the final element) must be caught. */
    A[63] = NAN;
    CHECK(wubu_tiled_gemm(M, N, K, A, false, B, false, C, false, &cfg, NULL) < 0,
          "NaN in A rejected");
    A[63] = 0.0f;

    B[0] = INFINITY;
    CHECK(wubu_tiled_gemm(M, N, K, A, false, B, false, C, false, &cfg, NULL) < 0,
          "Inf in B rejected");
    B[0] = 0.0f;

    float bias[8];
    for (size_t i = 0; i < 8u; i++) bias[i] = 0.1f * (float)i;
    bias[7] = NAN;
    CHECK(wubu_tiled_gemm_bias(M, N, K, A, false, B, false, bias, C, false, &cfg, NULL) < 0,
          "NaN bias rejected");
    bias[7] = 0.7f;

    /* New guard: accumulating into a non-finite C must be reported, not masked
       by the ISA-specific clamp epilogue. */
    memset(C, 0, sizeof(C));
    C[17] = NAN;
    CHECK(wubu_tiled_gemm(M, N, K, A, false, B, false, C, true, &cfg, NULL) < 0,
          "NaN in accumulated C rejected");
    C[17] = INFINITY;
    CHECK(wubu_tiled_gemm(M, N, K, A, false, B, false, C, true, &cfg, NULL) < 0,
          "Inf in accumulated C rejected");

    /* Clean accumulate still succeeds and matches the reference. */
    for (size_t i = 0; i < 64u; i++) C[i] = 0.25f;
    float R[64];
    memcpy(R, C, sizeof(C));
    CHECK(wubu_tiled_gemm(M, N, K, A, false, B, false, C, true, &cfg, NULL) == 0,
          "clean accumulate succeeds");
    wubu_ref_gemm(M, N, K, A, false, B, false, R, true);
    CHECK(max_abs_diff(C, R, 64u) <= 1e-4f, "accumulate parity");
}

/* ------------------------------------------------------------------------- */
/* 4. Named budget accounting stays exact and release-balanced               */
/* ------------------------------------------------------------------------- */
static void test_budget_accounting(void)
{
    WuBuBudgetSet bs;
    wubu_budget_init(&bs);
    WuBuNamedBudget *bud = wubu_budget_declare(&bs, "tile_scratch", 8192u);
    CHECK(bud != NULL, "budget declared");

    const size_t M = 37u, N = 53u, K = 71u;
    float *A = (float *)malloc(M * K * sizeof(float));
    float *B = (float *)malloc(K * N * sizeof(float));
    float *C = (float *)calloc(M * N, sizeof(float));
    fill_random(A, M * K, 0.5f);
    fill_random(B, K * N, 0.5f);

    WuBuTileConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.max_scratch_bytes = 8192u;
    cfg.order = WUBU_TILE_Z_ORDER;
    cfg.budget = bud;

    WuBuTileStats st;
    CHECK(wubu_tiled_gemm(M, N, K, A, false, B, false, C, false, &cfg, &st) == 0,
          "budgeted gemm ok");
    CHECK(st.scratch_bytes_used <= 8192u, "scratch stats %zu", st.scratch_bytes_used);
    CHECK(st.untiled_working_bytes > 0u && st.tiles_visited > 0u, "stats populated");
    CHECK(!wubu_budget_any_over(&bs), "budget never over");
    CHECK(bud->used == 0u, "budget released (used=%zu)", bud->used);
    CHECK(bud->peak == st.scratch_bytes_used,
          "peak %zu matches scratch %zu", bud->peak, st.scratch_bytes_used);

    /* Error exits must also release the charge. */
    A[0] = NAN;
    CHECK(wubu_tiled_gemm(M, N, K, A, false, B, false, C, false, &cfg, &st) < 0,
          "non-finite rejected under budget");
    CHECK(bud->used == 0u, "budget released on error (used=%zu)", bud->used);

    free(A); free(B); free(C);
}

/* ------------------------------------------------------------------------- */
/* 5. WuBuNestLevel contract                                                  */
/* ------------------------------------------------------------------------- */
static void test_nest_level_contract(void)
{
    const size_t M = 16u, N = 18u, K = 20u;
    float B[20u * 18u];
    fill_random(B, 20u * 18u, 0.5f);

    WuBuTilingCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.M = M; ctx.N = N; ctx.K = K;
    ctx.B = B;
    ctx.cfg.max_scratch_bytes = 16u * 1024u;
    ctx.cfg.order = WUBU_TILE_Z_ORDER;

    WuBuNestLevel lvl = wubu_tiling_nest_level(&ctx);
    CHECK(lvl.scale == WUBU_SCALE_TILING, "nest scale is tiling");
    CHECK(lvl.name != NULL && lvl.pack && lvl.step && lvl.unpack, "nest hooks present");
    CHECK(lvl.inv.budget_bytes == ctx.cfg.max_scratch_bytes, "invariant budget wired");
    CHECK(lvl.inv.active_bytes <= lvl.inv.budget_bytes, "invariant active within budget");
    CHECK(wubu_invariant_check(&lvl.inv, 1e-9), "golden invariant holds");
}

/* ------------------------------------------------------------------------- */
/* 6. Informational throughput (not a pass/fail gate)                         */
/* ------------------------------------------------------------------------- */
static double now_sec(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

/* ------------------------------------------------------------------------- */
/* 6. Packed f16 register GEMM equivalence (default-on `f16_register`)        */
/* ------------------------------------------------------------------------- */
static void test_register_f16_gemm_equivalence(void)
{
    const size_t shapes[][5] = {
        {1u, 1u, 1u, 0u, 0u}, {13u, 17u, 19u, 0u, 0u},
        {37u, 53u, 71u, 0u, 0u}, {64u, 96u, 128u, 0u, 0u},
        {5u, 7u, 11u, 1u, 0u}, {5u, 7u, 11u, 0u, 1u},
        {33u, 9u, 13u, 1u, 1u}
    };
    for (size_t s = 0; s < sizeof(shapes) / sizeof(shapes[0]); s++) {
        size_t M = shapes[s][0], N = shapes[s][1], K = shapes[s][2];
        bool ta = shapes[s][3] != 0u, tb = shapes[s][4] != 0u;
        size_t a_n = M * K, b_n = K * N, c_n = M * N;
        float *A  = (float *)malloc(a_n * sizeof(float));
        float *B  = (float *)malloc(b_n * sizeof(float));
        float *Aq = (float *)malloc(a_n * sizeof(float));
        float *Bq = (float *)malloc(b_n * sizeof(float));
        float *C  = (float *)calloc(c_n, sizeof(float));
        float *Rq = (float *)calloc(c_n, sizeof(float));
        float *Rf = (float *)calloc(c_n, sizeof(float));
        CHECK(A && B && Aq && Bq && C && Rq && Rf, "reg f16 gemm alloc %zux%zux%zu", M, N, K);
        if (!A || !B || !Aq || !Bq || !C || !Rq || !Rf) {
            free(A); free(B); free(Aq); free(Bq); free(C); free(Rq); free(Rf);
            continue;
        }
        fill_random(A, a_n, 0.5f);
        fill_random(B, b_n, 0.5f);
        for (size_t i = 0; i < a_n; i++) Aq[i] = wubu_f16_to_f32(wubu_f32_to_f16(A[i]));
        for (size_t i = 0; i < b_n; i++) Bq[i] = wubu_f16_to_f32(wubu_f32_to_f16(B[i]));

        WuBuTileConfig cfg;
        memset(&cfg, 0, sizeof(cfg));
        cfg.max_scratch_bytes = 128u * 1024u;
        cfg.order = WUBU_TILE_Z_ORDER;
        cfg.use_register_f16 = true;
        int rc = wubu_tiled_gemm(M, N, K, A, ta, B, tb, C, false, &cfg, NULL);
        CHECK(rc == 0, "reg f16 gemm rc=%d %zux%zux%zu", rc, M, N, K);

        wubu_ref_gemm(M, N, K, Aq, ta, Bq, tb, Rq, false);
        wubu_ref_gemm(M, N, K, A, ta, B, tb, Rf, false);

        float ref_max = 1.0f;
        for (size_t i = 0; i < c_n; i++) {
            if (fabsf(Rf[i]) > ref_max) ref_max = fabsf(Rf[i]);
        }
        float diff_q = max_abs_diff(C, Rq, c_n);
        float diff_f = max_abs_diff(C, Rf, c_n);
        /* The packed path must be the GEMM of the f16-rounded operands. */
        CHECK(diff_q <= 1e-5f * ref_max,
              "f16 register GEMM vs f16-rounded reference diff=%g rel=%g %zux%zux%zu",
              diff_q, diff_q / ref_max, M, N, K);
        /* And its deviation from the f32 GEMM is bounded by f16 operand rounding. */
        CHECK(diff_f <= 1e-3f * ref_max,
              "f16 register GEMM vs f32 reference diff=%g rel=%g %zux%zux%zu",
              diff_f, diff_f / ref_max, M, N, K);
        for (size_t i = 0; i < c_n; i++) {
            if (!isfinite(C[i])) { CHECK(false, "reg f16 gemm non-finite at %zu", i); break; }
        }
        free(A); free(B); free(Aq); free(Bq); free(C); free(Rq); free(Rf);
    }
}

static void report_throughput(void)
{
    const size_t N = 256u;
    float *A = (float *)wubu_aligned_alloc(64u, N * N * sizeof(float));
    float *B = (float *)wubu_aligned_alloc(64u, N * N * sizeof(float));
    float *C = (float *)wubu_aligned_alloc(64u, N * N * sizeof(float));
    fill_random(A, N * N, 0.25f);
    fill_random(B, N * N, 0.25f);
    WuBuTileConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.max_scratch_bytes = 48u * 1024u;
    cfg.order = WUBU_TILE_Z_ORDER;

    double best = 1e30;
    for (int t = 0; t < 5; t++) {
        double t0 = now_sec();
        wubu_tiled_gemm(N, N, N, A, false, B, false, C, false, &cfg, NULL);
        double dt = now_sec() - t0;
        if (dt < best) best = dt;
    }
    double gflops = (2.0 * (double)N * (double)N * (double)N) / best / 1e9;
    printf("  kernel=%s 256^3 single-thread = %.2f GFLOPS\n", wubu_simd_active_kernel(), gflops);
    CHECK(isfinite(gflops) && gflops > 0.0, "throughput measured");
    wubu_aligned_free(A); wubu_aligned_free(B); wubu_aligned_free(C);
}

int main(void)
{
    printf("=== WuBuTiling dedicated regression suite ===\n");
    test_tile_shape_budget_contract();
    test_gemm_parity_matrix();
    test_guards();
    test_budget_accounting();
    test_nest_level_contract();
    test_register_f16_gemm_equivalence();
    report_throughput();
    printf("=== Summary: %d checks, %d failures ===\n", g_checks, g_failures);
    return (g_failures == 0) ? 0 : 1;
}
