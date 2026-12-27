/*
 * test_fastgemm.c -- Deterministic verification suite for the hardware-aware
 * fused BitBall GEMM and block-tiled Flash-Hyperbolic attention (Gate AB).
 *
 * Covers: runtime ISA detection + fail-closed forcing, scalar/AVX2/AVX-512
 * parity, integer-exact microscaling reference parity, odd-K/odd-N tails,
 * weight-traffic accounting, measured GFLOPS + scalar speedup, and
 * Flash-Hyperbolic score/output parity including a maximum-interior-ball case.
 *
 * The final line of output is a machine-readable FASTGEMM_JSON document read
 * by scripts/wubu_fastgemm_gate.py.
 */
#define _POSIX_C_SOURCE 200809L

#include "wubu_fastgemm.h"
#include "wubu_bitball.h"
#include "wubu_kernels.h"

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

typedef struct {
    uint64_t state;
} Rng;

static uint64_t rng_next(Rng *r)
{
    uint64_t x = r->state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    r->state = x;
    return x;
}

static double rng_unit(Rng *r)
{
    return (double)(rng_next(r) >> 11) * (1.0 / 9007199254740992.0);
}

static double rng_signed(Rng *r)
{
    return rng_unit(r) * 2.0 - 1.0;
}

static double now_seconds(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1.0e-9;
}

/* ------------------------------------------------------------------------- */
/* Metrics collected for the gate JSON                                       */
/* ------------------------------------------------------------------------- */

typedef struct {
    double isa_parity_max_err;
    int    shapes_tested;
    int    shapes_passed;
    int    shape_failures;
    double gflops;
    double scalar_gflops;
    double speedup;
    double weight_byte_ratio;
    size_t weight_bytes_read;
    size_t weight_fp32_bytes;
    double attn_score_max_err;
    double attn_output_max_err;
    double attn_bn2_max;
    int    attn_nonfinite;
    int    attn_shapes;
    int    forced_unsupported_rejected;
    int    isa_paths_tested;
    char   isa_active[32];
    char   isa_best[32];
    char   isa_tested[4][32];
} Metrics;

static Metrics g_metrics;

/* ------------------------------------------------------------------------- */
/* Matrix construction helpers                                               */
/* ------------------------------------------------------------------------- */

typedef struct {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t group;
    uint32_t act_bits;
    size_t block_k;
    size_t block_n;
    WuBuBitBallEncoding encoding;
} ShapeCase;

static const ShapeCase kShapes[] = {
    { 8,  16, 64,  32, 8, 32, 8,  WUBU_BITBALL_PACK_TWO_BIT },
    { 7,  13, 33,  16, 8, 16, 5,  WUBU_BITBALL_PACK_TWO_BIT },
    { 5,  11, 45,  8,  4, 8,  4,  WUBU_BITBALL_PACK_BASE3 },
    { 16, 24, 128, 32, 8, 64, 12, WUBU_BITBALL_PACK_BASE3 },
    { 1,  1,  1,   1,  8, 1,  1,  WUBU_BITBALL_PACK_TWO_BIT },
    { 9,  17, 100, 12, 4, 24, 7,  WUBU_BITBALL_PACK_TWO_BIT },
    { 12, 20, 70,  16, 8, 16, 8,  WUBU_BITBALL_PACK_BASE3 },
};

static int make_bitball(WuBuBitBallMatrix *mat, uint32_t rows, uint32_t cols,
                        uint32_t group, WuBuBitBallEncoding enc, uint64_t seed)
{
    WuBuBitBallCfg cfg;
    wubu_bitball_default_cfg(&cfg, rows, cols);
    cfg.group_size = group;
    cfg.encoding = enc;
    if (wubu_bitball_matrix_init(mat, &cfg) != 0) return -1;
    size_t cells = (size_t)rows * (size_t)cols;
    double *weights = (double *)malloc(cells * sizeof(double));
    if (!weights) {
        wubu_bitball_matrix_free(mat);
        return -1;
    }
    Rng rng = { seed * 6364136223846793005ULL + 1442695040888963407ULL };
    for (size_t i = 0; i < cells; i++) weights[i] = rng_signed(&rng);
    int rc = wubu_bitball_matrix_quantize(mat, weights);
    free(weights);
    if (rc != 0) wubu_bitball_matrix_free(mat);
    return rc;
}

static void fill_activations(float *A, size_t count, uint64_t seed)
{
    Rng rng = { seed * 2862933555777941757ULL + 3037000493ULL };
    for (size_t i = 0; i < count; i++) A[i] = (float)rng_signed(&rng);
}

static double max_abs_diff(const float *a, const float *b, size_t count)
{
    double worst = 0.0;
    for (size_t i = 0; i < count; i++) {
        double d = fabs((double)a[i] - (double)b[i]);
        if (!isfinite(d)) return INFINITY;
        if (d > worst) worst = d;
    }
    return worst;
}

/* Independent integer-exact microscaling reference (same math, different
 * code path) used to confirm the fused kernel agrees with the definition. */
static int microscaling_reference(const float *A, size_t M,
                                  const WuBuBitBallMatrix *W,
                                  const WuBuFastGemmCfg *cfg,
                                  double *out)
{
    size_t N = (size_t)W->rows;
    size_t K = (size_t)W->cols;
    size_t gs = (size_t)W->group_size;
    size_t groups = (size_t)W->groups;
    double *wdeq = (double *)malloc(N * K * sizeof(double));
    if (!wdeq) return -1;
    if (wubu_bitball_matrix_dequantize(W, wdeq) != 0) {
        free(wdeq);
        return -1;
    }
    double qmax = (cfg->act_bits == 4u) ? 7.0 : 127.0;
    for (size_t m = 0; m < M; m++) {
        const float *a_row = A + m * K;
        for (size_t n = 0; n < N; n++) {
            const double *w_row = wdeq + n * K;
            double acc = 0.0;
            for (size_t g = 0; g < groups; g++) {
                size_t base = g * gs;
                size_t len = (base + gs <= K) ? gs : (K - base);
                double max_abs = 0.0;
                for (size_t k = 0; k < len; k++) {
                    double av = fabs((double)a_row[base + k]);
                    if (av > max_abs) max_abs = av;
                }
                double ascale = max_abs / qmax;
                if (ascale < 1e-8) ascale = 1e-8;
                double subtotal = 0.0;
                for (size_t k = 0; k < len; k++) {
                    double qf = (double)a_row[base + k] / ascale;
                    double q = (qf >= 0.0) ? floor(qf + 0.5) : ceil(qf - 0.5);
                    if (q > qmax) q = qmax;
                    if (q < -qmax) q = -qmax;
                    subtotal += (w_row[base + k] * (ascale * q));
                }
                acc += subtotal;
            }
            out[m * N + n] = acc;
        }
    }
    free(wdeq);
    return 0;
}

/* ------------------------------------------------------------------------- */
/* ISA detection + fail-closed forcing                                       */
/* ------------------------------------------------------------------------- */

static void test_isa_detection(void)
{
    WuBuFastGemmIsa best = wubu_fastgemm_detect_isa();
    WuBuFastGemmIsa active = wubu_fastgemm_active_isa();
    snprintf(g_metrics.isa_best, sizeof(g_metrics.isa_best), "%s",
             wubu_fastgemm_isa_name(best));
    snprintf(g_metrics.isa_active, sizeof(g_metrics.isa_active), "%s",
             wubu_fastgemm_isa_name(active));

    CHECK(best >= WUBU_FASTGEMM_ISA_SCALAR &&
          best <= WUBU_FASTGEMM_ISA_AVX512_VNNI,
          "detect_isa returned invalid id %d", (int)best);
    CHECK(active >= WUBU_FASTGEMM_ISA_SCALAR &&
          active <= WUBU_FASTGEMM_ISA_AVX512_VNNI,
          "active_isa returned invalid id %d", (int)active);

    /* Forcing an invalid ISA must fail closed. */
    CHECK(wubu_fastgemm_force_isa((WuBuFastGemmIsa)99) == -1,
          "invalid ISA id was accepted");
    CHECK(wubu_fastgemm_force_isa((WuBuFastGemmIsa)(WUBU_FASTGEMM_ISA_AUTO - 1)) == -1,
          "negative ISA id was accepted");

    /* Simulate a CPU without SIMD: deterministically reject a forced SIMD ISA. */
    wubu_fastgemm_test_isa_mask(1u << WUBU_FASTGEMM_ISA_SCALAR);
    WuBuFastGemmIsa before = wubu_fastgemm_active_isa();
    int reject_a = wubu_fastgemm_force_isa(WUBU_FASTGEMM_ISA_AVX512_VNNI);
    int reject_b = wubu_fastgemm_force_isa(WUBU_FASTGEMM_ISA_AVX2);
    WuBuFastGemmIsa after = wubu_fastgemm_active_isa();
    wubu_fastgemm_test_isa_mask(0u);
    wubu_fastgemm_reset_isa();
    g_metrics.forced_unsupported_rejected =
        (reject_a == -1 && reject_b == -1 && before == after) ? 1 : 0;
    CHECK(g_metrics.forced_unsupported_rejected == 1,
          "forced unsupported ISA was not rejected (a=%d b=%d)",
          reject_a, reject_b);
}

/* ------------------------------------------------------------------------- */
/* Shape parity + tails + reference                                          */
/* ------------------------------------------------------------------------- */

static void test_shapes(void)
{
    static const WuBuFastGemmIsa paths[4] = {
        WUBU_FASTGEMM_ISA_SCALAR,
        WUBU_FASTGEMM_ISA_AVX2,
        WUBU_FASTGEMM_ISA_AVX512,
        WUBU_FASTGEMM_ISA_AVX512_VNNI
    };
    size_t shape_count = sizeof(kShapes) / sizeof(kShapes[0]);
    g_metrics.isa_paths_tested = 0;

    for (size_t s = 0; s < shape_count; s++) {
        const ShapeCase *sc = &kShapes[s];
        WuBuBitBallMatrix mat;
        if (make_bitball(&mat, sc->N, sc->K, sc->group, sc->encoding,
                         1000u + (uint64_t)s) != 0) {
            CHECK(0, "shape %zu: bitball init failed", s);
            g_metrics.shape_failures++;
            continue;
        }
        WuBuFastGemmCfg cfg;
        wubu_fastgemm_default_cfg(&cfg);
        cfg.block_k = sc->block_k;
        cfg.block_n = sc->block_n;
        cfg.act_bits = sc->act_bits;
        CHECK(wubu_fastgemm_cfg_validate(&cfg, &mat) == 0,
              "shape %zu: cfg validation failed", s);

        size_t M = sc->M, N = sc->N, K = sc->K;
        float *A = (float *)malloc(M * K * sizeof(float));
        float *ref = (float *)malloc(M * N * sizeof(float));
        float *out = (float *)malloc(M * N * sizeof(float));
        CHECK(A && ref && out, "shape %zu: allocation failed", s);
        if (!A || !ref || !out) {
            free(A); free(ref); free(out);
            wubu_bitball_matrix_free(&mat);
            g_metrics.shape_failures++;
            continue;
        }
        fill_activations(A, M * K, 2000u + (uint64_t)s);

        int scalar_ok = (wubu_fastgemm_bitball_isa(WUBU_FASTGEMM_ISA_SCALAR,
                                                   A, M, &mat, ref, &cfg) == 0);
        CHECK(scalar_ok, "shape %zu: scalar path failed", s);
        int shape_ok = scalar_ok;
        double worst_parity = 0.0;

        for (size_t p = 0; p < 4; p++) {
            WuBuFastGemmIsa isa = paths[p];
            if (wubu_fastgemm_force_isa(isa) != 0) continue;
            memset(out, 0, M * N * sizeof(float));
            int rc = wubu_fastgemm_bitball_isa(isa, A, M, &mat, out, &cfg);
            CHECK(rc == 0, "shape %zu: isa %s failed", s,
                  wubu_fastgemm_isa_name(isa));
            if (rc != 0) { shape_ok = 0; continue; }
            double err = max_abs_diff(out, ref, M * N);
            if (err > worst_parity) worst_parity = err;
            if (err > 1e-6) {
                shape_ok = 0;
                CHECK(0, "shape %zu: isa %s parity err %.3e", s,
                      wubu_fastgemm_isa_name(isa), err);
            }
            if (s == 0) {
                int seen = 0;
                for (int t = 0; t < g_metrics.isa_paths_tested; t++) {
                    if (strcmp(g_metrics.isa_tested[t],
                               wubu_fastgemm_isa_name(isa)) == 0) seen = 1;
                }
                if (!seen && g_metrics.isa_paths_tested < 4) {
                    snprintf(g_metrics.isa_tested[g_metrics.isa_paths_tested],
                             sizeof(g_metrics.isa_tested[0]), "%s",
                             wubu_fastgemm_isa_name(isa));
                    g_metrics.isa_paths_tested++;
                }
            }
        }
        wubu_fastgemm_reset_isa();

        if (worst_parity > g_metrics.isa_parity_max_err)
            g_metrics.isa_parity_max_err = worst_parity;

        /* Independent integer-exact microscaling reference (small shapes). */
        if (M * N <= 560u) {
            double *refd = (double *)malloc(M * N * sizeof(double));
            if (refd && microscaling_reference(A, M, &mat, &cfg, refd) == 0) {
                double max_abs = 0.0;
                for (size_t i = 0; i < M * N; i++) {
                    double d = fabs((double)ref[i] - refd[i]);
                    if (d > max_abs) max_abs = d;
                }
                double tol = 1e-3;
                CHECK(max_abs <= tol,
                      "shape %zu: microscaling reference err %.3e > %.3e",
                      s, max_abs, tol);
                if (max_abs > tol) shape_ok = 0;
            }
            free(refd);
        }

        g_metrics.shapes_tested++;
        if (shape_ok) g_metrics.shapes_passed++;
        else g_metrics.shape_failures++;

        free(A);
        free(ref);
        free(out);
        wubu_bitball_matrix_free(&mat);
    }
}

/* ------------------------------------------------------------------------- */
/* Throughput + memory traffic on a reference shape                          */
/* ------------------------------------------------------------------------- */

static double bench_isa(WuBuFastGemmIsa isa, const float *A, size_t M,
                        const WuBuBitBallMatrix *W, const WuBuFastGemmCfg *cfg,
                        float *C, double min_seconds)
{
    WuBuFastGemmIsa prev = wubu_fastgemm_forced_isa();
    if (wubu_fastgemm_force_isa(isa) != 0) return 0.0;
    (void)wubu_fastgemm_bitball_isa(isa, A, M, W, C, cfg); /* warm-up */
    int iters = 0;
    double t0 = now_seconds();
    double elapsed = 0.0;
    do {
        (void)wubu_fastgemm_bitball_isa(isa, A, M, W, C, cfg);
        iters++;
        elapsed = now_seconds() - t0;
    } while (elapsed < min_seconds && iters < 100000);
    (void)wubu_fastgemm_force_isa(prev);
    if (elapsed <= 0.0) return 0.0;
    double flops = 2.0 * (double)M * (double)W->rows * (double)W->cols *
                   (double)iters;
    return flops / elapsed / 1.0e9;
}

static void test_throughput_and_traffic(void)
{
    const uint32_t M = 192, N = 256, K = 512, group = 64;
    WuBuBitBallMatrix mat;
    if (make_bitball(&mat, N, K, group, WUBU_BITBALL_PACK_TWO_BIT, 4242u) != 0) {
        CHECK(0, "ref shape: bitball init failed");
        return;
    }
    WuBuFastGemmCfg cfg;
    wubu_fastgemm_default_cfg(&cfg);
    cfg.block_k = 64;
    cfg.block_n = 16;
    cfg.act_bits = 8;

    float *A = (float *)malloc((size_t)M * K * sizeof(float));
    float *C = (float *)malloc((size_t)M * N * sizeof(float));
    CHECK(A && C, "ref shape: allocation failed");
    if (!A || !C) {
        free(A); free(C);
        wubu_bitball_matrix_free(&mat);
        return;
    }
    fill_activations(A, (size_t)M * K, 9090u);

    WuBuFastGemmIsa best = wubu_fastgemm_detect_isa();
    double fast_gflops = bench_isa(best, A, M, &mat, &cfg, C, 0.08);
    double scalar_gflops = bench_isa(WUBU_FASTGEMM_ISA_SCALAR, A, M, &mat,
                                     &cfg, C, 0.08);
    g_metrics.gflops = fast_gflops;
    g_metrics.scalar_gflops = scalar_gflops;
    g_metrics.speedup = (scalar_gflops > 0.0) ? fast_gflops / scalar_gflops : 0.0;

    CHECK(best != WUBU_FASTGEMM_ISA_SCALAR,
          "no SIMD path available; fast path collapsed to scalar");
    /* Throughput thresholds (GFLOPS, speedup) are enforced by
     * scripts/wubu_fastgemm_gate.py; this suite reports the measured values so
     * sanitizer builds (which are not timing-accurate) still pass. */

    /* Weight-traffic counter probe: bytes of packed weights + scales read. */
    wubu_fastgemm_traffic_reset();
    CHECK(wubu_fastgemm_bitball_isa(best, A, M, &mat, C, &cfg) == 0,
          "traffic probe gemm failed");
    size_t bytes_read = wubu_fastgemm_traffic_bytes();
    size_t fp32_bytes = (size_t)N * (size_t)K * sizeof(float);
    g_metrics.weight_bytes_read = bytes_read;
    g_metrics.weight_fp32_bytes = fp32_bytes;
    g_metrics.weight_byte_ratio = fp32_bytes
        ? (double)bytes_read / (double)fp32_bytes : INFINITY;
    CHECK(bytes_read > 0u, "weight traffic counter reported zero bytes");
    CHECK(g_metrics.weight_byte_ratio <= 0.25,
          "weight byte ratio %.4f > 0.25", g_metrics.weight_byte_ratio);

    wubu_fastgemm_reset_isa();
    free(A);
    free(C);
    wubu_bitball_matrix_free(&mat);
}

/* ------------------------------------------------------------------------- */
/* Flash-Hyperbolic attention                                                */
/* ------------------------------------------------------------------------- */

static int attn_nonfinite_count(const float *x, size_t n)
{
    int bad = 0;
    for (size_t i = 0; i < n; i++) {
        if (!isfinite(x[i])) bad++;
    }
    return bad;
}

static double attn_bn2_max(const float *out, size_t seq, size_t dim,
                           int *nonfinite)
{
    double worst = 0.0;
    for (size_t i = 0; i < seq; i++) {
        double n2 = 0.0;
        for (size_t d = 0; d < dim; d++) {
            float v = out[i * dim + d];
            if (!isfinite(v)) { (*nonfinite)++; continue; }
            n2 += (double)v * (double)v;
        }
        if (n2 > worst) worst = n2;
    }
    return worst;
}

static void run_attention_case(size_t seq, size_t dim, float curvature,
                               size_t q_block, size_t k_block,
                               float temperature, float eps,
                               const float *V, int interior_ball,
                               double *score_err, double *output_err,
                               double *bn2_out, int *nonfinite_out)
{
    size_t cells = seq * dim;
    float *Q = (float *)malloc(cells * sizeof(float));
    float *K = (float *)malloc(cells * sizeof(float));
    float *Vuse = (float *)malloc(cells * sizeof(float));
    float *out_flash = (float *)malloc(cells * sizeof(float));
    float *out_ref = (float *)malloc(cells * sizeof(float));
    float *scores_flash = (float *)malloc(seq * seq * sizeof(float));
    float *scores_ref = (float *)malloc(seq * seq * sizeof(float));
    CHECK(Q && K && Vuse && out_flash && out_ref && scores_flash && scores_ref,
          "attn: allocation failed");
    if (!Q || !K || !Vuse || !out_flash || !out_ref || !scores_flash ||
        !scores_ref) {
        free(Q); free(K); free(Vuse); free(out_flash); free(out_ref);
        free(scores_flash); free(scores_ref);
        return;
    }
    Rng rng = { 7777u + seq * 31u + dim };
    for (size_t i = 0; i < cells; i++) {
        /* Q/K inside the open ball (radius < 1/sqrt(c)). */
        Q[i] = (float)(rng_signed(&rng) * 0.45);
        K[i] = (float)(rng_signed(&rng) * 0.45);
    }
    if (V) {
        memcpy(Vuse, V, cells * sizeof(float));
    } else {
        for (size_t i = 0; i < cells; i++) {
            Vuse[i] = (float)(rng_signed(&rng) * 0.25);
        }
    }
    WuBuFastHyperAttnCfg cfg;
    cfg.curvature = curvature;
    cfg.q_block = q_block;
    cfg.k_block = k_block;
    cfg.temperature = temperature;
    cfg.eps = eps;

    int rc_f = wubu_fast_hyper_attn(Q, K, Vuse, seq, dim, &cfg, out_flash);
    int rc_r = wubu_fast_hyper_attn_ref(Q, K, Vuse, seq, dim, &cfg, out_ref);
    int rc_sf = wubu_fast_hyper_scores(Q, K, seq, dim, &cfg, scores_flash);
    int rc_sr = wubu_fast_hyper_scores_ref(Q, K, seq, dim, &cfg, scores_ref);
    CHECK(rc_f == 0 && rc_r == 0 && rc_sf == 0 && rc_sr == 0,
          "attn: call failed (%d %d %d %d)", rc_f, rc_r, rc_sf, rc_sr);

    double serr = max_abs_diff(scores_flash, scores_ref, seq * seq);
    double oerr = max_abs_diff(out_flash, out_ref, cells);
    int nonfinite = attn_nonfinite_count(out_flash, cells) +
                    attn_nonfinite_count(scores_flash, seq * seq);
    double bn2 = attn_bn2_max(out_flash, seq, dim, &nonfinite);
    if (interior_ball) {
        CHECK(bn2 > 0.9, "interior-ball case bn2 %.4f not close to 1", bn2);
    }

    if (serr > *score_err) *score_err = serr;
    if (oerr > *output_err) *output_err = oerr;
    if (bn2 > *bn2_out) *bn2_out = bn2;
    *nonfinite_out += nonfinite;

    free(Q);
    free(K);
    free(Vuse);
    free(out_flash);
    free(out_ref);
    free(scores_flash);
    free(scores_ref);
}

static void test_attention(void)
{
    double score_err = 0.0;
    double output_err = 0.0;
    double bn2 = 0.0;
    int nonfinite = 0;
    int cases = 0;

    run_attention_case(48, 16, 1.0f, 8, 8, 0.5f, 1e-6f, NULL, 0,
                       &score_err, &output_err, &bn2, &nonfinite);
    cases++;
    /* Odd sequence length and non-multiple tile boundaries. */
    run_attention_case(37, 13, 1.0f, 5, 3, 0.75f, 1e-6f, NULL, 0,
                       &score_err, &output_err, &bn2, &nonfinite);
    cases++;
    run_attention_case(23, 8, 0.5f, 1, 1, 1.0f, 1e-6f, NULL, 0,
                       &score_err, &output_err, &bn2, &nonfinite);
    cases++;

    /* Maximum-interior-ball case: aligned values drive exp_map_zero close to
     * the boundary; bn2 must stay below 0.999 and finite. */
    {
        size_t seq = 24, dim = 8;
        float *V = (float *)malloc(seq * dim * sizeof(float));
        CHECK(V != NULL, "attn: allocation failed");
        if (V) {
            for (size_t i = 0; i < seq; i++) {
                for (size_t d = 0; d < dim; d++) {
                    double base = (d == 0) ? 3.0 : 0.0;
                    V[i * dim + d] = (float)(base + (d > 0 ? 1e-3 : 0.0));
                }
            }
            run_attention_case(seq, dim, 1.0f, 6, 6, 0.5f, 1e-6f, V, 1,
                               &score_err, &output_err, &bn2, &nonfinite);
            cases++;
            free(V);
        }
    }

    g_metrics.attn_score_max_err = score_err;
    g_metrics.attn_output_max_err = output_err;
    g_metrics.attn_bn2_max = bn2;
    g_metrics.attn_nonfinite = nonfinite;
    g_metrics.attn_shapes = cases;

    CHECK(score_err <= 1e-5, "attn score parity %.3e > 1e-5", score_err);
    CHECK(bn2 <= 0.999, "attn max bn2 %.6f > 0.999", bn2);
    CHECK(nonfinite == 0, "attn non-finite entries = %d", nonfinite);
}

/* ------------------------------------------------------------------------- */
/* JSON emitter                                                              */
/* ------------------------------------------------------------------------- */

static void emit_json(void)
{
    printf("FASTGEMM_JSON {");
    printf("\"isa_active\":\"%s\",", g_metrics.isa_active);
    printf("\"isa_best\":\"%s\",", g_metrics.isa_best);
    printf("\"isa_paths\":[");
    for (int i = 0; i < g_metrics.isa_paths_tested; i++) {
        printf("%s\"%s\"", i ? "," : "", g_metrics.isa_tested[i]);
    }
    printf("],");
    printf("\"isa_paths_tested\":%d,", g_metrics.isa_paths_tested);
    printf("\"isa_parity_max_err\":%.17g,", g_metrics.isa_parity_max_err);
    printf("\"shapes_tested\":%d,", g_metrics.shapes_tested);
    printf("\"shapes_passed\":%d,", g_metrics.shapes_passed);
    printf("\"shape_failures\":%d,", g_metrics.shape_failures);
    printf("\"gflops\":%.17g,", g_metrics.gflops);
    printf("\"scalar_gflops\":%.17g,", g_metrics.scalar_gflops);
    printf("\"speedup\":%.17g,", g_metrics.speedup);
    printf("\"weight_byte_ratio\":%.17g,", g_metrics.weight_byte_ratio);
    printf("\"weight_bytes_read\":%zu,", g_metrics.weight_bytes_read);
    printf("\"weight_fp32_bytes\":%zu,", g_metrics.weight_fp32_bytes);
    printf("\"attn_score_max_err\":%.17g,", g_metrics.attn_score_max_err);
    printf("\"attn_output_max_err\":%.17g,", g_metrics.attn_output_max_err);
    printf("\"attn_bn2_max\":%.17g,", g_metrics.attn_bn2_max);
    printf("\"attn_nonfinite\":%d,", g_metrics.attn_nonfinite);
    printf("\"attn_shapes\":%d,", g_metrics.attn_shapes);
    printf("\"forced_unsupported_rejected\":%d,",
           g_metrics.forced_unsupported_rejected);
    printf("\"checks\":%d,", g_checks);
    printf("\"failures\":%d", g_failures);
    printf("}\n");
}

int main(void)
{
    setvbuf(stdout, NULL, _IOLBF, 0);
    printf("=== WuBu Gate AB: fused BitBall GEMM + Flash-Hyperbolic attention ===\n");

    memset(&g_metrics, 0, sizeof(g_metrics));
    test_isa_detection();
    test_shapes();
    test_throughput_and_traffic();
    test_attention();

    printf("\n=== Summary: %d checks, %d failures ===\n", g_checks, g_failures);
    printf("ISA active=%s best=%s paths=%d\n", g_metrics.isa_active,
           g_metrics.isa_best, g_metrics.isa_paths_tested);
    printf("shapes %d/%d  gflops=%.3f scalar=%.3f speedup=%.2fx  "
           "weight_ratio=%.4f  attn_score_err=%.3e bn2=%.5f\n",
           g_metrics.shapes_passed, g_metrics.shapes_tested,
           g_metrics.gflops, g_metrics.scalar_gflops, g_metrics.speedup,
           g_metrics.weight_byte_ratio, g_metrics.attn_score_max_err,
           g_metrics.attn_bn2_max);
    emit_json();
    return (g_failures == 0) ? 0 : 1;
}
