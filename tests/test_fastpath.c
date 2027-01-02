/*
 * test_fastpath.c -- Phase 7 Lane 3 (Gate AH) tests for the fused control path.
 *
 * Default mode runs the parity / forced-ISA / BitBall unit tests. `--gate-bench` emits one strict JSON
 * document consumed by scripts/wubu_fastpath_gate.py. `--model-bench` runs a
 * single full-model throughput probe under a requested fastpath ISA so the
 * gate can launch concurrent workers.
 */
#define _POSIX_C_SOURCE 200809L
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "wubu_bitball.h"
#include "wubu_fastpath.h"
#include "wubu_kernels.h"
#include "wubu_model.h"

#define CHECK(cond, ...) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
        fprintf(stderr, __VA_ARGS__); \
        fprintf(stderr, "\n"); \
        return 1; \
    } \
} while (0)

typedef struct { uint64_t s; } Rng;

static uint64_t rng_next(Rng *r)
{
    uint64_t x = r->s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    r->s = x;
    return x;
}

static float rng_range(Rng *r, float lo, float hi)
{
    double u = (double)(rng_next(r) >> 11) * (1.0 / 9007199254740992.0);
    return (float)((double)lo + u * ((double)hi - (double)lo));
}

static double now_cpu_s(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static double max_rel_err(const float *a, const float *b, size_t n, int *nonfinite)
{
    double mx = 0.0;
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(a[i]) || !isfinite(b[i])) {
            if (nonfinite) (*nonfinite)++;
            continue;
        }
        double aa = fabs((double)a[i]);
        double bb = fabs((double)b[i]);
        double denom = aa > bb ? aa : bb;
        if (denom < 1e-12) denom = 1e-12;
        double rel = fabs((double)a[i] - (double)b[i]) / denom;
        if (rel > mx) mx = rel;
    }
    return mx;
}

/* ------------------------------------------------------------------------- */
/* Parity across shapes (including odd dimension tails)                      */
/* ------------------------------------------------------------------------- */

static const size_t kShapeRows[] = {
    1u, 1u, 1u, 1u, 2u, 2u, 3u, 3u, 4u, 5u, 2u, 1u, 3u, 2u
};
static const size_t kShapeCols[] = {
    1u, 3u, 5u, 7u, 15u, 31u, 33u, 63u, 64u, 65u, 127u, 257u, 512u, 1024u
};
#define N_PARITY_SHAPES (sizeof(kShapeRows) / sizeof(kShapeRows[0]))

typedef struct {
    double max_rel;
    size_t shapes;
    int nonfinite;
    int failures;
} ParityReport;

static ParityReport run_parity_shapes(void)
{
    ParityReport rep;
    memset(&rep, 0, sizeof(rep));
    WuBuFastPathIsa fused = wubu_fastpath_active_isa();
    Rng rng = {0x1234abcd9876fedcULL};

    for (size_t si = 0u; si < N_PARITY_SHAPES; si++) {
        size_t rows = kShapeRows[si];
        size_t cols = kShapeCols[si];
        size_t n = rows * cols;
        float *res = (float *)malloc(n * sizeof(float));
        float *x = (float *)malloc(n * sizeof(float));
        float *w = (float *)malloc(cols * sizeof(float));
        float *o_sc = (float *)malloc(n * sizeof(float));
        float *o_fu = (float *)malloc(n * sizeof(float));
        float *rr_sc = (float *)malloc(rows * sizeof(float));
        float *rr_fu = (float *)malloc(rows * sizeof(float));
        if (!res || !x || !w || !o_sc || !o_fu || !rr_sc || !rr_fu) {
            rep.failures++;
            free(res); free(x); free(w); free(o_sc); free(o_fu); free(rr_sc); free(rr_fu);
            continue;
        }
        for (size_t i = 0u; i < n; i++) {
            res[i] = rng_range(&rng, -1.5f, 1.5f);
            x[i] = rng_range(&rng, -2.0f, 2.0f);
        }
        for (size_t c = 0u; c < cols; c++) w[c] = rng_range(&rng, 0.5f, 1.5f);

        WuBuFastPathCfg sc, fu;
        wubu_fastpath_cfg_default(&sc, cols);
        wubu_fastpath_cfg_default(&fu, cols);
        sc.isa = WUBU_FASTPATH_SCALAR;
        fu.isa = fused;

        /* fused residual-add + RMSNorm + scale */
        if (wubu_fastpath_add_rmsnorm_scale_f32(&sc, res, x, w, 1.25f,
                                                o_sc, rr_sc, rows, cols) != 0 ||
            wubu_fastpath_add_rmsnorm_scale_f32(&fu, res, x, w, 1.25f,
                                                o_fu, rr_fu, rows, cols) != 0) {
            rep.failures++;
        } else {
            double e = max_rel_err(o_sc, o_fu, n, &rep.nonfinite);
            double er = max_rel_err(rr_sc, rr_fu, rows, &rep.nonfinite);
            if (er > e) e = er;
            if (e > rep.max_rel) rep.max_rel = e;
            if (e > 1e-6) rep.failures++;
        }

        /* plain RMSNorm + scale */
        if (wubu_fastpath_rmsnorm_scale_f32(&sc, x, w, 1.0f, o_sc, rr_sc,
                                            rows, cols) != 0 ||
            wubu_fastpath_rmsnorm_scale_f32(&fu, x, w, 1.0f, o_fu, rr_fu,
                                            rows, cols) != 0) {
            rep.failures++;
        } else {
            double e = max_rel_err(o_sc, o_fu, n, &rep.nonfinite);
            if (e > rep.max_rel) rep.max_rel = e;
            if (e > 1e-6) rep.failures++;
        }

        /* online softmax over the flattened row */
        if (wubu_fastpath_online_softmax_f32(&sc, x, o_sc, n, NULL) != 0 ||
            wubu_fastpath_online_softmax_f32(&fu, x, o_fu, n, NULL) != 0) {
            rep.failures++;
        } else {
            double e = max_rel_err(o_sc, o_fu, n, &rep.nonfinite);
            if (e > rep.max_rel) rep.max_rel = e;
            if (e > 1e-6) rep.failures++;
        }

        /* RMSNorm backward (dw accumulation) parity */
        {
            float *dy = (float *)malloc(n * sizeof(float));
            float *dx_sc = (float *)calloc(n, sizeof(float));
            float *dx_fu = (float *)calloc(n, sizeof(float));
            double *dw_sc = (double *)calloc(cols, sizeof(double));
            double *dw_fu = (double *)calloc(cols, sizeof(double));
            if (!dy || !dx_sc || !dx_fu || !dw_sc || !dw_fu) {
                rep.failures++;
            } else {
                for (size_t i = 0u; i < n; i++) dy[i] = rng_range(&rng, -1.0f, 1.0f);
                if (wubu_fastpath_rmsnorm_bwd_f32(&sc, x, w, rr_sc, dy, dx_sc,
                                                  dw_sc, rows, cols) != 0 ||
                    wubu_fastpath_rmsnorm_bwd_f32(&fu, x, w, rr_fu, dy, dx_fu,
                                                  dw_fu, rows, cols) != 0) {
                    rep.failures++;
                } else {
                    double e = max_rel_err(dx_sc, dx_fu, n, &rep.nonfinite);
                    for (size_t c = 0u; c < cols; c++) {
                        double aa = fabs(dw_sc[c]);
                        double bb = fabs(dw_fu[c]);
                        double denom = aa > bb ? aa : bb;
                        if (denom < 1e-12) denom = 1e-12;
                        double rel = fabs(dw_sc[c] - dw_fu[c]) / denom;
                        if (rel > e) e = rel;
                        if (!isfinite(dw_sc[c]) || !isfinite(dw_fu[c])) rep.nonfinite++;
                    }
                    if (e > rep.max_rel) rep.max_rel = e;
                    if (e > 1e-6) rep.failures++;
                }
            }
            free(dy); free(dx_sc); free(dx_fu); free(dw_sc); free(dw_fu);
        }

        /* Hyper-RMSNorm forward/backward parity (fastpath live path) */
        {
            float *dy = (float *)malloc(n * sizeof(float));
            float *dx_sc = (float *)calloc(n, sizeof(float));
            float *dx_fu = (float *)calloc(n, sizeof(float));
            double *dw_sc = (double *)calloc(cols, sizeof(double));
            double *dw_fu = (double *)calloc(cols, sizeof(double));
            double dc_sc = 0.0, dc_fu = 0.0;
            if (!dy || !dx_sc || !dx_fu || !dw_sc || !dw_fu) {
                rep.failures++;
            } else if (wubu_fastpath_hyp_rmsnorm_fwd_f32(&sc, x, w, o_sc, rr_sc,
                                                         rows, cols, 0.4, 0.5) != 0 ||
                       wubu_fastpath_hyp_rmsnorm_fwd_f32(&fu, x, w, o_fu, rr_fu,
                                                         rows, cols, 0.4, 0.5) != 0) {
                rep.failures++;
            } else {
                double e = max_rel_err(o_sc, o_fu, n, &rep.nonfinite);
                double er = max_rel_err(rr_sc, rr_fu, rows, &rep.nonfinite);
                if (er > e) e = er;
                for (size_t i = 0u; i < n; i++) dy[i] = rng_range(&rng, -1.0f, 1.0f);
                if (wubu_fastpath_hyp_rmsnorm_bwd_f32(&sc, x, w, rr_sc, dy, dx_sc,
                                                      dw_sc, rows, cols, 0.4, 0.5,
                                                      &dc_sc) != 0 ||
                    wubu_fastpath_hyp_rmsnorm_bwd_f32(&fu, x, w, rr_fu, dy, dx_fu,
                                                      dw_fu, rows, cols, 0.4, 0.5,
                                                      &dc_fu) != 0) {
                    rep.failures++;
                } else {
                    double eb = max_rel_err(dx_sc, dx_fu, n, &rep.nonfinite);
                    if (eb > e) e = eb;
                    for (size_t c = 0u; c < cols; c++) {
                        double aa = fabs(dw_sc[c]);
                        double bb = fabs(dw_fu[c]);
                        double denom = aa > bb ? aa : bb;
                        if (denom < 1e-12) denom = 1e-12;
                        double rel = fabs(dw_sc[c] - dw_fu[c]) / denom;
                        if (rel > e) e = rel;
                        if (!isfinite(dw_sc[c]) || !isfinite(dw_fu[c])) rep.nonfinite++;
                    }
                    double aa = fabs(dc_sc);
                    double bb = fabs(dc_fu);
                    double denom = aa > bb ? aa : bb;
                    if (denom < 1e-12) denom = 1e-12;
                    double dcr = fabs(dc_sc - dc_fu) / denom;
                    if (dcr > e) e = dcr;
                }
                if (e > rep.max_rel) rep.max_rel = e;
                if (e > 1e-6) rep.failures++;
            }
            free(dy); free(dx_sc); free(dx_fu); free(dw_sc); free(dw_fu);
        }
        rep.shapes++;
        free(res); free(x); free(w); free(o_sc); free(o_fu); free(rr_sc); free(rr_fu);
    }
    return rep;
}

/* Scalar-vs-fused parity for the double / EuclidParam fastpath helpers that
 * are dispatched off the active ISA selector. */
static ParityReport run_double_parity(void)
{
    ParityReport rep;
    memset(&rep, 0, sizeof(rep));
    const size_t n = 37u;
    Rng rng = {0x6a09e667f3bcc909ULL};
    double a[37], b[37], o_sc[37], o_fu[37];
    float fa[37], fb[37], fo_sc[37], fo_fu[37];
    for (size_t i = 0u; i < n; i++) {
        a[i] = (double)rng_range(&rng, -1.5f, 1.5f);
        b[i] = (double)rng_range(&rng, -1.5f, 1.5f);
        fa[i] = (float)a[i];
        fb[i] = (float)b[i];
    }
    double vals_sc[5], vals_fu[5];
    size_t nv = 0u;

    wubu_fastpath_set_forced_isa(WUBU_FASTPATH_SCALAR);
    vals_sc[nv++] = wubu_fastpath_l2norm_f32(fa, n);
    vals_sc[nv++] = wubu_fastpath_dot_f64(a, b, n);
    vals_sc[nv++] = wubu_fastpath_dot_f32_f64(fa, b, n);
    vals_sc[nv++] = wubu_fastpath_norm2_f64(a, n);
    wubu_fastpath_scale_f64(o_sc, a, 1.25, n);
    wubu_fastpath_axpby_f64(o_sc, a, b, 1.25, -0.5, n);
    for (size_t i = 0u; i < n; i++) o_sc[i] = o_sc[i] * 0.5 + 1.0;
    double silu_sc[37], silu_fu[37];
    wubu_fastpath_silu_mul_f64(silu_sc, a, b, n);
    wubu_fastpath_softmax_f64(a, o_sc, n, NULL);
    wubu_fastpath_scale_f32(fo_sc, fa, 0.75, n);
    wubu_fastpath_axpby_f32(fo_sc, fa, fb, 0.75, -0.25, n);

    wubu_fastpath_set_forced_isa(WUBU_FASTPATH_AUTO);
    vals_fu[0] = wubu_fastpath_l2norm_f32(fa, n);
    vals_fu[1] = wubu_fastpath_dot_f64(a, b, n);
    vals_fu[2] = wubu_fastpath_dot_f32_f64(fa, b, n);
    vals_fu[3] = wubu_fastpath_norm2_f64(a, n);
    wubu_fastpath_scale_f64(o_fu, a, 1.25, n);
    wubu_fastpath_axpby_f64(o_fu, a, b, 1.25, -0.5, n);
    for (size_t i = 0u; i < n; i++) o_fu[i] = o_fu[i] * 0.5 + 1.0;
    wubu_fastpath_silu_mul_f64(silu_fu, a, b, n);
    wubu_fastpath_softmax_f64(a, o_fu, n, NULL);
    wubu_fastpath_scale_f32(fo_fu, fa, 0.75, n);
    wubu_fastpath_axpby_f32(fo_fu, fa, fb, 0.75, -0.25, n);
    wubu_fastpath_set_forced_isa(WUBU_FASTPATH_AUTO);

    for (size_t i = 0u; i < nv; i++) {
        double aa = fabs(vals_sc[i]);
        double bb = fabs(vals_fu[i]);
        double denom = aa > bb ? aa : bb;
        if (denom < 1e-12) denom = 1e-12;
        double e = fabs(vals_sc[i] - vals_fu[i]) / denom;
        if (!isfinite(vals_sc[i]) || !isfinite(vals_fu[i])) rep.nonfinite++;
        if (e > rep.max_rel) rep.max_rel = e;
    }
    double e1 = 0.0, e3 = 0.0;
    for (size_t i = 0u; i < n; i++) {
        double aa = fabs(o_sc[i]);
        double bb = fabs(o_fu[i]);
        double denom = aa > bb ? aa : bb;
        if (denom < 1e-12) denom = 1e-12;
        double e = fabs(o_sc[i] - o_fu[i]) / denom;
        if (e > e1) e1 = e;
        if (!isfinite(o_sc[i]) || !isfinite(o_fu[i])) rep.nonfinite++;
        aa = fabs(silu_sc[i]);
        bb = fabs(silu_fu[i]);
        denom = aa > bb ? aa : bb;
        if (denom < 1e-12) denom = 1e-12;
        e = fabs(silu_sc[i] - silu_fu[i]) / denom;
        if (e > e3) e3 = e;
        if (!isfinite(silu_sc[i]) || !isfinite(silu_fu[i])) rep.nonfinite++;
    }
    double e2 = max_rel_err(fo_sc, fo_fu, n, &rep.nonfinite);
    if (e1 > rep.max_rel) rep.max_rel = e1;
    if (e2 > rep.max_rel) rep.max_rel = e2;
    if (e3 > rep.max_rel) rep.max_rel = e3;
    if (rep.max_rel > 1e-6 || rep.nonfinite != 0) rep.failures++;
    rep.shapes = 1u;
    return rep;
}

/* ------------------------------------------------------------------------- */
/* ISA forcing must fail closed                                              */
/* ------------------------------------------------------------------------- */

/* Planted-failure fixture: invalid/NaN/out-of-range configuration must be
 * rejected by validation rather than silently producing garbage output. */
static int check_planted_config_rejected(void)
{
    WuBuFastPathCfg base;
    wubu_fastpath_cfg_default(&base, 32u);
    int rejected = 0;

    WuBuFastPathCfg bad = base;
    bad.eps = NAN;
    if (wubu_fastpath_cfg_validate(&bad) != 0) rejected++;
    bad = base;
    bad.clamp_min = 1.0f;
    bad.clamp_max = 0.0f;
    if (wubu_fastpath_cfg_validate(&bad) != 0) rejected++;
    bad = base;
    bad.scale_step = -1.0f;
    if (wubu_fastpath_cfg_validate(&bad) != 0) rejected++;
    bad = base;
    bad.isa = (WuBuFastPathIsa)99;
    if (wubu_fastpath_cfg_validate(&bad) != 0) rejected++;

    float x[32], w[32], y[32];
    for (int i = 0; i < 32; i++) { x[i] = 1.0f; w[i] = 1.0f; y[i] = 0.0f; }
    bad = base;
    bad.eps = NAN;
    if (wubu_fastpath_rmsnorm_scale_f32(&bad, x, w, 1.0f, y, NULL, 1u, 32u) != -1) {
        return 0;
    }
    return rejected == 4;
}

static int check_forced_unsupported_rejected(int *rejected_out)
{
    int ok = 1;
    WuBuFastPathIsa before = wubu_fastpath_active_isa();
    int rejected = 0;

    /* An out-of-range ISA identifier is always unsupported. */
    if (wubu_fastpath_set_forced_isa((WuBuFastPathIsa)99) == -1) rejected++;
    else ok = 0;
    if (wubu_fastpath_active_isa() != before) ok = 0;

    if (!wubu_fastpath_isa_supported(WUBU_FASTPATH_AVX512)) {
        if (wubu_fastpath_set_forced_isa(WUBU_FASTPATH_AVX512) == -1) rejected++;
        else ok = 0;
        if (wubu_fastpath_active_isa() != before) ok = 0;
        WuBuFastPathCfg cfg;
        wubu_fastpath_cfg_default(&cfg, 32u);
        cfg.isa = WUBU_FASTPATH_AVX512;
        float x[32], w[32], y[32];
        for (int i = 0; i < 32; i++) { x[i] = 1.0f + (float)i; w[i] = 1.0f; y[i] = 0.0f; }
        if (wubu_fastpath_rmsnorm_scale_f32(&cfg, x, w, 1.0f, y, NULL, 1u, 32u) != -1) ok = 0;
    }
    if (!wubu_fastpath_isa_supported(WUBU_FASTPATH_AVX2)) {
        if (wubu_fastpath_set_forced_isa(WUBU_FASTPATH_AVX2) == -1) rejected++;
        else ok = 0;
        if (wubu_fastpath_active_isa() != before) ok = 0;
    }
    (void)wubu_fastpath_set_forced_isa(WUBU_FASTPATH_AUTO);
    if (rejected_out) *rejected_out = rejected;
    return ok && rejected >= 1;
}

/* ------------------------------------------------------------------------- */
/* BitBall int4/int8 packed-weight dispatch parity                           */
/* ------------------------------------------------------------------------- */

static int test_bitball_dispatch(double *parity_out, double *act4_out,
                                 double *act8_out, size_t *packed_out,
                                 size_t *fp32_out)
{
    const uint32_t rows = 48u;
    const uint32_t cols = 64u;
    WuBuBitBallCfg bcfg;
    wubu_bitball_default_cfg(&bcfg, rows, cols);
    bcfg.group_size = 16u;
    bcfg.encoding = WUBU_BITBALL_PACK_TWO_BIT;
    bcfg.lut_trits = 4u;

    WuBuBitBallMatrix mat;
    memset(&mat, 0, sizeof(mat));
    if (wubu_bitball_matrix_init(&mat, &bcfg) != 0) return -1;

    size_t n = (size_t)rows * (size_t)cols;
    double *wts = (double *)malloc(n * sizeof(double));
    double *xb = (double *)malloc((size_t)cols * 4u * sizeof(double));
    double *yb_ref = (double *)malloc((size_t)rows * 4u * sizeof(double));
    float *xf = (float *)malloc((size_t)cols * 4u * sizeof(float));
    float *yf = (float *)malloc((size_t)rows * 4u * sizeof(float));
    if (!wts || !xb || !yb_ref || !xf || !yf) {
        free(wts); free(xb); free(yb_ref); free(xf); free(yf);
        wubu_bitball_matrix_free(&mat);
        return -1;
    }
    Rng rng = {0x55aa55aa12345678ULL};
    for (size_t i = 0u; i < n; i++) wts[i] = (double)rng_range(&rng, -1.0f, 1.0f);
    if (wubu_bitball_matrix_quantize(&mat, wts) != 0) {
        free(wts); free(xb); free(yb_ref); free(xf); free(yf);
        wubu_bitball_matrix_free(&mat);
        return -1;
    }
    for (size_t i = 0u; i < (size_t)cols * 4u; i++) xf[i] = rng_range(&rng, -2.0f, 2.0f);
    for (size_t i = 0u; i < (size_t)cols * 4u; i++) xb[i] = (double)xf[i];

    int ok = 1;
    double max_rel = 0.0;
    for (uint32_t bits = 4u; bits <= 8u; bits += 4u) {
        WuBuFastPathCfg fc;
        wubu_fastpath_cfg_default(&fc, cols);
        fc.act_bits = bits;
        fc.act_shell_size = cols;
        fc.isa = WUBU_FASTPATH_SCALAR;
        int rc1 = wubu_fastpath_bitball_gemm_f32(&fc, &mat, xf, 4u, yf);
        fc.isa = wubu_fastpath_active_isa();
        int rc2 = wubu_fastpath_bitball_gemm_f32(&fc, &mat, xf, 4u, yf);
        int rc3 = 0;
        for (uint32_t b = 0u; b < 4u && rc3 == 0; b++) {
            const double *row_x = xb + (size_t)b * cols;
            double *row_y = yb_ref + (size_t)b * rows;
            rc3 = wubu_bitball_gemv_lut_act(&mat, row_x, bits, cols, row_y);
        }
        if (rc1 != 0 || rc2 != 0 || rc3 != 0) { ok = 0; continue; }
        double e = 0.0;
        for (size_t i = 0u; i < (size_t)rows * 4u; i++) {
            double ref = yb_ref[i];
            double got = (double)yf[i];
            double denom = fabs(ref) > fabs(got) ? fabs(ref) : fabs(got);
            if (denom < 1e-12) denom = 1e-12;
            double rel = fabs(ref - got) / denom;
            if (rel > e) e = rel;
            if (!isfinite(got)) ok = 0;
        }
        if (e > max_rel) max_rel = e;
        if (e > 1e-5) ok = 0;
        if (bits == 4u) *act4_out = e; else *act8_out = e;
    }
    if (parity_out) *parity_out = max_rel;
    if (packed_out) *packed_out = (size_t)mat.packed_row_bytes * (size_t)mat.rows;
    if (fp32_out) *fp32_out = (size_t)rows * (size_t)cols * sizeof(float);
    free(wts); free(xb); free(yb_ref); free(xf); free(yf);
    wubu_bitball_matrix_free(&mat);
    return ok ? 0 : -1;
}

/* ------------------------------------------------------------------------- */
/* Unit-test entry                                                           */
/* ------------------------------------------------------------------------- */

static int check_softmax_underflow_parity(void)
{
    const size_t n = 8u;
    double x[8] = { 0.0, -400.0, -600.0, -715.0, -720.0, -745.0, -800.0, -1.0e6 };
    double sc[8], fu[8];
    wubu_fastpath_set_forced_isa(WUBU_FASTPATH_SCALAR);
    wubu_fastpath_softmax_f64(x, sc, n, NULL);
    wubu_fastpath_set_forced_isa(WUBU_FASTPATH_AUTO);
    wubu_fastpath_softmax_f64(x, fu, n, NULL);
    double sum = 0.0, max_abs = 0.0;
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(fu[i]) || fu[i] < 0.0) return 0;
        sum += fu[i];
        double d = fabs(sc[i] - fu[i]);
        if (d > max_abs) max_abs = d;
    }
    if (fabs(sum - 1.0) > 1e-12) return 0;
    if (fabs(fu[0] - 1.0) > 1e-12) return 0;
    return max_abs <= 1e-12;
}

static int unit_tests(void)
{
    printf("=== WuBu fastpath unit tests ===\n");
    WuBuFastPathIsa detected = wubu_fastpath_detect_isa();
    WuBuFastPathIsa active = wubu_fastpath_active_isa();
    printf("detected_isa=%s active_isa=%s\n",
           wubu_fastpath_isa_name(detected), wubu_fastpath_isa_name(active));

    int rejected = 0;
    CHECK(check_forced_unsupported_rejected(&rejected),
          "forced unsupported ISA was not rejected (rejected=%d)", rejected);
    printf("forced unsupported ISA rejection: PASS (%d probes)\n", rejected);
    CHECK(check_planted_config_rejected(),
          "planted invalid/NaN fastpath configuration was not rejected");
    printf("planted invalid configuration rejection: PASS\n");

    ParityReport rep = run_parity_shapes();
    ParityReport drep = run_double_parity();
    rep.shapes += drep.shapes;
    rep.failures += drep.failures;
    rep.nonfinite += drep.nonfinite;
    if (drep.max_rel > rep.max_rel) rep.max_rel = drep.max_rel;
    CHECK(rep.failures == 0 && rep.nonfinite == 0,
          "scalar-vs-fused parity failed (max_rel=%.3e shapes=%zu nonfinite=%d failures=%d)",
          rep.max_rel, rep.shapes, rep.nonfinite, rep.failures);
    CHECK(rep.max_rel <= 1e-6, "parity max_rel=%.3e > 1e-6", rep.max_rel);
    printf("scalar-vs-fused parity: PASS (shapes=%zu max_rel=%.3e nonfinite=0)\n",
           rep.shapes, rep.max_rel);
    CHECK(check_softmax_underflow_parity(),
          "softmax underflow exponent parity failed");
    printf("softmax underflow exponent parity: PASS\n");

    double bb_par = 0.0, bb4 = 0.0, bb8 = 0.0;
    size_t packed = 0u, fp32 = 0u;
    CHECK(test_bitball_dispatch(&bb_par, &bb4, &bb8, &packed, &fp32) == 0,
          "bitball int4/int8 dispatch parity failed (4bit=%.3e 8bit=%.3e)",
          bb4, bb8);
    CHECK(packed < fp32, "packed weight bytes %zu >= fp32 bytes %zu", packed, fp32);
    printf("bitball int4/int8 packed dispatch: PASS (4bit=%.3e 8bit=%.3e "
           "packed=%zuB fp32=%zuB)\n", bb4, bb8, packed, fp32);

    /* Model-level fastpath=0 vs fastpath=1 forward parity (same weights). */
    WuBuConfig cfg = wubu_preset(WUBU_SCALE_TINY);
    cfg.n_layers = 1u;
    cfg.d_model = 32u;
    cfg.n_heads = 2u;
    cfg.d_ff = 64u;
    cfg.ctx_len = 8u;
    cfg.lambda_conf = 0.0f;
    cfg.n_loops = 1u;
    cfg.fastpath = 0u;
    WuBuModel m;
    memset(&m, 0, sizeof(m));
    CHECK(wubu_init(&m, &cfg, 42u) == 0, "model init failed");
    WuBuState st;
    CHECK(wubu_state_init(&st, &cfg) == 0, "state init failed");
    float logits0[256], logits1[256];
    uint8_t toks[8] = { 11u, 42u, 7u, 99u, 3u, 250u, 1u, 128u };
    for (int i = 0; i < 8; i++) {
        wubu_state_reset(&st);
        wubu_step_token(&m, &st, toks[i], logits0);
        m.cfg.fastpath = 1u;
        wubu_state_reset(&st);
        wubu_step_token(&m, &st, toks[i], logits1);
        m.cfg.fastpath = 0u;
    }
    int nf = 0;
    double mrel = max_rel_err(logits0, logits1, 256u, &nf);
    CHECK(nf == 0 && mrel <= 1e-5,
          "model fastpath=0 vs fastpath=1 logits parity failed (max_rel=%.3e nonfinite=%d)",
          mrel, nf);
    printf("model fastpath=0 vs fastpath=1 logits: PASS (max_rel=%.3e)\n", mrel);
    wubu_state_free(&st);
    wubu_free(&m);

    printf("ALL FASTPATH UNIT TESTS PASSED\n");
    return 0;
}

/* ------------------------------------------------------------------------- */
/* Gate benchmark mode                                                       */
/* ------------------------------------------------------------------------- */

static WuBuConfig bench_model_cfg(void)
{
    WuBuConfig cfg = wubu_preset(WUBU_SCALE_TINY);
    cfg.n_layers = 1u;
    cfg.d_model = 32u;
    cfg.n_heads = 2u;
    cfg.d_ff = 64u;
    cfg.ctx_len = 64u;
    cfg.lambda_conf = 0.0f;
    cfg.n_loops = 1u;
    cfg.fastpath = 1u;
    return cfg;
}

static double bench_model_toks(WuBuModel *m, size_t iters, int trials)
{
    const size_t seq = 16u;
    uint8_t toks[16];
    for (size_t i = 0u; i < seq; i++) toks[i] = (uint8_t)((i * 7u + 11u) % 251u);
    double best = 0.0;
    for (int trial = 0; trial < trials; trial++) {
        for (int w = 0; w < 4; w++)
            (void)wubu_seq_forward_backward(m, toks, seq - 1u, NULL, NULL);
        double t0 = now_cpu_s();
        for (size_t i = 0u; i < iters; i++)
            (void)wubu_seq_forward_backward(m, toks, seq - 1u, NULL, NULL);
        double dt = now_cpu_s() - t0;
        if (!(dt > 0.0) || !isfinite(dt)) return 0.0;
        double tps = (double)iters * (double)(seq - 1u) / dt;
        if (tps > best) best = tps;
    }
    return best;
}

static double bench_rmsnorm_op(double *scalar_us, double *fused_us, double *parity)
{
    const size_t rows = 64u;
    const size_t cols = 1024u;
    const size_t n = rows * cols;
    const int reps = 9;
    float *res = (float *)malloc(n * sizeof(float));
    float *x = (float *)malloc(n * sizeof(float));
    float *w = (float *)malloc(cols * sizeof(float));
    float *out = (float *)malloc(n * sizeof(float));
    float *ref = (float *)malloc(n * sizeof(float));
    if (!res || !x || !w || !out || !ref) {
        free(res); free(x); free(w); free(out); free(ref);
        return 0.0;
    }
    Rng rng = {0x3141592653589793ULL};
    for (size_t i = 0u; i < n; i++) {
        res[i] = rng_range(&rng, -1.0f, 1.0f);
        x[i] = rng_range(&rng, -2.0f, 2.0f);
    }
    for (size_t c = 0u; c < cols; c++) w[c] = rng_range(&rng, 0.5f, 1.5f);
    WuBuFastPathCfg sc, fu;
    wubu_fastpath_cfg_default(&sc, cols);
    wubu_fastpath_cfg_default(&fu, cols);
    sc.isa = WUBU_FASTPATH_SCALAR;
    fu.isa = wubu_fastpath_active_isa();

    (void)wubu_fastpath_add_rmsnorm_scale_f32(&sc, res, x, w, 1.0f, ref, NULL, rows, cols);
    (void)wubu_fastpath_add_rmsnorm_scale_f32(&fu, res, x, w, 1.0f, out, NULL, rows, cols);
    int nf = 0;
    *parity = max_rel_err(ref, out, n, &nf);
    if (nf) *parity = 1.0;

    double best_sc = 1e30, best_fu = 1e30;
    for (int r = 0; r < reps; r++) {
        double t0 = now_cpu_s();
        (void)wubu_fastpath_add_rmsnorm_scale_f32(&sc, res, x, w, 1.0f, out, NULL, rows, cols);
        double d = now_cpu_s() - t0;
        if (d < best_sc) best_sc = d;
        t0 = now_cpu_s();
        (void)wubu_fastpath_add_rmsnorm_scale_f32(&fu, res, x, w, 1.0f, out, NULL, rows, cols);
        d = now_cpu_s() - t0;
        if (d < best_fu) best_fu = d;
    }
    if (!(best_sc > 0.0)) best_sc = 1e-9;
    if (!(best_fu > 0.0)) best_fu = 1e-9;
    *scalar_us = best_sc * 1e6;
    *fused_us = best_fu * 1e6;
    free(res); free(x); free(w); free(out); free(ref);
    return best_sc / best_fu;
}

static double bench_softmax_op(double *scalar_us, double *fused_us, double *parity)
{
    const size_t n = 1u << 16;
    const int reps = 9;
    float *x = (float *)malloc(n * sizeof(float));
    float *out = (float *)malloc(n * sizeof(float));
    float *ref = (float *)malloc(n * sizeof(float));
    if (!x || !out || !ref) { free(x); free(out); free(ref); return 0.0; }
    Rng rng = {0x2718281828459045ULL};
    for (size_t i = 0u; i < n; i++) x[i] = rng_range(&rng, -4.0f, 4.0f);
    WuBuFastPathCfg sc, fu;
    wubu_fastpath_cfg_default(&sc, n);
    wubu_fastpath_cfg_default(&fu, n);
    sc.isa = WUBU_FASTPATH_SCALAR;
    fu.isa = wubu_fastpath_active_isa();

    double lse_sc = 0.0, lse_fu = 0.0;
    (void)wubu_fastpath_online_softmax_f32(&sc, x, ref, n, &lse_sc);
    (void)wubu_fastpath_online_softmax_f32(&fu, x, out, n, &lse_fu);
    int nf = 0;
    *parity = max_rel_err(ref, out, n, &nf);
    if (nf) *parity = 1.0;
    if (!isfinite(lse_sc) || !isfinite(lse_fu)) *parity = 1.0;

    double best_sc = 1e30, best_fu = 1e30;
    for (int r = 0; r < reps; r++) {
        double t0 = now_cpu_s();
        (void)wubu_fastpath_online_softmax_f32(&sc, x, out, n, NULL);
        double d = now_cpu_s() - t0;
        if (d < best_sc) best_sc = d;
        t0 = now_cpu_s();
        (void)wubu_fastpath_online_softmax_f32(&fu, x, out, n, NULL);
        d = now_cpu_s() - t0;
        if (d < best_fu) best_fu = d;
    }
    if (!(best_sc > 0.0)) best_sc = 1e-9;
    if (!(best_fu > 0.0)) best_fu = 1e-9;
    *scalar_us = best_sc * 1e6;
    *fused_us = best_fu * 1e6;
    free(x); free(out); free(ref);
    return best_sc / best_fu;
}

static void make_heldout(uint8_t *buf, size_t len)
{
    static const char *paths[] = {
        "docs/PHASE7_8_REDTEAM_AUDIT.md",
        "README.md",
        "WUBU_SPEC.md",
        NULL
    };
    for (size_t p = 0; paths[p]; p++) {
        FILE *fp = fopen(paths[p], "rb");
        if (!fp) continue;
        if (fseek(fp, 0, SEEK_END) == 0) {
            long sz = ftell(fp);
            long start = (sz > (long)len * 2) ? (long)len : 0;
            if (sz > start + (long)len) {
                if (fseek(fp, start, SEEK_SET) == 0 &&
                    fread(buf, 1, len, fp) == len) {
                    fclose(fp);
                    return;
                }
            }
        }
        fclose(fp);
    }
    /* Deterministic non-repeating byte stream (no sentence loop). */
    uint64_t state = 0x9E3779B97F4A7C15ull;
    for (size_t i = 0u; i < len; i++) {
        state += 0x9E3779B97F4A7C15ull;
        uint64_t z = state;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        z ^= z >> 31;
        buf[i] = (uint8_t)('a' + (z % 26u));
    }
}

static int gate_bench_mode(int argc, char **argv)
{
    size_t model_iters = 4096u;
    for (int i = 0; i < argc; i++) {
        if (strcmp(argv[i], "--model-iters") == 0 && i + 1 < argc)
            model_iters = (size_t)strtoull(argv[i + 1], NULL, 10);
    }
    if (model_iters == 0u) model_iters = 1u;

    WuBuFastPathIsa detected = wubu_fastpath_detect_isa();
    int rejected = 0;
    int reject_ok = check_forced_unsupported_rejected(&rejected);
    int planted_ok = check_planted_config_rejected();
    (void)wubu_fastpath_set_forced_isa(WUBU_FASTPATH_AUTO);

    ParityReport rep = run_parity_shapes();
    ParityReport drep = run_double_parity();
    rep.shapes += drep.shapes;
    rep.failures += drep.failures;
    rep.nonfinite += drep.nonfinite;
    if (drep.max_rel > rep.max_rel) rep.max_rel = drep.max_rel;

    double rms_sc_us = 0.0, rms_fu_us = 0.0, rms_par = 1.0;
    double rms_speedup = bench_rmsnorm_op(&rms_sc_us, &rms_fu_us, &rms_par);
    double sm_sc_us = 0.0, sm_fu_us = 0.0, sm_par = 1.0;
    double sm_speedup = bench_softmax_op(&sm_sc_us, &sm_fu_us, &sm_par);

    double bb_par = 1.0, bb4 = 1.0, bb8 = 1.0;
    size_t bb_packed = 0u, bb_fp32 = 0u;
    int bb_ok = test_bitball_dispatch(&bb_par, &bb4, &bb8, &bb_packed, &bb_fp32);

    /* Full-model throughput: fused dispatch vs the scalar baseline measured
     * in the same process with the same weights, timing with process CPU time. */
    WuBuConfig cfg = bench_model_cfg();
    WuBuModel m;
    memset(&m, 0, sizeof(m));
    int init_ok = (wubu_init(&m, &cfg, 42u) == 0) ? 1 : 0;
    double toks_fused = 0.0, toks_scalar = 0.0;
    if (init_ok) {
        /* Interleave fused/scalar pairs so host-load drift hits both sides
         * equally (best of three pairs, same process CPU-time clock). */
        for (int pair = 0; pair < 3; pair++) {
            (void)wubu_fastpath_set_forced_isa(WUBU_FASTPATH_AUTO);
            double f = bench_model_toks(&m, model_iters, 1);
            (void)wubu_fastpath_set_forced_isa(WUBU_FASTPATH_SCALAR);
            double s = bench_model_toks(&m, model_iters, 1);
            if (f > toks_fused) toks_fused = f;
            if (s > toks_scalar) toks_scalar = s;
        }
        (void)wubu_fastpath_set_forced_isa(WUBU_FASTPATH_AUTO);
    }
    double model_speedup = (toks_scalar > 0.0) ? (toks_fused / toks_scalar) : 0.0;

    /* Held-out BPC parity (same weights): fastpath=0 vs fastpath=1. */
    double bpc_scalar = 0.0, bpc_fused = 0.0;
    if (init_ok) {
        uint8_t data[1024];
        make_heldout(data, sizeof(data));
        WuBuEvalStats ev;
        m.cfg.fastpath = 0u;
        if (wubu_eval_bytes(&m, data, sizeof(data), 4, &ev) == 0) bpc_scalar = ev.bpc;
        m.cfg.fastpath = 1u;
        if (wubu_eval_bytes(&m, data, sizeof(data), 4, &ev) == 0) bpc_fused = ev.bpc;
        m.cfg.fastpath = 1u;
    }
    double bpc_delta = fabs(bpc_fused - bpc_scalar);

    /* Hot-path scalar exp/log counter probe on the fused model path. */
    uint64_t hot_calls = 1u;
    double hot_loss = 0.0;
    if (init_ok) {
        WuBuConfig hcfg = wubu_preset(WUBU_SCALE_BASE);
        hcfg.n_layers = 1u;
        hcfg.d_model = 32u;
        hcfg.n_heads = 2u;
        hcfg.d_ff = 64u;
        hcfg.ctx_len = 8u;
        hcfg.lambda_conf = 0.0f;
        hcfg.n_loops = 1u;
        hcfg.fastpath = 1u;
        WuBuModel hm;
        memset(&hm, 0, sizeof(hm));
        if (wubu_init(&hm, &hcfg, 42u) == 0) {
            uint8_t tok[3] = { 'a', 'b', 'c' };
            (void)wubu_seq_forward_backward(&hm, tok, 2u, NULL, NULL);
            wubu_kernel_scalar_transcendental_reset();
            hot_loss = wubu_seq_forward_backward(&hm, tok, 2u, NULL, NULL);
            hot_calls = wubu_kernel_scalar_transcendental_count();
            wubu_free(&hm);
        }
    }

    int finite_ok = 1;
    if (!isfinite(rep.max_rel) || !isfinite(rms_speedup) || !isfinite(sm_speedup) ||
        !isfinite(model_speedup) || !isfinite(bpc_delta) || !isfinite(toks_fused) ||
        !isfinite(toks_scalar) || !isfinite(bpc_scalar) || !isfinite(bpc_fused) ||
        !isfinite(hot_loss)) {
        finite_ok = 0;
    }

    printf("FASTPATH_JSON {\"schema\":\"wubu.fastpath_gate_bench/1\","
           "\"detected_isa\":\"%s\",\"active_isa\":\"%s\","
           "\"forced_unsupported_rejected\":%s,"
           "\"planted_config_rejected\":%s,"
           "\"parity\":{\"shapes\":%zu,\"max_rel_err\":%.12g,\"nonfinite\":%d,\"failures\":%d},"
           "\"rmsnorm\":{\"scalar_us\":%.12g,\"fused_us\":%.12g,\"speedup\":%.12g,\"max_rel_err\":%.12g},"
           "\"softmax\":{\"scalar_us\":%.12g,\"fused_us\":%.12g,\"speedup\":%.12g,\"max_rel_err\":%.12g},"
           "\"bitball\":{\"ok\":%d,\"max_rel_err\":%.12g,\"act4_rel_err\":%.12g,"
               "\"act8_rel_err\":%.12g,\"packed_bytes\":%zu,\"fp32_bytes\":%zu},"
           "\"model\":{\"iters\":%zu,\"fused_toks_per_sec\":%.12g,"
               "\"scalar_toks_per_sec\":%.12g,\"speedup\":%.12g},"
           "\"bpc\":{\"scalar\":%.12g,\"fused\":%.12g,\"delta\":%.12g},"
           "\"hotpath\":{\"scalar_transcendental_calls\":%llu,\"loss\":%.12g},"
           "\"finite\":%s}\n",
           wubu_fastpath_isa_name(detected), wubu_fastpath_isa_name(wubu_fastpath_active_isa()),
           reject_ok ? "true" : "false",
           planted_ok ? "true" : "false",
           rep.shapes, rep.max_rel, rep.nonfinite, rep.failures,
           rms_sc_us, rms_fu_us, rms_speedup, rms_par,
           sm_sc_us, sm_fu_us, sm_speedup, sm_par,
           bb_ok == 0 ? 1 : 0, bb_par, bb4, bb8, bb_packed, bb_fp32,
           model_iters, toks_fused, toks_scalar, model_speedup,
           bpc_scalar, bpc_fused, bpc_delta,
           (unsigned long long)hot_calls, hot_loss,
           finite_ok ? "true" : "false");

    if (init_ok) wubu_free(&m);
    return finite_ok ? 0 : 1;
}

static int model_bench_mode(int argc, char **argv)
{
    const char *isa_name = "auto";
    size_t iters = 4096u;
    for (int i = 0; i < argc; i++) {
        if (strcmp(argv[i], "--isa") == 0 && i + 1 < argc) isa_name = argv[++i];
        if (strcmp(argv[i], "--iters") == 0 && i + 1 < argc)
            iters = (size_t)strtoull(argv[++i], NULL, 10);
    }
    if (iters == 0u) iters = 1u;
    WuBuFastPathIsa isa = wubu_fastpath_detect_isa();
    if (strcmp(isa_name, "scalar") == 0) isa = WUBU_FASTPATH_SCALAR;
    else if (strcmp(isa_name, "avx2") == 0) isa = WUBU_FASTPATH_AVX2;
    else if (strcmp(isa_name, "avx512") == 0) isa = WUBU_FASTPATH_AVX512;
    if (wubu_fastpath_set_forced_isa(isa) != 0) {
        fprintf(stderr, "unsupported fastpath ISA requested: %s\n", isa_name);
        return 2;
    }

    WuBuConfig cfg = bench_model_cfg();
    WuBuModel m;
    memset(&m, 0, sizeof(m));
    if (wubu_init(&m, &cfg, 42u) != 0) return 2;
    double tps = bench_model_toks(&m, iters, 3);
    wubu_free(&m);
    (void)wubu_fastpath_set_forced_isa(WUBU_FASTPATH_AUTO);
    int finite = (isfinite(tps) && tps > 0.0) ? 1 : 0;
    printf("FASTPATH_MODEL_JSON {\"schema\":\"wubu.fastpath_model_bench\","
           "\"isa\":\"%s\",\"iters\":%zu,\"toks_per_sec\":%.12g,\"finite\":%s}\n",
           wubu_fastpath_isa_name(isa), iters, tps, finite ? "true" : "false");
    return finite ? 0 : 1;
}

int main(int argc, char **argv)
{
    setvbuf(stdout, NULL, _IOLBF, 0);
    if (argc > 1 && strcmp(argv[1], "--gate-bench") == 0)
        return gate_bench_mode(argc - 2, argv + 2);
    if (argc > 1 && strcmp(argv[1], "--model-bench") == 0)
        return model_bench_mode(argc - 2, argv + 2);
    return unit_tests();
}
