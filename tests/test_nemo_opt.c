/*
 * test_nemo_opt.c -- Gate AM: NVIDIA-NeMo SLERM Lane 1.
 *
 * Anti-LARP verification for include/wubu_nemo_opt.h:
 *   - finite-difference check on Riemannian transport/retraction (rel_err < 1e-6)
 *   - Newton-Schulz orthogonality ||U^T U - I||_F < 1e-3
 *   - real-corpus compute-matched Euclidean (Adam) vs Riemannian-Muon training
 *   - interior ball closure max_bn2 < 0.85
 *   - planted-failing fixtures (NaN gradient, escaping retraction, bad checksum)
 *   - deterministic Automodel shell sharding + Run manifest JSON
 *   - warm-start `.wubu` named-tensor optimizer state round-trip
 *
 * Pure C11; builds under -Werror and ASan+UBSan+LSan.
 */
#include "wubu_nemo_opt.h"
#include "wubu_model.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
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

static double vnorm2(const double *x, size_t d)
{
    double s = 0.0;
    for (size_t i = 0; i < d; i++) s += x[i] * x[i];
    return s;
}

static double vnorm(const double *x, size_t d) { return sqrt(vnorm2(x, d)); }

static int same_vec(const double *a, const double *b, size_t d)
{
    for (size_t i = 0; i < d; i++)
        if (a[i] != b[i]) return 0;
    return 1;
}

/* ------------------------------------------------------------------------ */
/* 1. Finite-difference checks on parallel transport + exp retraction        */
/* ------------------------------------------------------------------------ */

static double fd_transport_retraction(double c, size_t d)
{
    double x[8], u[8], v[8];
    for (size_t i = 0; i < d; i++) {
        x[i] = 0.18 * sin(0.7 * (double)(i + 1u));
        u[i] = 0.25 * cos(0.4 * (double)(i + 1u));
        v[i] = 0.20 * sin(1.1 * (double)(i + 1u) + 0.3);
    }
    /* Keep the base point well inside the ball regardless of configured c. */
    double lim = 0.5 / sqrt(c);
    double xn = vnorm(x, d);
    if (xn > lim) for (size_t i = 0; i < d; i++) x[i] *= lim / xn;

    const double h = 1e-5;
    double worst = 0.0;

    /* (a) Geodesic velocity: d/dt exp_x(t u) == P_{x->gamma(t)} u. */
    {
        double t = 0.15;
        double up[8], um[8], yp[8], ym[8], fd[8], pt[8], yt[8], tu[8];
        for (size_t i = 0; i < d; i++) {
            up[i] = (t + h) * u[i];
            um[i] = (t - h) * u[i];
            tu[i] = t * u[i];
        }
        wubu_riem_exp_map(c, x, up, yp, d);
        wubu_riem_exp_map(c, x, um, ym, d);
        wubu_riem_exp_map(c, x, tu, yt, d);
        for (size_t i = 0; i < d; i++) fd[i] = (yp[i] - ym[i]) / (2.0 * h);
        wubu_riem_parallel_transport(c, x, yt, u, pt, d);
        double den = vnorm(pt, d);
        double diff = 0.0;
        for (size_t i = 0; i < d; i++) {
            double dd = fd[i] - pt[i];
            diff += dd * dd;
        }
        double rel = sqrt(diff) / (den > 1e-12 ? den : 1.0);
        if (rel > worst) worst = rel;
    }

    /* (b) Parallel transport preserves the Riemannian tangent norm. */
    {
        double n0 = wubu_riem_tangent_norm(c, x, v, d);
        double ts[3] = { -0.20, 0.12, 0.30 };
        for (int k = 0; k < 3; k++) {
            double tu[8], y[8], pv[8];
            for (size_t i = 0; i < d; i++) tu[i] = ts[k] * u[i];
            wubu_riem_exp_map(c, x, tu, y, d);
            wubu_riem_parallel_transport(c, x, y, v, pv, d);
            double n1 = wubu_riem_tangent_norm(c, y, pv, d);
            double rel = fabs(n1 - n0) / (n0 > 1e-12 ? n0 : 1.0);
            if (rel > worst) worst = rel;
        }
    }

    /* (c) Retraction round-trip through the exact log map. */
    {
        double tv[8], e[8], lg[8];
        for (size_t i = 0; i < d; i++) tv[i] = 0.05 * v[i];
        wubu_riem_exp_map(c, x, tv, e, d);
        wubu_riem_log_map(c, x, e, lg, d);
        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < d; i++) {
            double da = lg[i] - tv[i];
            num += da * da;
            den += tv[i] * tv[i];
        }
        double rel = sqrt(num) / (sqrt(den) > 1e-12 ? sqrt(den) : 1.0);
        if (rel > worst) worst = rel;
    }

    return worst;
}

/* ------------------------------------------------------------------------ */
/* 2. Newton-Schulz polar orthogonalization                                  */
/* ------------------------------------------------------------------------ */

static double test_newton_schulz(size_t n, int steps)
{
    double *U = (double *)malloc(n * n * sizeof(double));
    if (!U) return 1.0;
    /* Deterministic full-rank, well-conditioned matrix (LCG uniform). */
    uint64_t state = 0x1234567ULL;
    for (size_t i = 0; i < n * n; i++) {
        state = state * 1103515245ULL + 12345ULL;
        double r = (double)((state >> 8) & 0xFFFFu) / 32767.5 - 1.0;
        U[i] = r;
    }
    int rc = wubu_nemo_newton_schulz(U, n, n, steps,
                                     1.5, -0.5, 0.0, 1e-7);
    double resid = (rc == 0) ? wubu_nemo_ortho_residual(U, n, n) : 1.0;
    free(U);
    return resid;
}

/* ------------------------------------------------------------------------ */
/* 3. Muon step on a small quadratic objective                                */
/* ------------------------------------------------------------------------ */

static int test_muon_convergence(double c, double bn2_limit)
{
    const size_t rows = 5u, cols = 4u;
    const size_t n = rows * cols;
    double X[20], target[20], grad[20];

    WuBuNemoMuonCfg cfg;
    wubu_nemo_muon_cfg_default(&cfg);
    cfg.ball_margin = 0.12;
    cfg.ball_closure_max = bn2_limit;
    cfg.ns_steps = 16;
    cfg.max_tangent_norm = 0.5;
    cfg.spectral_scale = 1.0;
    cfg.use_holo = 1;
    cfg.holo_winding_keep = 1.0;

    WuBuNemoMuon st;
    if (wubu_nemo_muon_init(&st, &cfg, rows, cols) != 0) return -1;
    for (size_t i = 0; i < n; i++) {
        X[i] = 0.02 * sin(0.3 * (double)(i + 1u));
        target[i] = 0.18 * cos(0.5 * (double)(i + 1u));
    }
    double init_loss = 0.0;
    for (size_t i = 0; i < n; i++) {
        double dh = X[i] - target[i];
        init_loss += dh * dh;
    }
    double max_bn2 = 0.0;
    int ok = 1;
    double final_loss = init_loss;
    for (int step = 0; step < 200; step++) {
        for (size_t i = 0; i < n; i++) grad[i] = X[i] - target[i];
        WuBuNemoStepDiag diag;
        int rc = wubu_nemo_muon_step(&st, c, X, grad, 0.08, &diag);
        if (rc != 0) { ok = 0; break; }
        double bn2 = c * vnorm2(X, n);
        if (bn2 > max_bn2) max_bn2 = bn2;
        if (!isfinite(bn2) || bn2 >= 1.0) { ok = 0; break; }
        final_loss = 0.0;
        for (size_t i = 0; i < n; i++) {
            double dh = X[i] - target[i];
            final_loss += dh * dh;
        }
    }
    wubu_nemo_muon_destroy(&st);
    if (!ok) return -2;
    if (!(final_loss < init_loss)) return -3;
    if (!(max_bn2 < bn2_limit)) return -4;
    printf("[metric] muon_quadratic_loss=%.6f->%.6f max_bn2=%.6f\n",
           init_loss, final_loss, max_bn2);
    return 0;
}

/* ------------------------------------------------------------------------ */
/* 4. Planted-failing fixtures                                                */
/* ------------------------------------------------------------------------ */

static int test_planted_failures(double c)
{
    const size_t rows = 3u, cols = 3u, n = rows * cols;
    double X[9], X0[9], grad[9];

    WuBuNemoMuonCfg cfg;
    wubu_nemo_muon_cfg_default(&cfg);
    cfg.ns_steps = 5;
    cfg.ball_margin = 1e-12;          /* allow the retraction to approach the boundary */
    cfg.ball_closure_max = 0.35;      /* strict closure so an outward step escapes it    */
    WuBuNemoMuon st;
    if (wubu_nemo_muon_init(&st, &cfg, rows, cols) != 0) return -1;

    for (size_t i = 0; i < n; i++) X[i] = 0.0;
    double radius = sqrt(0.30 / c);
    for (size_t i = 0; i < rows; i++) X[i * cols + i] = radius / sqrt((double)rows);
    memcpy(X0, X, sizeof(X));

    /* (a) NaN gradient must be rejected loudly, leaving X untouched. */
    for (size_t i = 0; i < n; i++) grad[i] = 0.01;
    grad[3] = NAN;
    int rc_nan = wubu_nemo_muon_step(&st, c, X, grad, 0.1, NULL);
    if (!(rc_nan < 0)) { fprintf(stderr, "diag: nan rc=%d\n", rc_nan); return -2; }
    if (!same_vec(X, X0, n)) return -2;

    /* (b) Infinite gradient must also be rejected. */
    grad[3] = INFINITY;
    int rc_inf = wubu_nemo_muon_step(&st, c, X, grad, 0.1, NULL);
    if (!(rc_inf < 0)) { fprintf(stderr, "diag: inf rc=%d\n", rc_inf); return -3; }

    /* (c) An outward step that would retract past closure_max must be rejected. */
    for (size_t i = 0; i < n; i++) grad[i] = -X[i]; /* ascent direction */
    int rc_escape = wubu_nemo_muon_step(&st, c, X, grad, 10.0, NULL);
    if (!(rc_escape == -4)) {
        fprintf(stderr, "diag: escape rc=%d bn2=%.6f\n", rc_escape, c * vnorm2(X, n));
        return -4;
    }
    if (!same_vec(X, X0, n)) return -5;

    /* (d) Direct interior validator rejects an escaped point. */
    double escaped[9];
    for (size_t i = 0; i < n; i++) escaped[i] = X[i] * (2.0 / sqrt(c));
    if (wubu_nemo_validate_interior(c, escaped, n, 0.85) == 0) return -6;

    wubu_nemo_muon_destroy(&st);
    printf("[metric] planted_failures nan=%d inf=%d escape=%d validate=rejected\n",
           rc_nan, rc_inf, rc_escape);
    return 0;
}

/* ------------------------------------------------------------------------ */
/* 5. Automodel sharding + Run manifest + state round-trip                    */
/* ------------------------------------------------------------------------ */

static int test_automodel_and_manifest(void)
{
    WuBuNemoAutoModelCfg cfg;
    wubu_nemo_automodel_cfg_default(&cfg);
    cfg.n_shards = 3u;
    cfg.n_shells = 5u;
    cfg.seed = 12345ULL;
    cfg.c_min = 1e-3;
    cfg.c_ratio = 1.7;
    cfg.c_max = 2.0;

    static const char *names[] = {
        "layers.0.w_in", "layers.0.w_out", "layers.0.w_gate", "layers.0.w_up",
        "layers.0.w_down", "layers.1.w_in", "layers.1.w_gate", "lm_head",
        "embedding", "norm_f"
    };
    WuBuNemoAutoModel a, b;
    if (wubu_nemo_automodel_init(&a, &cfg) != 0) return -1;
    if (wubu_nemo_automodel_init(&b, &cfg) != 0) { wubu_nemo_automodel_free(&a); return -1; }
    for (size_t i = 0; i < sizeof(names) / sizeof(names[0]); i++) {
        if (wubu_nemo_automodel_assign(&a, names[i], 16u, 32u) != 0) return -2;
        if (wubu_nemo_automodel_assign(&b, names[i], 16u, 32u) != 0) return -2;
    }
    int ok = 1;
    for (size_t i = 0; i < a.count; i++) {
        if (a.shards[i].shard >= cfg.n_shards || a.shards[i].shell >= cfg.n_shells) ok = 0;
        if (!(a.shards[i].curvature >= cfg.c_min && a.shards[i].curvature <= cfg.c_max)) ok = 0;
        if (a.shards[i].n_elems != 16u * 32u) ok = 0;
        if (a.shards[i].checksum != wubu_nemo_fnv1a64(names[i], strlen(names[i]))) ok = 0;
    }
    CHECK(ok, "every tensor atomically assigned to exactly one shard + shell");
    CHECK(a.count == sizeof(names) / sizeof(names[0]), "no tensor dropped or duplicated");

    char ja[4096], jb[4096];
    int la = wubu_nemo_automodel_manifest_json(&a, ja, sizeof(ja));
    int lb = wubu_nemo_automodel_manifest_json(&b, jb, sizeof(jb));
    CHECK(la > 0 && la == lb && strcmp(ja, jb) == 0,
          "automodel sharding manifest is deterministic (byte-identical)");

    const char *path = "/tmp/test_nemo_opt_shards.json";
    remove(path);
    CHECK(wubu_nemo_automodel_write_manifest(&a, path) == 0, "manifest atomic write");
    FILE *f = fopen(path, "rb");
    char rd[4096];
    size_t rn = f ? fread(rd, 1u, sizeof(rd) - 1u, f) : 0u;
    if (f) fclose(f);
    rd[rn] = '\0';
    CHECK(rn > 0 && strcmp(rd, ja) == 0, "manifest written == generated JSON");
    CHECK(wubu_nemo_automodel_write_manifest(&a, path) == 0, "overwrite manifest atomically");

    /* Duplicate tensor name must be rejected. */
    CHECK(wubu_nemo_automodel_assign(&a, names[0], 16u, 32u) < 0,
          "duplicate tensor assignment rejected");
    remove(path);
    wubu_nemo_automodel_free(&a);
    wubu_nemo_automodel_free(&b);

    WuBuNemoRunManifest rm;
    wubu_nemo_run_manifest_clear(&rm);
    rm.seed = 42ULL;
    rm.step = 100ULL;
    rm.total_steps = 1000ULL;
    rm.tokens_seen = 4096ULL;
    rm.model_fingerprint = wubu_nemo_fnv1a64("model", 5u);
    rm.corpus_fingerprint = wubu_nemo_fnv1a64("raw corpus bytes", 16u);
    rm.lr_max = 3e-3;
    rm.lr_min = 3e-4;
    rm.curvature = 0.02;
    rm.batch_size = 4u;
    rm.n_shards = 3u;
    memcpy(rm.optimizer, "riemann-muon", 13u);
    memcpy(rm.scaler, "none", 5u);
    char r1[1024], r2[1024], r3[1024];
    int l1 = wubu_nemo_run_manifest_json(&rm, r1, sizeof(r1));
    int l2 = wubu_nemo_run_manifest_json(&rm, r2, sizeof(r2));
    rm.seed = 43ULL;
    int l3 = wubu_nemo_run_manifest_json(&rm, r3, sizeof(r3));
    CHECK(l1 > 0 && l1 == l2 && strcmp(r1, r2) == 0, "run manifest deterministic");
    CHECK(l3 > 0 && strcmp(r1, r3) != 0, "run manifest changes with seed");
    CHECK(strstr(r1, "\"optimizer\":\"riemann-muon\"") != NULL,
          "run manifest records optimizer");
    return 0;
}

static double test_state_roundtrip(double c, double bn2_limit)
{
    const size_t rows = 4u, cols = 5u, n = rows * cols;
    WuBuNemoMuonCfg cfg;
    wubu_nemo_muon_cfg_default(&cfg);
    cfg.ns_steps = 5;
    cfg.ball_margin = 0.12;
    cfg.ball_closure_max = bn2_limit;

    WuBuNemoMuon a, b;
    if (wubu_nemo_muon_init(&a, &cfg, rows, cols) != 0) return 1.0;
    double X[20], grad[20];
    for (size_t i = 0; i < n; i++) X[i] = 0.01 * sin(0.2 * (double)(i + 1u));
    for (int s = 0; s < 6; s++) {
        for (size_t i = 0; i < n; i++) grad[i] = 0.3 * cos(0.1 * (double)(s + 1u) + (double)i);
        if (wubu_nemo_muon_step(&a, c, X, grad, 0.05, NULL) != 0) return 1.0;
    }

    const char *path = "/tmp/test_nemo_opt_state.wubu";
    remove(path);
    if (wubu_nemo_muon_state_save(path, &a, 777ULL, 0.05) != 0) return 1.0;
    uint64_t seed_out = 0;
    double lr_out = 0.0;
    int lrc = wubu_nemo_muon_state_load(path, &b, &cfg, &seed_out, &lr_out);
    if (lrc != 0) { fprintf(stderr, "diag: state load rc=%d\n", lrc); return 1.0; }

    double err = 0.0;
    if (b.steps != a.steps || seed_out != 777ULL || fabs(lr_out - 0.05) > 1e-15) {
        fprintf(stderr, "diag: meta steps=%llu/%llu seed=%llu lr=%.6g\n",
                (unsigned long long)b.steps, (unsigned long long)a.steps,
                (unsigned long long)seed_out, lr_out);
        err = 1.0;
    }
    if (memcmp(a.mom, b.mom, n * sizeof(double)) != 0) {
        fprintf(stderr, "diag: mom mismatch\n");
        err = 1.0;
    }
    if (memcmp(a.prev, b.prev, n * sizeof(double)) != 0) {
        fprintf(stderr, "diag: prev mismatch\n");
        err = 1.0;
    }

    double Xb[20];
    memcpy(Xb, X, sizeof(Xb));
    double max_diff = 0.0;
    for (int s = 0; s < 5; s++) {
        for (size_t i = 0; i < n; i++) grad[i] = 0.3 * cos(0.1 * (double)(s + 6) + (double)i);
        if (wubu_nemo_muon_step(&a, c, X, grad, 0.05, NULL) != 0) { err = 1.0; break; }
        if (wubu_nemo_muon_step(&b, c, Xb, grad, 0.05, NULL) != 0) { err = 1.0; break; }
        for (size_t i = 0; i < n; i++) {
            double dd = fabs(X[i] - Xb[i]);
            if (dd > max_diff) max_diff = dd;
        }
    }
    if (max_diff > 1e-12) {
        fprintf(stderr, "diag: continuation max_diff=%.3e\n", max_diff);
        err = 1.0;
    }

    /* Corrupt one payload byte: load must fail its checksum. */
    FILE *f = fopen(path, "r+b");
    if (f) {
        if (fseek(f, 0, SEEK_END) == 0) {
            long sz = ftell(f);
            if (sz > 32) {
                fseek(f, sz - 16, SEEK_SET);
                int ch = fgetc(f);
                if (ch != EOF) {
                    fseek(f, sz - 16, SEEK_SET);
                    fputc(ch ^ 0xFF, f);
                }
            }
        }
        fclose(f);
    }
    WuBuNemoMuon corrupt;
    memset(&corrupt, 0, sizeof(corrupt));
    uint64_t cs = 0;
    double cl = 0.0;
    int bad = wubu_nemo_muon_state_load(path, &corrupt, &cfg, &cs, &cl);
    if (bad == 0) {
        fprintf(stderr, "diag: corrupt state accepted\n");
        err = 1.0;
    }
    wubu_nemo_muon_destroy(&corrupt);

    remove(path);
    wubu_nemo_muon_destroy(&a);
    wubu_nemo_muon_destroy(&b);
    return err;
}

/* ------------------------------------------------------------------------ */
/* 6. Real-corpus compute-matched head-to-head training                      */
/* ------------------------------------------------------------------------ */

static uint8_t *read_corpus(size_t *out_len)
{
    static const char *paths[] = {
        "docs/NEMO_WUBU_SLERM_BLUEPRINT.md",
        "docs/NEMO_RIEMANN_OPT.md",
        "README.md",
        "WUBU_SPEC.md"
    };
    for (size_t p = 0; p < sizeof(paths) / sizeof(paths[0]); p++) {
        FILE *f = fopen(paths[p], "rb");
        if (!f) continue;
        if (fseek(f, 0, SEEK_END) != 0) { fclose(f); continue; }
        long sz = ftell(f);
        if (sz <= 0) { fclose(f); continue; }
        rewind(f);
        uint8_t *buf = (uint8_t *)malloc((size_t)sz);
        if (!buf) { fclose(f); continue; }
        size_t got = fread(buf, 1u, (size_t)sz, f);
        fclose(f);
        if (got == (size_t)sz) { *out_len = got; return buf; }
        free(buf);
    }
    return NULL;
}

/* Curvature is derived from the initial weights (tensor-driven, never
 * hardcoded) so the largest Muon block sits at a configured fraction of the
 * unit ball.  The shared helper lives in wubu_nemo_opt.c. */

typedef struct {
    double init_bpc;
    double final_bpc;
    double max_bn2;
    int skipped;
    uint64_t tokens;
    int rc;
} TrainRun;

static TrainRun run_optimizer(const uint8_t *train, size_t train_len,
                              const uint8_t *val, size_t val_len,
                              int steps, int mode, double curvature,
                              double lr_max, uint64_t seed)
{
    TrainRun tr;
    memset(&tr, 0, sizeof(tr));
    tr.rc = -1;

    WuBuConfig cfg = wubu_preset(WUBU_SCALE_TINY);
    cfg.n_layers = 1u;
    cfg.d_model = 32u;
    cfg.n_heads = 4u;
    cfg.d_ff = 64u;
    cfg.ctx_len = 16u;
    cfg.opt_type = (uint32_t)WUBU_OPT_ADAMW;

    WuBuModel m;
    if (wubu_init(&m, &cfg, seed) != 0) return tr;

    WuBuNemoTrainCfg tc;
    wubu_nemo_train_cfg_default(&tc);
    tc.steps = steps;
    tc.batch_size = 2;
    tc.eval_batches = 4;
    tc.seed = seed;
    tc.lr_max = lr_max;
    tc.lr_min = lr_max * 0.2;
    tc.weight_decay = 0.01;
    tc.grad_clip = 1.0;
    tc.adam_beta1 = 0.9;
    tc.adam_beta2 = 0.95;
    tc.adam_eps = 1e-8;
    tc.curvature = curvature;
    tc.mode = mode;
    wubu_nemo_muon_cfg_default(&tc.muon);
    tc.muon.ns_steps = 16;
    tc.muon.ball_margin = 0.12;
    tc.muon.ball_closure_max = 0.85;
    tc.muon.max_tangent_norm = 1.0;
    tc.muon.spectral_scale = 1.0;
    tc.muon.use_holo = 1;
    tc.muon.holo_winding_keep = 1.0;

    WuBuNemoTrainStats st;
    memset(&st, 0, sizeof(st));
    int rc = wubu_nemo_train_model(&m, train, train_len, val, val_len, &tc, &st);
    tr.init_bpc = st.init_bpc;
    tr.final_bpc = st.final_bpc;
    tr.max_bn2 = st.max_bn2;
    tr.skipped = st.skipped_steps;
    tr.tokens = st.tokens;
    tr.rc = rc;
    wubu_free(&m);
    return tr;
}

/* ------------------------------------------------------------------------ */
/* Gate JSON emission                                                         */
/* ------------------------------------------------------------------------ */

typedef struct {
    double fd_rel_err;
    double ortho_residual;
    double muon_init_bpc;
    double muon_final_bpc;
    double adam_init_bpc;
    double adam_final_bpc;
    double max_bn2;
    double state_err;
    int    muon_skipped;
    int    steps;
    uint64_t seed;
    int    planted_ok;
    int    manifest_ok;
    int    all_finite;
} GateMetrics;

static void emit_gate_json(const GateMetrics *gm)
{
    printf("NEMO_OPT_GATE_JSON {"
           "\"schema\":\"wubu.nemo_opt_gate/1\","
           "\"steps\":%d,"
           "\"seed\":%llu,"
           "\"fd_rel_err\":%.12g,"
           "\"ortho_residual\":%.12g,"
           "\"muon_init_bpc\":%.6f,"
           "\"muon_final_bpc\":%.6f,"
           "\"adam_init_bpc\":%.6f,"
           "\"adam_final_bpc\":%.6f,"
           "\"max_bn2\":%.6f,"
           "\"state_roundtrip_err\":%.6g,"
           "\"muon_skipped_steps\":%d,"
           "\"planted_fixtures_rejected\":%d,"
           "\"manifest_deterministic\":%d,"
           "\"finite\":%d}\n",
           gm->steps, (unsigned long long)gm->seed,
           gm->fd_rel_err, gm->ortho_residual,
           gm->muon_init_bpc, gm->muon_final_bpc,
           gm->adam_init_bpc, gm->adam_final_bpc,
           gm->max_bn2, gm->state_err, gm->muon_skipped,
           gm->planted_ok, gm->manifest_ok, gm->all_finite);
    fflush(stdout);
}

int main(int argc, char **argv)
{
    int steps = 24;
    uint64_t seed = 4242ULL;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--steps") == 0 && i + 1 < argc) steps = atoi(argv[++i]);
        else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc)
            seed = (uint64_t)strtoull(argv[++i], NULL, 10);
    }
    if (steps < 1) steps = 1;

    GateMetrics gm;
    memset(&gm, 0, sizeof(gm));
    gm.steps = steps;
    gm.seed = seed;

    /* 1. Finite-difference geometry check. */
    const double c_fd = 0.25;
    gm.fd_rel_err = fd_transport_retraction(c_fd, 6u);
    CHECK(gm.fd_rel_err < 1e-6, "FD transport/retraction rel_err < 1e-6");
    printf("[metric] fd_rel_err=%.6e\n", gm.fd_rel_err);

    /* 2. Newton-Schulz orthogonality. */
    gm.ortho_residual = test_newton_schulz(12u, 16);
    CHECK(gm.ortho_residual < 1e-3, "Newton-Schulz ||U^T U - I||_F < 1e-3");
    printf("[metric] newton_schulz_residual=%.6e\n", gm.ortho_residual);

    /* 3. Muon convergence + interior closure on a quadratic objective. */
    const double c_quad = 0.05;
    int mrc = test_muon_convergence(c_quad, 0.85);
    CHECK(mrc == 0, "Riemannian Muon converges with interior closure < 0.85");

    /* 4. Planted-failing fixtures. */
    int planted = (test_planted_failures(0.05) == 0);
    CHECK(planted, "NaN/Inf gradient + escaping retraction rejected loudly");
    gm.planted_ok = planted;

    /* 5. Automodel sharding + Run manifest determinism. */
    int manifest_ok = (test_automodel_and_manifest() == 0);
    CHECK(manifest_ok, "Automodel sharding + Run manifest deterministic");
    gm.manifest_ok = manifest_ok;

    /* 6. `.wubu` named-tensor state round-trip. */
    gm.state_err = test_state_roundtrip(0.05, 0.85);
    CHECK(gm.state_err == 0.0, "warm-start .wubu optimizer state round-trip bit-exact");

    /* 7. Real-corpus compute-matched Riemannian Muon vs Adam. */
    size_t corpus_len = 0;
    uint8_t *corpus = read_corpus(&corpus_len);
    CHECK(corpus != NULL && corpus_len > 2048u, "real corpus bytes loaded");
    TrainRun mu, ad;
    memset(&mu, 0, sizeof(mu));
    memset(&ad, 0, sizeof(ad));
    if (corpus && corpus_len > 2048u) {
        size_t split = (corpus_len * 8u) / 10u;
        const uint8_t *train = corpus;
        size_t train_len = split;
        const uint8_t *val = corpus + split;
        size_t val_len = corpus_len - split;

        /* Derive curvature from the initial weights so the ball is interior. */
        WuBuConfig dc = wubu_preset(WUBU_SCALE_TINY);
        dc.n_layers = 1u;
        dc.d_model = 32u;
        dc.n_heads = 4u;
        dc.d_ff = 64u;
        dc.ctx_len = 16u;
        WuBuModel probe;
        double curvature = 0.02;
        if (wubu_init(&probe, &dc, seed) == 0) {
            curvature = wubu_nemo_derive_curvature(&probe, 0.20);
            wubu_free(&probe);
        }
        if (!(curvature > 0.0)) curvature = 0.02;

        mu = run_optimizer(train, train_len, val, val_len, steps,
                           WUBU_NEMO_MODE_RIEMANN_MUON, curvature, 3e-2, seed);
        ad = run_optimizer(train, train_len, val, val_len, steps,
                           WUBU_NEMO_MODE_ADAM, curvature, 3e-2, seed);
        CHECK(mu.rc == 0, "Riemannian-Muon training driver completes");
        CHECK(ad.rc == 0, "Adam baseline training driver completes");
        CHECK(mu.tokens == ad.tokens && mu.tokens > 0u,
              "head-to-head is compute-matched (equal tokens)");
        CHECK(isfinite(mu.init_bpc) && isfinite(mu.final_bpc) &&
              isfinite(ad.init_bpc) && isfinite(ad.final_bpc),
              "all BPC values finite");
        CHECK(mu.final_bpc < mu.init_bpc, "Riemannian-Muon reduces BPC");
        CHECK(ad.final_bpc < ad.init_bpc, "Adam baseline reduces BPC");
        CHECK(mu.max_bn2 < 0.85, "Riemannian-Muon interior closure max_bn2 < 0.85");
        CHECK(mu.skipped == 0, "Riemannian-Muon rejects no legitimate steps");
        printf("[metric] muon_bpc=%.6f->%.6f adam_bpc=%.6f->%.6f max_bn2=%.6f tokens=%llu\n",
               mu.init_bpc, mu.final_bpc, ad.init_bpc, ad.final_bpc,
               mu.max_bn2, (unsigned long long)mu.tokens);
    }
    free(corpus);

    gm.muon_init_bpc = mu.init_bpc;
    gm.muon_final_bpc = mu.final_bpc;
    gm.adam_init_bpc = ad.init_bpc;
    gm.adam_final_bpc = ad.final_bpc;
    gm.max_bn2 = mu.max_bn2;
    gm.muon_skipped = mu.skipped;

    gm.all_finite = isfinite(gm.fd_rel_err) && isfinite(gm.ortho_residual) &&
                    isfinite(gm.muon_init_bpc) && isfinite(gm.muon_final_bpc) &&
                    isfinite(gm.adam_init_bpc) && isfinite(gm.adam_final_bpc) &&
                    isfinite(gm.max_bn2) && isfinite(gm.state_err);
    CHECK(gm.all_finite, "all gate metrics finite");

    printf("[summary] pass=%d fail=%d total=%d\n", g_pass, g_fail, g_pass + g_fail);
    emit_gate_json(&gm);
    return (g_fail == 0) ? 0 : 1;
}
