/*
 * test_mother_seed_live_geodesic.c -- Strict regression checks for the
 * curvature-c Poincare geodesic interpolation used by
 * wubu_mother_seed_graft_ball_rows and for the matched-budget warm-start
 * control invariant in wubu_mother_seed_live_run.
 *
 * The geodesic interpolant must satisfy d(s, gamma(a)) = a * d(s, t)
 * (equidistant midpoint and exact triangle equality). The previous
 * origin/tangent blend exp_0((1-a)log_0(s)+a log_0(t)) fails that property
 * for non-collinear points; this test is designed to catch that regression.
 */
#include "wubu_model.h"
#include "wubu_plato_absorb.h"
#include "wubu_mother_seed_live.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static int g_pass = 0;
static int g_fail = 0;
static double g_d_st = 0.0;
static double g_d_mid_geodesic = 0.0;
static double g_d_mid_origin_tangent = 0.0;

#define CHECK(cond, fmt, ...) do { \
    if (cond) { g_pass++; } \
    else { \
        g_fail++; \
        fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
    } \
} while (0)

static void fill_corpus(uint8_t *buf, size_t len, uint64_t seed)
{
    static const char *const words[] = {
        "wubu", "ball", "curve", "tangent", "loop", "plato", "key", "graft",
        "student", "teacher", "shard", "manifold", "geodesic", "token", "stream"
    };
    uint64_t rng = seed ? seed : 1ull;
    size_t pos = 0u;
    while (pos < len) {
        rng += UINT64_C(0x9E3779B97F4A7C15);
        uint64_t z = rng;
        z = (z ^ (z >> 30)) * UINT64_C(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)) * UINT64_C(0x94D049BB133111EB);
        z ^= (z >> 31);
        const char *w = words[(size_t)(z % (sizeof(words) / sizeof(words[0])))];
        size_t wl = strlen(w);
        for (size_t i = 0u; i < wl && pos < len; i++) buf[pos++] = (uint8_t)w[i];
        if (pos < len) buf[pos++] = ((z >> 11) % 5u == 0u) ? (uint8_t)'\n' : (uint8_t)' ';
    }
}

static int write_corpus(const char *path, size_t len, uint64_t seed)
{
    uint8_t *buf = (uint8_t *)malloc(len);
    if (!buf) return -1;
    fill_corpus(buf, len, seed);
    FILE *fp = fopen(path, "wb");
    if (!fp) { free(buf); return -1; }
    size_t n = fwrite(buf, 1u, len, fp);
    fclose(fp);
    free(buf);
    return (n == len) ? 0 : -1;
}

static double vec_norm(const double *x, uint32_t dim)
{
    double s = 0.0;
    for (uint32_t j = 0u; j < dim; j++) s += x[j] * x[j];
    return sqrt(s);
}

static void test_geodesic_interpolation(void)
{
    printf("[1] geodesic interpolation: endpoints, midpoint, triangle equality\n");
    WuBuConfig scfg = wubu_preset(WUBU_SCALE_TINY);
    WuBuModel m;
    CHECK(wubu_init(&m, &scfg, 13u) == 0, "init geodesic target model");
    const uint32_t D = scfg.d_model;
    const double c = 1.0;
    const double rmax = 0.85;
    const double eps = 1e-12;

    double *s = (double *)calloc(D, sizeof(double));
    double *t = (double *)calloc(D, sizeof(double));
    double *out = (double *)calloc(D, sizeof(double));
    double *old_mid = (double *)calloc(D, sizeof(double));
    double *v_s = (double *)calloc(D, sizeof(double));
    double *v_t = (double *)calloc(D, sizeof(double));
    double *blend = (double *)calloc(D, sizeof(double));
    float *src = (float *)calloc(D, sizeof(float));
    if (!s || !t || !out || !old_mid || !v_s || !v_t || !blend || !src) {
        CHECK(0, "alloc geodesic buffers");
        goto done;
    }

    /* Non-collinear points (not on a common ray through the origin). */
    s[0] = 0.45; s[1] = 0.10; s[2] = -0.05;
    t[0] = -0.12; t[1] = 0.52; t[2] = 0.15;
    for (uint32_t j = 0u; j < D; j++) src[j] = (float)t[j];
    CHECK(vec_norm(s, D) > 0.3 && vec_norm(t, D) > 0.3, "fixture norms interior");

    float *emb = m.params + m.off_emb;
    WuBuMotherSeedLiveCfg cfg;
    wubu_mother_seed_live_default_cfg(&cfg);
    cfg.curvature = c;
    cfg.max_norm_ratio = rmax;
    cfg.eps = eps;
    cfg.bn2_max = 0.85;

    double d_st = wubu_absorb_dist(s, t, D, c, eps);
    g_d_st = d_st;
    CHECK(d_st > 0.3 && isfinite(d_st), "d(s,t) = %.6f finite", d_st);

    /* alpha = 0 must reproduce the (clamped) destination row s. */
    for (uint32_t j = 0u; j < D; j++) emb[j] = (float)s[j];
    cfg.graft_alpha = 0.0;
    double bn2 = 0.0;
    CHECK(wubu_mother_seed_graft_ball_rows(&m, src, 1u, D, 0u, &cfg, &bn2) == 0,
          "alpha=0 graft succeeds");
    CHECK(bn2 < cfg.bn2_max, "alpha=0 interior %.6f", bn2);
    double max_err = 0.0;
    for (uint32_t j = 0u; j < D; j++) {
        double d = fabs((double)emb[j] - s[j]);
        if (d > max_err) max_err = d;
    }
    CHECK(max_err < 1e-6, "alpha=0 endpoint reproduces s (err %.3e)", max_err);

    /* alpha = 1 must reproduce the (clamped) source row t. */
    for (uint32_t j = 0u; j < D; j++) emb[j] = (float)s[j];
    cfg.graft_alpha = 1.0;
    CHECK(wubu_mother_seed_graft_ball_rows(&m, src, 1u, D, 0u, &cfg, &bn2) == 0,
          "alpha=1 graft succeeds");
    CHECK(bn2 < cfg.bn2_max, "alpha=1 interior %.6f", bn2);
    max_err = 0.0;
    for (uint32_t j = 0u; j < D; j++) {
        double d = fabs((double)emb[j] - t[j]);
        if (d > max_err) max_err = d;
    }
    CHECK(max_err < 1e-6, "alpha=1 endpoint reproduces t (err %.3e)", max_err);

    /* Midpoint must be equidistant and lie on the geodesic (triangle equality). */
    for (uint32_t j = 0u; j < D; j++) emb[j] = (float)s[j];
    cfg.graft_alpha = 0.5;
    CHECK(wubu_mother_seed_graft_ball_rows(&m, src, 1u, D, 0u, &cfg, &bn2) == 0,
          "alpha=0.5 graft succeeds");
    for (uint32_t j = 0u; j < D; j++) out[j] = (double)emb[j];
    double d_sm = wubu_absorb_dist(s, out, D, c, eps);
    double d_mt = wubu_absorb_dist(out, t, D, c, eps);
    g_d_mid_geodesic = d_sm;
    CHECK(fabs(d_sm - 0.5 * d_st) < 1e-5,
          "d(s,mid)=%.6f == 0.5*d(s,t)=%.6f", d_sm, 0.5 * d_st);
    CHECK(fabs(d_mt - 0.5 * d_st) < 1e-5,
          "d(mid,t)=%.6f == 0.5*d(s,t)=%.6f", d_mt, 0.5 * d_st);
    CHECK(fabs((d_sm + d_mt) - d_st) < 1e-5,
          "triangle equality (%.6f + %.6f == %.6f)", d_sm, d_mt, d_st);
    CHECK(bn2 > 0.0 && bn2 < cfg.bn2_max, "midpoint interior %.6f", bn2);

    /* Intermediate alphas must follow the geodesic parameter. */
    const double alphas[2] = { 0.25, 0.75 };
    for (size_t a = 0u; a < 2u; a++) {
        for (uint32_t j = 0u; j < D; j++) emb[j] = (float)s[j];
        cfg.graft_alpha = alphas[a];
        CHECK(wubu_mother_seed_graft_ball_rows(&m, src, 1u, D, 0u, &cfg, &bn2) == 0,
              "alpha=%.2f graft succeeds", alphas[a]);
        for (uint32_t j = 0u; j < D; j++) out[j] = (double)emb[j];
        double d_sa = wubu_absorb_dist(s, out, D, c, eps);
        CHECK(fabs(d_sa - alphas[a] * d_st) < 1e-5,
              "d(s,gamma(%.2f))=%.6f (expected %.6f)",
              alphas[a], d_sa, alphas[a] * d_st);
    }

    /* The old origin-tangent blend is not geodesic: prove this test catches it. */
    CHECK(wubu_absorb_log0(s, D, c, eps, v_s) == 0, "log0(s)");
    CHECK(wubu_absorb_log0(t, D, c, eps, v_t) == 0, "log0(t)");
    for (uint32_t j = 0u; j < D; j++) blend[j] = 0.5 * v_s[j] + 0.5 * v_t[j];
    CHECK(wubu_absorb_exp0(blend, D, c, rmax, eps, old_mid) == 0, "old exp0 blend");
    double d_old = wubu_absorb_dist(s, old_mid, D, c, eps);
    g_d_mid_origin_tangent = d_old;
    CHECK(fabs(d_old - 0.5 * d_st) > 1e-4,
          "origin-tangent blend is not geodesic (d=%.6f vs %.6f)",
          d_old, 0.5 * d_st);

    /* Narrower source rows are isometrically lifted into the D-ball. */
    const uint32_t srcdim = D / 2u;
    float *narrow = (float *)calloc(srcdim, sizeof(float));
    if (narrow) {
        for (uint32_t j = 0u; j < srcdim; j++) narrow[j] = (float)t[j];
        for (uint32_t j = 0u; j < D; j++) emb[j] = (float)s[j];
        double *t_lift = (double *)calloc(D, sizeof(double));
        if (t_lift) {
            for (uint32_t j = 0u; j < srcdim; j++) t_lift[j] = t[j];
            double d_lift = wubu_absorb_dist(s, t_lift, D, c, eps);
            cfg.graft_alpha = 0.5;
            CHECK(wubu_mother_seed_graft_ball_rows(&m, narrow, 1u, srcdim, 0u,
                                                   &cfg, &bn2) == 0,
                  "narrow-source lift succeeds");
            for (uint32_t j = 0u; j < D; j++) out[j] = (double)emb[j];
            double d_lm = wubu_absorb_dist(s, out, D, c, eps);
            CHECK(fabs(d_lm - 0.5 * d_lift) < 1e-5,
                  "lifted geodesic midpoint %.6f == %.6f", d_lm, 0.5 * d_lift);
            free(t_lift);
        }
        free(narrow);
    }

    /* Invalid alpha and out-of-range destination fail closed. */
    cfg.graft_alpha = 1.5;
    CHECK(wubu_mother_seed_graft_ball_rows(&m, src, 1u, D, 0u, &cfg, NULL) == -1,
          "alpha>1 rejected");
    cfg.graft_alpha = 0.5;
    CHECK(wubu_mother_seed_graft_ball_rows(&m, src, 1u, D,
                                           (uint64_t)scfg.vocab_size, &cfg,
                                           NULL) == -1,
          "out-of-range row rejected");

done:
    free(s); free(t); free(out); free(old_mid); free(v_s); free(v_t);
    free(blend); free(src);
    wubu_free(&m);
}

static void test_warm_start_matched_control(const char *tmpdir)
{
    printf("[2] warm-started student and matched-budget control start identically\n");
    char train_path[512], val_path[512], warm_path[512], out_path[512];
    snprintf(train_path, sizeof(train_path), "%s/wubu_geo_train_%ld.txt",
             tmpdir, (long)getpid());
    snprintf(val_path, sizeof(val_path), "%s/wubu_geo_val_%ld.txt",
             tmpdir, (long)getpid());
    snprintf(warm_path, sizeof(warm_path), "%s/wubu_geo_warm_%ld.wubu",
             tmpdir, (long)getpid());
    snprintf(out_path, sizeof(out_path), "%s/wubu_geo_out_%ld.wubu",
             tmpdir, (long)getpid());
    CHECK(write_corpus(train_path, 4096u, 0x2468u) == 0, "write warm train corpus");
    CHECK(write_corpus(val_path, 1024u, 0x1357u) == 0, "write warm val corpus");

    uint8_t *tr = (uint8_t *)malloc(4096u);
    uint8_t *va = (uint8_t *)malloc(1024u);
    if (!tr || !va) {
        CHECK(0, "alloc corpora");
        free(tr); free(va);
        return;
    }
    FILE *f = fopen(train_path, "rb");
    if (f) { (void)fread(tr, 1u, 4096u, f); fclose(f); }
    f = fopen(val_path, "rb");
    if (f) { (void)fread(va, 1u, 1024u, f); fclose(f); }

    WuBuConfig scfg = wubu_preset(WUBU_SCALE_TINY);
    WuBuModel base;
    CHECK(wubu_init(&base, &scfg, 5u) == 0, "init base model");
    WuBuTrainConfig tc;
    memset(&tc, 0, sizeof(tc));
    tc.steps = 24;
    tc.batch_size = 4;
    tc.num_workers = 1;
    tc.lr_max = 0.01;
    tc.lr_min = 0.001;
    tc.warmup_steps = 3;
    tc.weight_decay = 0.01;
    tc.grad_clip = 1.0;
    tc.eval_every = 24;
    tc.eval_batches = 4;
    tc.seed = 5u;
    tc.lr_schedule = (WuBuLrSchedule)scfg.lr_schedule;
    tc.warmup_frac = (double)scfg.warmup_frac;
    tc.decay_frac = (double)scfg.decay_frac;
    tc.min_lr_ratio = (double)scfg.min_lr_ratio;
    tc.opt_type = (WuBuOptType)scfg.opt_type;
    tc.muon_lr = (double)scfg.muon_lr;
    tc.muon_beta = (double)scfg.muon_beta;
    tc.ns_steps = (int)scfg.ns_steps;
    tc.ns_a = (double)scfg.ns_a;
    tc.ns_b = (double)scfg.ns_b;
    tc.ns_c = (double)scfg.ns_c;
    WuBuTrainStats st;
    memset(&st, 0, sizeof(st));
    CHECK(wubu_train(&base, tr, 4096u, va, 1024u, &tc, &st) == 0, "warm train");
    CHECK(wubu_save(&base, warm_path, false) == 0, "save warm checkpoint");
    wubu_free(&base);
    free(tr);
    free(va);

    /* No shard and no pool rows: the only difference between control and
     * student can come from a mis-matched starting point. */
    WuBuMotherSeedLiveCfg cfg;
    wubu_mother_seed_live_default_cfg(&cfg);
    cfg.train_path = train_path;
    cfg.val_path = val_path;
    cfg.warm_start_path = warm_path;
    cfg.save_path = out_path;
    cfg.steps = 3u;
    cfg.batch_size = 4u;
    cfg.seed = 12u;
    cfg.min_bpc_drop = 0.0;
    cfg.bn2_max = 0.85;

    WuBuMotherSeedLiveReport rep;
    memset(&rep, 0, sizeof(rep));
    int rc = wubu_mother_seed_live_run(&cfg, &rep);
    CHECK(rc == 0, "warm-start run passes gates (rc=%d)", rc);
    CHECK(fabs(rep.control_bpc - rep.grafted_bpc) < 1e-9,
          "control/grafted start matched (%.6f vs %.6f)",
          rep.control_bpc, rep.grafted_bpc);
    CHECK(fabs(rep.bpc_drop) < 1e-9, "no-graft BPC drop is zero (%.6f)",
          rep.bpc_drop);

    remove(train_path);
    remove(val_path);
    remove(warm_path);
    remove(out_path);
}

int main(void)
{
    char tmpdir[256];
    snprintf(tmpdir, sizeof(tmpdir), "/tmp/wubu_geo_test_%ld", (long)getpid());
    if (mkdir(tmpdir, 0700) != 0) snprintf(tmpdir, sizeof(tmpdir), "/tmp");

    test_geodesic_interpolation();
    test_warm_start_matched_control(tmpdir);

    printf("MOTHER_SEED_GEODESIC_JSON {"
           "\"schema\":\"wubu.mother_seed_live_geodesic/1\","
           "\"d_st\":%.9f,"
           "\"geodesic_midpoint_dist\":%.9f,"
           "\"origin_tangent_midpoint_dist\":%.9f,"
           "\"checks_passed\":%d,"
           "\"checks_failed\":%d}\n",
           g_d_st, g_d_mid_geodesic, g_d_mid_origin_tangent,
           g_pass, g_fail);

    printf("\n=== Mother-Seed Geodesic Test Summary: %d passed, %d failed ===\n",
           g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
