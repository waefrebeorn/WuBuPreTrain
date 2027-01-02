/*
 * test_riem_embed_adam.c -- Deterministic checks for full-vector Riemannian
 * AdamW on embedding/readout rows and its checkpoint round-trip.
 * Pure C11; builds with -O2 -Wall -Wextra -Werror.
 */
#include "wubu_riemann_opt.h"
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

static double vnorm2(const double *x, size_t d)
{
    double s = 0.0;
    for (size_t i = 0; i < d; i++) s += x[i] * x[i];
    return s;
}

static void make_row(double *x, size_t d, double scale, int seed)
{
    for (size_t i = 0; i < d; i++) {
        double t = (double)((int)(i % 7u) + 1) / 7.0;
        x[i] = scale * t * ((seed & 1) ? 1.0 : -1.0) * (double)(1 + (int)(i % 3u)) / 4.0;
    }
}

/* Independent closed-form Poincare ball (B_c^d) reference formulas, written
 * straight from the analytic definitions so the oracle never calls the
 * implementation it is checking. */
static double ref_dot(const double *a, const double *b, size_t d)
{
    double s = 0.0;
    for (size_t i = 0; i < d; i++) s += a[i] * b[i];
    return s;
}

static double ref_conformal(double c, const double *x, size_t d)
{
    return 2.0 / (1.0 - c * ref_dot(x, x, d));
}

static void ref_mobius_add(double c, const double *u, const double *v,
                           double *out, size_t d)
{
    double uu = ref_dot(u, u, d), vv = ref_dot(v, v, d), uv = ref_dot(u, v, d);
    double A = 1.0 + 2.0 * c * uv + c * vv;
    double B = 1.0 - c * uu;
    double D = 1.0 + 2.0 * c * uv + c * c * uu * vv;
    for (size_t i = 0; i < d; i++) out[i] = (A * u[i] + B * v[i]) / D;
}

static void ref_exp_map(double c, const double *x, const double *v,
                        double *out, size_t d)
{
    double lam = ref_conformal(c, x, d);
    double nv = sqrt(ref_dot(v, v, d));
    if (nv < 1e-15) {
        memcpy(out, x, d * sizeof(double));
        return;
    }
    double sc = sqrt(c);
    double coeff = tanh(0.5 * sc * lam * nv) / (sc * nv);
    double w[64];
    for (size_t i = 0; i < d; i++) w[i] = coeff * v[i];
    ref_mobius_add(c, x, w, out, d);
}

/* Closed-form geodesic decay: x <- exp_0(keep * log_0(x)) with
 * log_0(x) = atanh(sqrt(c)||x||)/(sqrt(c)||x||) * x and
 * exp_0(v) = tanh(sqrt(c)||v||)/(sqrt(c)||v||) * v. */
static void ref_geodesic_decay(double c, double *x, size_t d, double lr, double wd)
{
    double keep = 1.0 - lr * wd;
    if (!(keep > 0.0)) keep = 0.0;
    double sc = sqrt(c);
    double nx = sqrt(ref_dot(x, x, d));
    if (nx < 1e-15) return;
    double lf = atanh(sc * nx) / (sc * nx);
    double y[64], w[64];
    for (size_t i = 0; i < d; i++) y[i] = lf * x[i] * keep;
    double ny = sqrt(ref_dot(y, y, d));
    if (ny < 1e-15) {
        for (size_t i = 0; i < d; i++) x[i] = 0.0;
        return;
    }
    double ef = tanh(sc * ny) / (sc * ny);
    for (size_t i = 0; i < d; i++) w[i] = ef * y[i];
    memcpy(x, w, d * sizeof(double));
}

static void test_rows_step_matches_geometry(void)
{
    const double c = 0.5;
    const size_t dim = 8u, n_rows = 2u;
    float *rows = (float *)calloc(n_rows * dim, sizeof(float));
    float *mm = (float *)calloc(n_rows * dim, sizeof(float));
    float *vv = (float *)calloc(n_rows * dim, sizeof(float));
    double *g = (double *)calloc(n_rows * dim, sizeof(double));
    double *xorig = (double *)calloc(n_rows * dim, sizeof(double));
    double *x0 = (double *)calloc(dim, sizeof(double));
    double *gr = (double *)calloc(dim, sizeof(double));
    double *step = (double *)calloc(dim, sizeof(double));
    double *xnew = (double *)calloc(dim, sizeof(double));
    double *m0 = (double *)calloc(dim, sizeof(double));
    double *v0 = (double *)calloc(dim, sizeof(double));
    for (size_t r = 0; r < n_rows; r++) {
        make_row(x0, dim, 0.2, (int)r);
        for (size_t i = 0; i < dim; i++) {
            rows[r * dim + i] = (float)x0[i];
            xorig[r * dim + i] = x0[i];
            g[r * dim + i] = 0.05 * (double)((int)(i % 5u) - 2) + 0.01 * (double)(r + 1);
        }
    }
    WuBuRiemAdamWRowsCfg cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.beta1 = 0.9; cfg.beta2 = 0.999; cfg.eps = 1e-8;
    cfg.weight_decay = 0.0; cfg.max_tangent_norm = 0.0; cfg.ball_margin = 1e-6;
    const double lr = 0.01;
    const double inv_bc1 = 1.0 / (1.0 - cfg.beta1);
    const double inv_bc2 = 1.0 / (1.0 - cfg.beta2);
    int rc = wubu_riem_adamw_rows_step(c, rows, mm, vv, g, n_rows, dim, lr,
                                       inv_bc1, inv_bc2, 1.0, &cfg);
    CHECK(rc == 0, "rows step returns 0");

    for (size_t r = 0; r < n_rows; r++) {
        for (size_t i = 0; i < dim; i++) x0[i] = xorig[r * dim + i];
        double lam = ref_conformal(c, x0, dim);
        double inv_lam2 = 1.0 / (lam * lam);
        for (size_t i = 0; i < dim; i++) {
            gr[i] = g[r * dim + i] * inv_lam2;
            m0[i] = (1.0 - cfg.beta1) * gr[i];
            v0[i] = (1.0 - cfg.beta2) * gr[i] * gr[i];
            step[i] = -lr * (m0[i] * inv_bc1) / (sqrt(v0[i] * inv_bc2) + cfg.eps);
        }
        ref_exp_map(c, x0, step, xnew, dim);
        double max_err = 0.0;
        for (size_t i = 0; i < dim; i++) {
            double e = fabs((double)rows[r * dim + i] - xnew[i]);
            if (e > max_err) max_err = e;
        }
        CHECK(max_err < 2e-5, "row update matches tangent gradient + exp retraction");
        /* Parallel transport preserves the Riemannian tangent norm of m. */
        double m0_e = sqrt(vnorm2(m0, dim));
        double m1_e = 0.0;
        for (size_t i = 0; i < dim; i++) {
            double mv = (double)mm[r * dim + i];
            m1_e += mv * mv;
        }
        m1_e = sqrt(m1_e);
        double lam0 = ref_conformal(c, x0, dim);
        double lam1 = ref_conformal(c, xnew, dim);
        double lhs = lam0 * m0_e;
        double rhs = lam1 * m1_e;
        double rel = fabs(lhs - rhs) / (lhs > 1e-12 ? lhs : 1e-12);
        CHECK(rel < 1e-3, "parallel transport preserves tangent moment norm");
    }
    free(rows); free(mm); free(vv); free(g);
    free(xorig); free(x0); free(gr); free(step); free(xnew); free(m0); free(v0);
}

static void test_rows_step_decoupled_decay(void)
{
    const double c = 0.5;
    const size_t dim = 6u;
    float *rows = (float *)calloc(dim, sizeof(float));
    float *mm = (float *)calloc(dim, sizeof(float));
    float *vv = (float *)calloc(dim, sizeof(float));
    double *g = (double *)calloc(dim, sizeof(double));
    double *ref = (double *)calloc(dim, sizeof(double));
    make_row(ref, dim, 0.4, 1);
    double before_n2 = vnorm2(ref, dim);
    for (size_t i = 0; i < dim; i++) rows[i] = (float)ref[i];
    WuBuRiemAdamWRowsCfg cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.beta1 = 0.0; cfg.beta2 = 0.0; cfg.eps = 1e-8;
    cfg.weight_decay = 0.1; cfg.ball_margin = 1e-6;
    int rc = wubu_riem_adamw_rows_step(c, rows, mm, vv, g, 1u, dim, 0.1,
                                       1.0, 1.0, 1.0, &cfg);
    CHECK(rc == 0, "decay step returns 0");
    ref_geodesic_decay(c, ref, dim, 0.1, 0.1);
    double max_err = 0.0;
    for (size_t i = 0; i < dim; i++) {
        double e = fabs((double)rows[i] - ref[i]);
        if (e > max_err) max_err = e;
    }
    CHECK(max_err < 2e-6, "decoupled geodesic decay matches reference");
    CHECK(vnorm2(ref, dim) < before_n2, "decay shrinks the ball point");
    free(rows); free(mm); free(vv); free(g); free(ref);
}

static void test_rows_step_ball_guard(void)
{
    const double c = 0.5;
    const size_t dim = 16u, n_rows = 4u;
    float *rows = (float *)calloc(n_rows * dim, sizeof(float));
    float *mm = (float *)calloc(n_rows * dim, sizeof(float));
    float *vv = (float *)calloc(n_rows * dim, sizeof(float));
    double *g = (double *)calloc(n_rows * dim, sizeof(double));
    for (size_t r = 0; r < n_rows; r++)
        for (size_t i = 0; i < dim; i++)
            rows[r * dim + i] = (float)(0.3 * ((int)(i % 3u) - 1));
    WuBuRiemAdamWRowsCfg cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.beta1 = 0.9; cfg.beta2 = 0.999; cfg.eps = 1e-8;
    cfg.weight_decay = 0.01; cfg.max_tangent_norm = 1.0; cfg.ball_margin = 1e-6;
    int ok = 1;
    double max_bn2 = 0.0;
    for (int s = 0; s < 200; s++) {
        for (size_t k = 0; k < n_rows * dim; k++)
            g[k] = 50.0 * sin(0.3 * (double)(s + 1) + 0.7 * (double)k);
        double inv_bc1 = 1.0 / (1.0 - pow(cfg.beta1, (double)(s + 1)));
        double inv_bc2 = 1.0 / (1.0 - pow(cfg.beta2, (double)(s + 1)));
        int rc = wubu_riem_adamw_rows_step(c, rows, mm, vv, g, n_rows, dim,
                                           0.05, inv_bc1, inv_bc2, 1.0, &cfg);
        if (rc != 0) { ok = 0; break; }
        for (size_t r = 0; r < n_rows; r++) {
            double n2 = 0.0;
            for (size_t i = 0; i < dim; i++) {
                double xv = (double)rows[r * dim + i];
                if (!isfinite(xv)) ok = 0;
                n2 += xv * xv;
            }
            if (c * n2 > max_bn2) max_bn2 = c * n2;
            if (!(c * n2 < 1.0)) ok = 0;
        }
    }
    CHECK(ok, "all rows finite and inside the ball");
    CHECK(max_bn2 < 0.999999, "max_bn2 stays strictly inside the ball under huge gradients");
    printf("[metric] riem_embed_adam_max_bn2=%.6f\n", max_bn2);
    free(rows); free(mm); free(vv); free(g);
}

static void test_model_flag_and_checkpoint_round_trip(void)
{
    WuBuConfig preset = wubu_preset(WUBU_SCALE_TINY);
    CHECK(preset.riem_embed_adam == 1u,
          "riem_embed_adam is on by default (ALL DESIGNS ON)");

    WuBuConfig cfg = preset;
    cfg.ctx_len = 16u;
    cfg.tie_embeddings = 0u;
    cfg.riem_embed_adam = 1u;
    WuBuModel m;
    CHECK(wubu_init(&m, &cfg, 1234u) == 0, "model init with riem_embed_adam");
    const char *corpus = "wubu ball hyperbolic manifold tangent curvature optimization. ";
    uint8_t data[256];
    size_t clen = strlen(corpus);
    for (size_t i = 0; i < sizeof(data); i++) data[i] = (uint8_t)corpus[i % clen];
    double loss_before = wubu_seq_forward_backward(&m, data, 32u, NULL, NULL);

    WuBuTrainConfig tc;
    memset(&tc, 0, sizeof(tc));
    tc.steps = 8; tc.batch_size = 4; tc.num_workers = 1;
    tc.lr_max = 1e-3; tc.lr_min = 1e-4; tc.weight_decay = 0.01;
    tc.grad_clip = 1.0; tc.eval_every = 100; tc.eval_batches = 4;
    tc.seed = 42ULL; tc.opt_type = WUBU_OPT_ADAMW;
    tc.lr_schedule = WUBU_LR_COSINE;
    WuBuTrainStats st;
    CHECK(wubu_train(&m, data, sizeof(data), data, sizeof(data), &tc, &st) == 0,
          "riem_embed_adam training completes");
    CHECK(isfinite(st.final_train_loss) && st.final_train_loss < loss_before,
          "riem_embed_adam reduces loss");
    CHECK(st.max_ball_norm2 < 0.80, "riem_embed_adam max_bn2 < 0.80");
    /* Embedding rows that received gradients must be inside the configured ball. */
    double c_emb = (double)cfg.c_min_base;
    double max_bn2 = 0.0;
    for (uint32_t v = 0; v < cfg.vocab_size; v++) {
        double n2 = 0.0;
        for (uint32_t d = 0; d < cfg.d_model; d++) {
            double xv = (double)m.params[m.off_emb + (size_t)v * cfg.d_model + d];
            n2 += xv * xv;
        }
        if (c_emb * n2 > max_bn2) max_bn2 = c_emb * n2;
    }
    CHECK(max_bn2 < 1.0, "embedding rows stay inside the ball");
    printf("[metric] riem_embed_adam_train_loss=%.6f->%.6f max_bn2=%.6f\n",
           loss_before, st.final_train_loss, st.max_ball_norm2);

    const char *path = "/tmp/test_riem_embed_adam_state.wubu";
    CHECK(wubu_save(&m, path, true) == 0, "save with optimizer state");
    WuBuModel loaded;
    CHECK(wubu_load(&loaded, path) == 0, "load with optimizer state");
    CHECK(loaded.cfg.riem_embed_adam == 1u, "riem_embed_adam flag round-trips");
    size_t emb_len = (size_t)m.cfg.vocab_size * (size_t)m.cfg.d_model;
    CHECK(memcmp(m.params + m.off_emb, loaded.params + loaded.off_emb,
                 emb_len * sizeof(float)) == 0,
          "embedding params round-trip bit-exactly");
    CHECK(memcmp(m.opt_m + m.off_emb, loaded.opt_m + loaded.off_emb,
                 emb_len * sizeof(float)) == 0,
          "embedding first moment round-trips bit-exactly");
    CHECK(memcmp(m.opt_v + m.off_emb, loaded.opt_v + loaded.off_emb,
                 emb_len * sizeof(float)) == 0,
          "embedding second moment round-trips bit-exactly");
    CHECK(memcmp(m.params + m.off_lm_w, loaded.params + loaded.off_lm_w,
                 emb_len * sizeof(float)) == 0,
          "readout params round-trip bit-exactly");
    CHECK(memcmp(m.opt_m + m.off_lm_w, loaded.opt_m + loaded.off_lm_w,
                 emb_len * sizeof(float)) == 0,
          "readout first moment round-trips bit-exactly");
    CHECK(memcmp(m.opt_v + m.off_lm_w, loaded.opt_v + loaded.off_lm_w,
                 emb_len * sizeof(float)) == 0,
          "readout second moment round-trips bit-exactly");

    /* Deterministic continuation: one identical manual update on both copies. */
    double *grad = (double *)calloc(m.n_params, sizeof(double));
    WuBuAdamWConfig ac = wubu_adamw_config_default();
    ac.weight_decay = 0.01;
    double bn_a = 0.0, bn_b = 0.0;
    double la = wubu_seq_forward_backward(&m, data, 32u, grad, &bn_a);
    m.step++;
    wubu_model_adamw_update(&m, grad, 1e-3, 1.0, &ac, false, false, 1.0, 1.0, false);
    memset(grad, 0, m.n_params * sizeof(double));
    double lb = wubu_seq_forward_backward(&loaded, data, 32u, grad, &bn_b);
    loaded.step++;
    wubu_model_adamw_update(&loaded, grad, 1e-3, 1.0, &ac, false, false, 1.0, 1.0, false);
    (void)la; (void)lb;
    CHECK(memcmp(m.params, loaded.params, m.n_params * sizeof(float)) == 0,
          "post-reload update matches uninterrupted params bit-exactly");
    CHECK(memcmp(m.opt_m, loaded.opt_m, m.n_params * sizeof(float)) == 0 &&
          memcmp(m.opt_v, loaded.opt_v, m.n_params * sizeof(float)) == 0,
          "post-reload update matches uninterrupted moments bit-exactly");
    free(grad);
    remove(path);
    wubu_free(&m);
    wubu_free(&loaded);
}

static void test_bigram_emb_and_muon_io_clip(void)
{
    WuBuConfig cfg = wubu_preset(WUBU_SCALE_TINY);
    cfg.ctx_len = 16u;
    cfg.tie_embeddings = 0u;
    cfg.bigram_emb = 1u;
    cfg.riem_embed_adam = 1u;
    WuBuModel m;
    CHECK(wubu_init(&m, &cfg, 4321u) == 0, "init with riem_embed_adam + bigram_emb");
    CHECK(m.off_bigram_emb != SIZE_MAX, "bigram table present in layout");

    if (!m.opt_m) m.opt_m = (float *)calloc(m.n_params, sizeof(float));
    if (!m.opt_v) m.opt_v = (float *)calloc(m.n_params, sizeof(float));
    double *grad = (double *)calloc(m.n_params, sizeof(double));
    CHECK(m.opt_m && m.opt_v && grad, "optimizer state and grad allocated");
    if (!m.opt_m || !m.opt_v || !grad) { free(grad); wubu_free(&m); return; }

    const char *corpus = "wubu bigram embedding tangent manifold curvature update. ";
    uint8_t data[128];
    size_t clen = strlen(corpus);
    for (size_t i = 0; i < sizeof(data); i++) data[i] = (uint8_t)corpus[i % clen];
    (void)wubu_seq_forward_backward(&m, data, 24u, grad, NULL);
    m.step = 1u;

    double bigram_g2 = 0.0;
    for (size_t i = 0; i < (size_t)1024u * m.cfg.d_model; i++)
        bigram_g2 += grad[m.off_bigram_emb + i] * grad[m.off_bigram_emb + i];
    CHECK(bigram_g2 > 0.0, "bigram table receives gradients");

    const size_t n_rows = 1024u * (size_t)m.cfg.d_model;
    float *snap = (float *)malloc(n_rows * sizeof(float));
    CHECK(snap != NULL, "bigram snapshot allocated");
    if (snap) memcpy(snap, m.params + m.off_bigram_emb, n_rows * sizeof(float));

    WuBuAdamWConfig ac = wubu_adamw_config_default();
    int rc = wubu_model_adamw_update_conformal(&m, grad, 1e-3, 1.0, &ac,
                                               false, false, 1.0, 1.0, false,
                                               0.0, 0.0);
    CHECK(rc == 0, "riem update with bigram_emb returns 0");

    double changed = 0.0;
    for (size_t i = 0; i < n_rows && snap; i++) {
        double d = fabs((double)m.params[m.off_bigram_emb + i] - (double)snap[i]);
        if (d > changed) changed = d;
    }
    CHECK(changed > 1e-6, "bigram rows are updated by the Riemannian step");

    double c_emb = (double)cfg.c_min_base;
    double max_bn2 = 0.0;
    for (size_t r = 0; r < 1024u; r++) {
        double n2 = 0.0;
        for (size_t i = 0; i < m.cfg.d_model; i++) {
            double xv = (double)m.params[m.off_bigram_emb + r * m.cfg.d_model + i];
            n2 += xv * xv;
        }
        if (c_emb * n2 > max_bn2) max_bn2 = c_emb * n2;
    }
    CHECK(max_bn2 < 1.0, "bigram rows stay inside the ball");
    free(snap);
    free(grad);

    /* Interaction with the post-update MuonIO row-RMS clip: only shrinks
     * rows, so containment must hold for emb, bigram and readout alike. */
    WuBuTrainConfig tc;
    memset(&tc, 0, sizeof(tc));
    tc.steps = 4; tc.batch_size = 4; tc.num_workers = 1;
    tc.lr_max = 1e-3; tc.lr_min = 1e-4; tc.weight_decay = 0.01;
    tc.grad_clip = 1.0; tc.eval_every = 100; tc.eval_batches = 2;
    tc.seed = 42ULL; tc.opt_type = WUBU_OPT_ADAMW;
    tc.lr_schedule = WUBU_LR_COSINE;
    tc.muon_io_clip = 0.02;
    WuBuTrainStats st;
    CHECK(wubu_train(&m, data, sizeof(data), data, sizeof(data), &tc, &st) == 0,
          "training with bigram + muon_io_clip completes");
    double worst = 0.0;
    const size_t tables[3] = { m.off_emb, m.off_bigram_emb, m.off_lm_w };
    const size_t rows[3] = { m.cfg.vocab_size, 1024u, m.cfg.vocab_size };
    for (int t = 0; t < 3; t++) {
        for (size_t r = 0; r < rows[t]; r++) {
            double n2 = 0.0;
            for (size_t i = 0; i < m.cfg.d_model; i++) {
                double xv = (double)m.params[tables[t] + r * m.cfg.d_model + i];
                n2 += xv * xv;
                CHECK(isfinite(xv), "row entry finite after muon_io_clip");
            }
            if (c_emb * n2 > worst) worst = c_emb * n2;
        }
    }
    CHECK(worst < 1.0, "emb/bigram/readout rows stay inside ball after muon_io_clip");
    printf("[metric] riem_embed_adam_muon_io_clip_max_bn2=%.6f\n", worst);
    wubu_free(&m);
}

static void test_error_codes_propagate(void)
{
    WuBuConfig cfg = wubu_preset(WUBU_SCALE_TINY);
    cfg.ctx_len = 16u;
    cfg.riem_embed_adam = 1u;
    WuBuModel m;
    CHECK(wubu_init(&m, &cfg, 77u) == 0, "init for error propagation test");
    if (!m.opt_m) m.opt_m = (float *)calloc(m.n_params, sizeof(float));
    if (!m.opt_v) m.opt_v = (float *)calloc(m.n_params, sizeof(float));
    double *grad = (double *)calloc(m.n_params, sizeof(double));
    WuBuAdamWConfig ac = wubu_adamw_config_default();
    m.step = 1u;
    /* lr <= 0 is rejected by wubu_riem_adamw_rows_step (-1). */
    int rc_bad = wubu_model_adamw_update_conformal(&m, grad, 0.0, 1.0, &ac,
                                                   false, false, 1.0, 1.0, false,
                                                   0.0, 0.0);
    CHECK(rc_bad < 0, "rows-step failure propagates out of the model update");
    /* eps <= 0 is also rejected. */
    WuBuAdamWConfig bad_eps = ac;
    bad_eps.eps = 0.0;
    int rc_eps = wubu_model_adamw_update_conformal(&m, grad, 1e-3, 1.0, &bad_eps,
                                                   false, false, 1.0, 1.0, false,
                                                   0.0, 0.0);
    CHECK(rc_eps < 0, "invalid eps propagates out of the model update");
    int rc_ok = wubu_model_adamw_update_conformal(&m, grad, 1e-3, 1.0, &ac,
                                                  false, false, 1.0, 1.0, false,
                                                  0.0, 0.0);
    CHECK(rc_ok == 0, "valid Riemannian update returns 0");
    free(grad);
    wubu_free(&m);
}

int main(void)
{
    test_rows_step_matches_geometry();
    test_rows_step_decoupled_decay();
    test_rows_step_ball_guard();
    test_model_flag_and_checkpoint_round_trip();
    test_bigram_emb_and_muon_io_clip();
    test_error_codes_propagate();
    printf("[test_riem_embed_adam] pass=%d fail=%d\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
