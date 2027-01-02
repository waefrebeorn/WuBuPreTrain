/*
 * test_ball_rsgd.c -- Deterministic checks for the Riemannian SGD ball-row
 * optimizer (--ball-optimizer rsgd, ported from WuBuMath
 * wubu_sgd_step_hyperbolic) and its checkpoint round-trip.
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

static double vdot(const double *a, const double *b, size_t d)
{
    double s = 0.0;
    for (size_t i = 0; i < d; i++) s += a[i] * b[i];
    return s;
}

static double vnorm2(const double *x, size_t d)
{
    return vdot(x, x, d);
}

/* Independent closed-form Poincare ball formulas (no calls into the code
 * under test) used as the oracle for the RSGD update. */
static void ref_project(double c, double *x, size_t d, double margin)
{
    double limit = (1.0 - margin) / sqrt(c);
    double nrm = sqrt(vnorm2(x, d));
    if (nrm > limit && nrm > 0.0) {
        double s = limit / nrm;
        for (size_t i = 0; i < d; i++) x[i] *= s;
    }
}

static void ref_mobius_add(double c, const double *u, const double *v,
                           double *out, size_t d)
{
    double uu = vnorm2(u, d), vv = vnorm2(v, d), uv = vdot(u, v, d);
    double A = 1.0 + 2.0 * c * uv + c * vv;
    double B = 1.0 - c * uu;
    double D = 1.0 + 2.0 * c * uv + c * c * uu * vv;
    for (size_t i = 0; i < d; i++) out[i] = (A * u[i] + B * v[i]) / D;
}

static void ref_exp_map(double c, const double *x, const double *v,
                        double *out, size_t d)
{
    double lam = 2.0 / (1.0 - c * vnorm2(x, d));
    double nv = sqrt(vnorm2(v, d));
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

/* One independent reference RSGD row update (WuBuMath
 * wubu_sgd_step_hyperbolic semantics). */
static void ref_rsgd_row(double c, double *x, double *m, const double *g,
                         size_t d, double lr, double momentum, double wd,
                         double max_gn, double margin)
{
    ref_project(c, x, d, margin);
    double gc[64];
    for (size_t i = 0; i < d; i++) gc[i] = g[i];
    if (max_gn > 0.0) {
        double nrm = sqrt(vnorm2(gc, d));
        if (nrm > max_gn && nrm > 0.0) {
            for (size_t i = 0; i < d; i++) gc[i] *= max_gn / nrm;
        }
    }
    if (wd > 0.0) {
        for (size_t i = 0; i < d; i++) gc[i] += wd * x[i];
    }
    double lam = 2.0 / (1.0 - c * vnorm2(x, d));
    double inv_lam2 = 1.0 / (lam * lam);
    double rg[64], step[64], xnew[64];
    for (size_t i = 0; i < d; i++) {
        rg[i] = gc[i] * inv_lam2;
        m[i] = momentum * m[i] + rg[i];
        step[i] = -lr * m[i];
    }
    ref_mobius_add(c, x, step, xnew, d);
    ref_project(c, xnew, d, margin);
    memcpy(x, xnew, d * sizeof(double));
}

static void make_row(double *x, size_t d, double scale, int seed)
{
    for (size_t i = 0; i < d; i++) {
        double t = (double)((int)(i % 7u) + 1) / 7.0;
        x[i] = scale * t * ((seed & 1) ? 1.0 : -1.0) *
               (double)(1 + (int)(i % 3u)) / 4.0;
    }
}

static void test_rows_step_matches_oracle(void)
{
    const double c = 0.5;
    const size_t dim = 8u, n_rows = 2u;
    float *rows = (float *)calloc(n_rows * dim, sizeof(float));
    float *mm = (float *)calloc(n_rows * dim, sizeof(float));
    double *g = (double *)calloc(n_rows * dim, sizeof(double));
    double *xref = (double *)calloc(n_rows * dim, sizeof(double));
    double *mref = (double *)calloc(n_rows * dim, sizeof(double));
    double x0[64], m0[64], g0[64];
    WuBuRiemSgdRowsCfg cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.momentum = 0.9;
    cfg.weight_decay = 0.0;
    cfg.max_grad_norm = 0.0;
    cfg.ball_margin = 1e-6;
    const double lr = 0.01;
    for (size_t r = 0; r < n_rows; r++) {
        make_row(x0, dim, 0.2, (int)r + 1);
        make_row(m0, dim, 0.05, (int)r);
        for (size_t i = 0; i < dim; i++) {
            g0[i] = 0.05 * (double)((int)(i % 5u) - 2) + 0.01 * (double)(r + 1);
            rows[r * dim + i] = (float)x0[i];
            mm[r * dim + i] = (float)m0[i];
            g[r * dim + i] = g0[i];
            xref[r * dim + i] = x0[i];
            mref[r * dim + i] = m0[i];
        }
    }
    for (int s = 0; s < 2; s++) {
        int rc = wubu_riem_sgd_rows_step(c, rows, mm, g, n_rows, dim, lr, 1.0,
                                         &cfg);
        CHECK(rc == 0, "sgd rows step returns 0");
        for (size_t r = 0; r < n_rows; r++) {
            for (size_t i = 0; i < dim; i++)
                g0[i] = 0.05 * (double)((int)(i % 5u) - 2) + 0.01 * (double)(r + 1);
            ref_rsgd_row(c, &xref[r * dim], &mref[r * dim], g0, dim, lr,
                         cfg.momentum, cfg.weight_decay, cfg.max_grad_norm,
                         cfg.ball_margin);
        }
        double worst_x = 0.0, worst_m = 0.0;
        for (size_t k = 0; k < n_rows * dim; k++) {
            double dx = fabs((double)rows[k] - xref[k]);
            double dm = fabs((double)mm[k] - mref[k]);
            if (dx > worst_x) worst_x = dx;
            if (dm > worst_m) worst_m = dm;
        }
        CHECK(worst_x < 5e-5, "params match independent RSGD oracle");
        CHECK(worst_m < 5e-5, "momentum matches independent RSGD oracle");
    }
    /* Momentum is non-zero and accumulates (0.9 decay carried across steps). */
    double msum = 0.0;
    for (size_t k = 0; k < n_rows * dim; k++) msum += fabs((double)mm[k]);
    CHECK(msum > 1e-4, "momentum buffer is populated");
    free(rows); free(mm); free(g); free(xref); free(mref);
}

/* Gradient finite-difference gate: the Riemannian gradient g_R produced by
 * the optimizer module must satisfy <g_R, e_j>_x = df_x(e_j) where the
 * right-hand side is measured by central finite differences of the objective
 * f(y) = <g, y> along the exact exponential map geodesics of the ball. */
static void test_finite_difference_gradient(void)
{
    const double c = 1.0;
    const size_t d = 6u;
    double x[64] = {0.05, -0.10, 0.03, 0.08, -0.04, 0.06};
    double g[64] = {0.4, -0.7, 0.2, 0.9, -0.3, 0.5};
    double g_riem[64];
    (void)wubu_riem_riemannian_grad(c, x, g, g_riem, d);
    double lam = 2.0 / (1.0 - c * vnorm2(x, d));
    const double h = 1e-5;
    double worst_rel = 0.0;
    for (size_t j = 0; j < d; j++) {
        double e[64] = {0};
        e[j] = 1.0;
        double xp[64], xm[64], vp[64], vm[64];
        for (size_t i = 0; i < d; i++) { vp[i] = h * e[i]; vm[i] = -h * e[i]; }
        ref_exp_map(c, x, vp, xp, d);
        ref_exp_map(c, x, vm, xm, d);
        double fp = vdot(g, xp, d), fm = vdot(g, xm, d);
        double fd = (fp - fm) / (2.0 * h);
        double analytic = lam * lam * g_riem[j];
        double rel = fabs(fd - analytic) / fmax(1.0, fabs(analytic));
        if (rel > worst_rel) worst_rel = rel;
        CHECK(fabs(fd - g[j]) < 5e-5, "Riesz gradient equals objective gradient");
    }
    CHECK(worst_rel < 1e-5, "Riemannian gradient matches finite differences");
    printf("[metric] ball_rsgd_fd_worst_rel=%.3e\n", worst_rel);

    /* One gradient-descent step on this linear objective must decrease it. */
    float rows[64] = {0};
    float mm[64] = {0};
    double gd[64];
    for (size_t i = 0; i < d; i++) {
        rows[i] = (float)x[i];
        gd[i] = g[i];
    }
    WuBuRiemSgdRowsCfg cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.momentum = 0.0;
    cfg.ball_margin = 1e-6;
    double f0 = vdot(g, x, d);
    CHECK(wubu_riem_sgd_rows_step(c, rows, mm, gd, 1u, d, 0.01, 1.0, &cfg) == 0,
          "descent step ok");
    double xn[64];
    for (size_t i = 0; i < d; i++) xn[i] = (double)rows[i];
    double f1 = vdot(g, xn, d);
    CHECK(f1 < f0, "RSGD step decreases the objective");
}

static void test_ball_guard_and_error_codes(void)
{
    const double c = 0.5;
    const size_t dim = 16u, n_rows = 4u;
    float *rows = (float *)calloc(n_rows * dim, sizeof(float));
    float *mm = (float *)calloc(n_rows * dim, sizeof(float));
    double *g = (double *)calloc(n_rows * dim, sizeof(double));
    double x0[64];
    for (size_t r = 0; r < n_rows; r++) {
        make_row(x0, dim, 0.3, (int)r);
        for (size_t i = 0; i < dim; i++) rows[r * dim + i] = (float)x0[i];
    }
    WuBuRiemSgdRowsCfg cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.momentum = 0.9;
    cfg.weight_decay = 0.01;
    cfg.max_grad_norm = 1.0;
    cfg.ball_margin = 1e-6;
    int ok = 1;
    double max_bn2 = 0.0;
    for (int s = 0; s < 200; s++) {
        for (size_t k = 0; k < n_rows * dim; k++)
            g[k] = 50.0 * sin(0.3 * (double)(s + 1) + 0.7 * (double)k);
        if (wubu_riem_sgd_rows_step(c, rows, mm, g, n_rows, dim, 0.05, 1.0,
                                    &cfg) != 0) { ok = 0; break; }
        for (size_t r = 0; r < n_rows; r++) {
            double n2 = 0.0;
            for (size_t i = 0; i < dim; i++) {
                double xv = (double)rows[r * dim + i];
                if (!isfinite(xv)) ok = 0;
                n2 += xv * xv;
            }
            double bn2 = c * n2;
            if (bn2 > max_bn2) max_bn2 = bn2;
            if (!(bn2 < 1.0)) ok = 0;
        }
    }
    CHECK(ok, "all rows finite and inside the ball under huge gradients");
    CHECK(max_bn2 < 0.999999, "max_bn2 stays inside the ball");
    printf("[metric] ball_rsgd_max_bn2=%.6f\n", max_bn2);

    /* Non-finite gradient resets the row instead of poisoning the table. */
    g[0] = NAN;
    CHECK(wubu_riem_sgd_rows_step(c, rows, mm, g, n_rows, dim, 0.01, 1.0,
                                  &cfg) == 0,
          "non-finite row handled");
    CHECK(isfinite(rows[0]) && isfinite(mm[0]), "non-finite row reset finite");

    /* Argument validation. */
    CHECK(wubu_riem_sgd_rows_step(0.0, rows, mm, g, n_rows, dim, 0.01, 1.0,
                                  &cfg) < 0, "curvature 0 rejected");
    CHECK(wubu_riem_sgd_rows_step(c, rows, mm, g, n_rows, dim, 0.0, 1.0,
                                  &cfg) < 0, "zero lr rejected");
    WuBuRiemSgdRowsCfg bad = cfg;
    bad.momentum = 1.0;
    CHECK(wubu_riem_sgd_rows_step(c, rows, mm, g, n_rows, dim, 0.01, 1.0,
                                  &bad) < 0, "momentum 1 rejected");
    bad = cfg;
    bad.weight_decay = -1.0;
    CHECK(wubu_riem_sgd_rows_step(c, rows, mm, g, n_rows, dim, 0.01, 1.0,
                                  &bad) < 0, "negative weight decay rejected");
    bad = cfg;
    bad.max_grad_norm = -1.0;
    CHECK(wubu_riem_sgd_rows_step(c, rows, mm, g, n_rows, dim, 0.01, 1.0,
                                  &bad) < 0, "negative grad clip rejected");
    CHECK(wubu_riem_sgd_rows_step(c, NULL, mm, g, n_rows, dim, 0.01, 1.0,
                                  &cfg) < 0, "NULL rows rejected");

    uint32_t parsed = 99u;
    CHECK(wubu_ball_optimizer_parse("rsgd", &parsed) == 0 &&
          parsed == (uint32_t)WUBU_BALL_OPT_RSGD, "parse rsgd");
    CHECK(wubu_ball_optimizer_parse("adamw", &parsed) == 0 &&
          parsed == (uint32_t)WUBU_BALL_OPT_ADAMW, "parse adamw");
    CHECK(wubu_ball_optimizer_parse("bogus", &parsed) != 0, "reject unknown");
    CHECK(strcmp(wubu_ball_optimizer_name(WUBU_BALL_OPT_RSGD), "rsgd") == 0,
          "rsgd name");
    CHECK(strcmp(wubu_ball_optimizer_name(WUBU_BALL_OPT_ADAMW), "adamw") == 0,
          "adamw name");
    free(rows); free(mm); free(g);
}

static void test_model_default_and_checkpoint_round_trip(void)
{
    WuBuConfig preset = wubu_preset(WUBU_SCALE_TINY);
    CHECK(preset.ball_optimizer == (uint32_t)WUBU_BALL_OPT_RSGD,
          "ball_optimizer rsgd is on by default (ALL DESIGNS ON)");
    CHECK(fabsf(preset.ball_rsgd_momentum - 0.9f) < 1e-6f,
          "default rsgd momentum configured");
    CHECK(fabsf(preset.ball_rsgd_max_grad_norm - 1.0f) < 1e-6f,
          "default rsgd max grad norm configured");

    WuBuConfig cfg = preset;
    cfg.ctx_len = 16u;
    cfg.tie_embeddings = 0u;
    cfg.ball_optimizer = (uint32_t)WUBU_BALL_OPT_RSGD;
    WuBuModel m;
    CHECK(wubu_init(&m, &cfg, 1234u) == 0, "model init with RSGD");
    const char *corpus = "wubu ball hyperbolic manifold tangent calculation step. ";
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
          "RSGD training completes");
    double loss_after = wubu_seq_forward_backward(&m, data, 32u, NULL, NULL);
    CHECK(isfinite(loss_after) && loss_after < loss_before,
          "RSGD reduces loss on the same sequence");
    CHECK(st.max_ball_norm2 < 0.80, "RSGD max_bn2 < 0.80");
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
    double msum = 0.0;
    for (size_t i = 0; i < (size_t)cfg.vocab_size * cfg.d_model; i++)
        msum += fabs((double)m.opt_m[m.off_emb + i]);
    CHECK(msum > 1e-6, "RSGD momentum buffer populated");
    printf("[metric] ball_rsgd_train_loss=%.6f->%.6f max_bn2=%.6f\n",
           loss_before, loss_after, st.max_ball_norm2);

    const char *path = "/tmp/test_ball_rsgd_state.wubu";
    CHECK(wubu_save(&m, path, true) == 0, "save with optimizer state");
    WuBuModel loaded;
    CHECK(wubu_load(&loaded, path) == 0, "load with optimizer state");
    CHECK(loaded.cfg.ball_optimizer == (uint32_t)WUBU_BALL_OPT_RSGD,
          "ball_optimizer flag round-trips");
    CHECK(fabsf(loaded.cfg.ball_rsgd_momentum - m.cfg.ball_rsgd_momentum) < 1e-7f,
          "rsgd momentum config round-trips");
    CHECK(fabsf(loaded.cfg.ball_rsgd_max_grad_norm -
                m.cfg.ball_rsgd_max_grad_norm) < 1e-7f,
          "rsgd max grad norm config round-trips");
    size_t emb_len = (size_t)m.cfg.vocab_size * (size_t)m.cfg.d_model;
    CHECK(memcmp(m.params + m.off_emb, loaded.params + loaded.off_emb,
                 emb_len * sizeof(float)) == 0,
          "embedding params round-trip bit-exactly");
    CHECK(memcmp(m.opt_m + m.off_emb, loaded.opt_m + loaded.off_emb,
                 emb_len * sizeof(float)) == 0,
          "embedding RSGD momentum round-trips bit-exactly");
    CHECK(memcmp(m.params + m.off_lm_w, loaded.params + loaded.off_lm_w,
                 emb_len * sizeof(float)) == 0,
          "readout params round-trip bit-exactly");
    CHECK(memcmp(m.opt_m + m.off_lm_w, loaded.opt_m + loaded.off_lm_w,
                 emb_len * sizeof(float)) == 0,
          "readout RSGD momentum round-trips bit-exactly");

    /* Deterministic continuation: one identical manual update on both copies. */
    double *grad = (double *)calloc(m.n_params, sizeof(double));
    WuBuAdamWConfig ac = wubu_adamw_config_default();
    ac.weight_decay = 0.01;
    double bn_a = 0.0, bn_b = 0.0;
    double la = wubu_seq_forward_backward(&m, data, 32u, grad, &bn_a);
    m.step++;
    wubu_model_adamw_update(&m, grad, 1e-3, 1.0, &ac, false, false, 1.0, 1.0,
                            false);
    memset(grad, 0, m.n_params * sizeof(double));
    double lb = wubu_seq_forward_backward(&loaded, data, 32u, grad, &bn_b);
    loaded.step++;
    wubu_model_adamw_update(&loaded, grad, 1e-3, 1.0, &ac, false, false, 1.0,
                            1.0, false);
    (void)la; (void)lb;
    CHECK(memcmp(m.params, loaded.params, m.n_params * sizeof(float)) == 0,
          "post-reload RSGD update matches uninterrupted params bit-exactly");
    CHECK(memcmp(m.opt_m, loaded.opt_m, m.n_params * sizeof(float)) == 0,
          "post-reload RSGD update matches uninterrupted momentum bit-exactly");
    free(grad);
    remove(path);
    wubu_free(&m);
    wubu_free(&loaded);
}

static void test_adamw_control_path(void)
{
    WuBuConfig cfg = wubu_preset(WUBU_SCALE_TINY);
    cfg.ctx_len = 16u;
    cfg.tie_embeddings = 0u;
    cfg.ball_optimizer = (uint32_t)WUBU_BALL_OPT_ADAMW;
    WuBuModel m;
    CHECK(wubu_init(&m, &cfg, 99u) == 0, "init AdamW control");
    if (!m.opt_m) m.opt_m = (float *)calloc(m.n_params, sizeof(float));
    if (!m.opt_v) m.opt_v = (float *)calloc(m.n_params, sizeof(float));
    double *grad = (double *)calloc(m.n_params, sizeof(double));
    const char *corpus = "wubu adamw control baseline. ";
    uint8_t data[64];
    size_t clen = strlen(corpus);
    for (size_t i = 0; i < sizeof(data); i++)
        data[i] = (uint8_t)corpus[i % clen];
    (void)wubu_seq_forward_backward(&m, data, 24u, grad, NULL);
    m.step = 1u;
    WuBuAdamWConfig ac = wubu_adamw_config_default();
    int rc = wubu_model_adamw_update_conformal(&m, grad, 1e-3, 1.0, &ac,
                                               false, false, 1.0, 1.0, false,
                                               0.0, 0.0);
    CHECK(rc == 0, "AdamW control update returns 0");
    double vsum = 0.0;
    for (size_t i = 0; i < (size_t)cfg.vocab_size * cfg.d_model; i++)
        vsum += fabs((double)m.opt_v[m.off_emb + i]);
    CHECK(vsum > 1e-6, "AdamW control populates second moments");
    free(grad);
    wubu_free(&m);
}

int main(void)
{
    test_rows_step_matches_oracle();
    test_finite_difference_gradient();
    test_ball_guard_and_error_codes();
    test_model_default_and_checkpoint_round_trip();
    test_adamw_control_path();
    printf("[test_ball_rsgd] pass=%d fail=%d\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}