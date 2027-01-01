/*
 * test_ball_flow_matching.c -- On-manifold Poincare ball flow-matching gates.
 *
 * Deterministic contract (ported from WuBuMath test_wubu_flow_matching.c):
 *   1. geodesic endpoints are exact at t=0 and t=1
 *   2. all geodesic intermediate points stay on the ball
 *   3. the target velocity is tangent (Lorentz residual L(p,v) = 0)
 *   4. the on-manifold Heun rollout stays on the ball (zero off-manifold steps)
 *   5. tangent noise stays on the ball and grows with sigma
 *   6. training the velocity network reduces the flow loss
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "wubu_space.h"
#include "wubu_model.h"

static int tests_run = 0;
static int tests_failed = 0;

#define CHECK(cond, msg) do { \
    tests_run++; \
    if (!(cond)) { \
        fprintf(stderr, "FAIL: %s\n", (msg)); \
        tests_failed++; \
    } \
} while (0)

static void fill_ball_point(double *x, size_t d, double scale, unsigned seed)
{
    unsigned s = seed;
    double n2 = 0.0;
    for (size_t i = 0; i < d; i++) {
        s = s * 1103515245u + 12345u;
        double u = ((double)(s >> 16) / 65536.0) * 2.0 - 1.0;
        x[i] = u * scale;
        n2 += x[i] * x[i];
    }
    double L = 0.9 / sqrt((double)d);
    double r = sqrt(n2);
    if (r > L) {
        for (size_t i = 0; i < d; i++) x[i] *= L / r;
    }
}

static void test_geodesic_endpoints(void)
{
    const size_t d = 4;
    const double c = 1.0;
    double x0[4] = { -0.55, 0.30, -0.20, 0.10 };
    double x1[4] = { 0.60, -0.25, 0.15, -0.05 };
    double out[4];
    wubu_ball_flow_geodesic(c, x0, x1, 0.0, out, d);
    double e0 = 0.0;
    for (size_t i = 0; i < d; i++) e0 += fabs(out[i] - x0[i]);
    CHECK(e0 < 1e-12, "geodesic t=0 endpoint exact");
    wubu_ball_flow_geodesic(c, x0, x1, 1.0, out, d);
    double e1 = 0.0;
    for (size_t i = 0; i < d; i++) e1 += fabs(out[i] - x1[i]);
    CHECK(e1 < 1e-12, "geodesic t=1 endpoint exact");
    int all_on = 1;
    for (int s = 0; s <= 10; s++) {
        wubu_ball_flow_geodesic(c, x0, x1, (double)s / 10.0, out, d);
        double n2 = wubu_vec_norm_sq(out, d);
        if (!(c * n2 < 1.0) || !isfinite(n2)) all_on = 0;
    }
    CHECK(all_on, "geodesic intermediate points stay on ball");
}

static void test_target_velocity_tangent(void)
{
    const size_t d = 4;
    const double c = 1.0;
    double x0[4] = { -0.55, 0.30, -0.20, 0.10 };
    double x1[4] = { 0.60, -0.25, 0.15, -0.05 };
    double max_res = 0.0;
    int directed = 1;
    for (double t = 0.1; t < 0.95; t += 0.2) {
        double v[4], mu[4], lg[4];
        wubu_ball_flow_geodesic(c, x0, x1, t, mu, d);
        wubu_ball_flow_target_velocity(c, x0, x1, t, v, d);
        double res = fabs(wubu_ball_flow_lorentz_residual(c, mu, v, d));
        if (!isfinite(res)) res = 1e9;
        if (res > max_res) max_res = res;
        wubu_log_map_x(c, mu, x1, lg, d);
        double dot = 0.0;
        for (size_t i = 0; i < d; i++) dot += v[i] * lg[i];
        if (!(dot > 0.0)) directed = 0;
    }
    CHECK(max_res < 1e-9, "target velocity is tangent: Lorentz residual == 0");
    CHECK(directed, "target velocity points toward clean state");
}

static void test_heun_rollout_on_manifold(void)
{
    const size_t d = 4;
    const double c = 1.0;
    double x0[4] = { -0.5, 0.2, -0.1, 0.05 };
    double x1[4] = { 0.5, -0.3, 0.1, -0.05 };
    const int steps = 8;
    double *path = (double *)malloc((size_t)(steps + 1) * d * sizeof(double));
    CHECK(path != NULL, "heun path allocation");
    if (!path) return;
    double off = 0.0;
    int rc = wubu_ball_flow_heun_path(c, x0, x1, path, steps, d, &off);
    CHECK(rc == 0, "heun rollout succeeds");
    CHECK(off <= 1e-9, "heun rollout stays on manifold (zero off-manifold)");
    int finite = 1;
    for (int s = 0; s <= steps; s++) {
        for (size_t i = 0; i < d; i++) {
            double v = path[(size_t)s * d + i];
            if (!isfinite(v)) finite = 0;
        }
    }
    CHECK(finite, "heun rollout finite");
    double end_err = 0.0;
    for (size_t i = 0; i < d; i++)
        end_err += fabs(path[(size_t)steps * d + i] - x1[i]);
    CHECK(end_err < 0.05, "heun rollout reaches the clean endpoint");
    free(path);
}

static void test_tangent_noise_on_ball(void)
{
    const size_t d = 8;
    const double c = 1.0;
    double base[8];
    fill_ball_point(base, d, 0.4, 7u);
    double avg_small = 0.0, avg_large = 0.0;
    int all_on = 1;
    for (int trial = 0; trial < 32; trial++) {
        double a[8], b[8];
        memcpy(a, base, d * sizeof(double));
        memcpy(b, base, d * sizeof(double));
        wubu_ball_flow_tangent_noise(c, a, d, 0.02, 100u + (uint64_t)trial);
        wubu_ball_flow_tangent_noise(c, b, d, 0.10, 200u + (uint64_t)trial);
        double da = 0.0, db = 0.0;
        for (size_t i = 0; i < d; i++) {
            if (!isfinite(a[i]) || !isfinite(b[i]) || c * a[i] * a[i] >= 1.0) all_on = 0;
            da += (a[i] - base[i]) * (a[i] - base[i]);
            db += (b[i] - base[i]) * (b[i] - base[i]);
        }
        if (c * wubu_vec_norm_sq(a, d) >= 1.0) all_on = 0;
        if (c * wubu_vec_norm_sq(b, d) >= 1.0) all_on = 0;
        avg_small += sqrt(da);
        avg_large += sqrt(db);
    }
    CHECK(all_on, "tangent noise stays on ball");
    CHECK(avg_large > avg_small, "tangent noise displacement grows with sigma");
}

static void test_hidden_and_param_grad_finite_difference(void)
{
    const size_t T = 2, D = 4;
    const double c = 1.0;
    float h[2 * 4] = { 0.20f, -0.10f, 0.05f, 0.12f,
                       -0.18f, 0.14f, -0.07f, 0.03f };
    float w[4 * 4], b[4], wt[4];
    double gw[4 * 4], gb[4], gwt[4];
    float dh[2 * 4];
    for (size_t i = 0; i < 16; i++) w[i] = (float)(0.07 * sin(0.9 * (double)i + 0.3));
    for (size_t i = 0; i < 4; i++) {
        b[i] = (float)(0.05 * cos(0.7 * (double)i));
        wt[i] = (float)(0.03 * sin(0.5 * (double)i + 0.2));
    }
    memset(gw, 0, sizeof(gw)); memset(gb, 0, sizeof(gb)); memset(gwt, 0, sizeof(gwt));
    memset(dh, 0, sizeof(dh));
    double off = 0.0;
    (void)wubu_ball_flow_loss_bwd(w, b, wt, h, T, D, c, 0.05, 123ULL, 2,
                                  gw, gb, gwt, dh, 1, &off);
    const float eps = 1e-4f;
    double max_h_err = 0.0, max_p_err = 0.0;
    for (size_t k = 0; k < T * D; k++) {
        float saved = h[k];
        h[k] = saved + eps;
        double lp = wubu_ball_flow_loss_bwd(w, b, wt, h, T, D, c, 0.05, 123ULL, 2,
                                            NULL, NULL, NULL, NULL, 0, &off);
        h[k] = saved - eps;
        double lm = wubu_ball_flow_loss_bwd(w, b, wt, h, T, D, c, 0.05, 123ULL, 2,
                                            NULL, NULL, NULL, NULL, 0, &off);
        h[k] = saved;
        double num = (lp - lm) / (2.0 * (double)eps);
        double ana = (double)dh[k];
        double err = fabs(num - ana) / fmax(1e-3, fabs(num));
        if (err > max_h_err) max_h_err = err;
    }
    CHECK(max_h_err < 2e-2, "hidden-state gradient matches central finite differences");
    /* Parameter gradients: spot check every entry of W and b. */
    for (size_t k = 0; k < 16; k++) {
        float saved = w[k];
        w[k] = saved + eps;
        double lp = wubu_ball_flow_loss_bwd(w, b, wt, h, T, D, c, 0.05, 123ULL, 2,
                                            NULL, NULL, NULL, NULL, 0, &off);
        w[k] = saved - eps;
        double lm = wubu_ball_flow_loss_bwd(w, b, wt, h, T, D, c, 0.05, 123ULL, 2,
                                            NULL, NULL, NULL, NULL, 0, &off);
        w[k] = saved;
        double num = (lp - lm) / (2.0 * (double)eps);
        double ana = gw[k];
        double err = fabs(num - ana) / fmax(1e-3, fabs(num));
        if (err > max_p_err) max_p_err = err;
    }
    for (size_t k = 0; k < 4; k++) {
        float saved = b[k];
        b[k] = saved + eps;
        double lp = wubu_ball_flow_loss_bwd(w, b, wt, h, T, D, c, 0.05, 123ULL, 2,
                                            NULL, NULL, NULL, NULL, 0, &off);
        b[k] = saved - eps;
        double lm = wubu_ball_flow_loss_bwd(w, b, wt, h, T, D, c, 0.05, 123ULL, 2,
                                            NULL, NULL, NULL, NULL, 0, &off);
        b[k] = saved;
        double num = (lp - lm) / (2.0 * (double)eps);
        double ana = gb[k];
        double err = fabs(num - ana) / fmax(1e-3, fabs(num));
        if (err > max_p_err) max_p_err = err;
        saved = wt[k];
        wt[k] = saved + eps;
        lp = wubu_ball_flow_loss_bwd(w, b, wt, h, T, D, c, 0.05, 123ULL, 2,
                                      NULL, NULL, NULL, NULL, 0, &off);
        wt[k] = saved - eps;
        lm = wubu_ball_flow_loss_bwd(w, b, wt, h, T, D, c, 0.05, 123ULL, 2,
                                      NULL, NULL, NULL, NULL, 0, &off);
        wt[k] = saved;
        num = (lp - lm) / (2.0 * (double)eps);
        ana = gwt[k];
        err = fabs(num - ana) / fmax(1e-3, fabs(num));
        if (err > max_p_err) max_p_err = err;
    }
    CHECK(max_p_err < 2e-2, "velocity-network parameter gradients match finite differences");
}

static void test_ball_flow_steps_and_hidden_update(void)
{
    const size_t T = 4, D = 8;
    const double c = 1.0;
    float h[T * D], w[D * D], b[D], wt[D];
    double gw[D * D], gb[D], gwt[D];
    float dh1[T * D], dh4[T * D];
    for (size_t i = 0; i < T * D; i++) h[i] = (float)(0.35 * sin(0.31 * (double)i + 0.2));
    for (size_t i = 0; i < D * D; i++) w[i] = (float)(0.06 * cos(0.17 * (double)i));
    for (size_t i = 0; i < D; i++) {
        b[i] = (float)(0.04 * sin(0.23 * (double)i));
        wt[i] = (float)(0.02 * cos(0.11 * (double)i));
    }
    memset(dh1, 0, sizeof(dh1)); memset(dh4, 0, sizeof(dh4));
    memset(gw, 0, sizeof(gw)); memset(gb, 0, sizeof(gb)); memset(gwt, 0, sizeof(gwt));
    double off = 0.0;
    double l1 = wubu_ball_flow_loss_bwd(w, b, wt, h, T, D, c, 0.05, 77ULL, 1,
                                        gw, gb, gwt, dh1, 1, &off);
    memset(gw, 0, sizeof(gw)); memset(gb, 0, sizeof(gb)); memset(gwt, 0, sizeof(gwt));
    double l4 = wubu_ball_flow_loss_bwd(w, b, wt, h, T, D, c, 0.05, 77ULL, 4,
                                        gw, gb, gwt, dh4, 1, &off);
    CHECK(fabs(l1 - l4) > 1e-8, "ball_flow_steps changes the live loss");
    double max_dh_diff = 0.0;
    for (size_t i = 0; i < T * D; i++)
        max_dh_diff = fmax(max_dh_diff, fabs((double)dh1[i] - (double)dh4[i]));
    CHECK(max_dh_diff > 1e-8, "ball_flow_steps changes the hidden-state gradient");
    /* One hidden-state gradient step reduces the objective (dh is consumed). */
    float h2[T * D];
    for (size_t i = 0; i < T * D; i++) h2[i] = h[i] - 0.1f * dh4[i];
    double l_after = wubu_ball_flow_loss_bwd(w, b, wt, h2, T, D, c, 0.05, 77ULL, 4,
                                             NULL, NULL, NULL, NULL, 0, &off);
    CHECK(l_after < l4, "hidden-state gradient reduces flow loss");
    (void)gw; (void)gb; (void)gwt;
}

static void test_training_reduces_flow_loss(void)
{
    const size_t T = 16, D = 8;
    const double c = 1.0;
    float *h = (float *)malloc(T * D * sizeof(float));
    float *w = (float *)calloc(D * D, sizeof(float));
    float *b = (float *)calloc(D, sizeof(float));
    float *wt = (float *)calloc(D, sizeof(float));
    double *gw = (double *)calloc(D * D, sizeof(double));
    double *gb = (double *)calloc(D, sizeof(double));
    double *gwt = (double *)calloc(D, sizeof(double));
    float *dh = (float *)calloc(T * D, sizeof(float));
    CHECK(h && w && b && wt && gw && gb && gwt && dh, "training buffers allocated");
    if (!h || !w || !b || !wt || !gw || !gb || !gwt || !dh) {
        free(h); free(w); free(b); free(wt); free(gw); free(gb); free(gwt); free(dh);
        return;
    }
    for (size_t i = 0; i < T; i++) {
        double pt[8];
        fill_ball_point(pt, D, 0.5, (unsigned)(31u + i));
        for (size_t j = 0; j < D; j++) h[i * D + j] = (float)(pt[j] * 2.0);
    }
    double off0 = 0.0;
    double loss0 = wubu_ball_flow_loss_bwd(w, b, wt, h, T, D, c, 0.05, 42ULL, 2,
                                           gw, gb, gwt, dh, 1, &off0);
    CHECK(loss0 > 0.0 && isfinite(loss0), "initial flow loss positive finite");
    CHECK(off0 <= 1e-9, "flow training states stay off-manifold-free");
    double dh_norm = 0.0;
    for (size_t i = 0; i < T * D; i++) dh_norm += fabs(dh[i]);
    CHECK(dh_norm > 0.0, "hidden-state gradient is nonzero");
    const double lr = 0.5;
    for (int s = 0; s < 200; s++) {
        for (size_t i = 0; i < T * D; i++) dh[i] = 0.0f;
        memset(gw, 0, D * D * sizeof(double));
        memset(gb, 0, D * sizeof(double));
        memset(gwt, 0, D * sizeof(double));
        (void)wubu_ball_flow_loss_bwd(w, b, wt, h, T, D, c, 0.05, 42ULL, 2,
                                      gw, gb, gwt, dh, 1, &off0);
        for (size_t i = 0; i < D * D; i++) w[i] -= (float)(lr * gw[i]);
        for (size_t i = 0; i < D; i++) {
            b[i] -= (float)(lr * gb[i]);
            wt[i] -= (float)(lr * gwt[i]);
        }
    }
    double loss1 = wubu_ball_flow_loss_bwd(w, b, wt, h, T, D, c, 0.05, 42ULL, 2,
                                           NULL, NULL, NULL, NULL, 0, &off0);
    CHECK(loss1 < loss0 * 0.95, "training reduces flow loss");
    free(h); free(w); free(b); free(wt); free(gw); free(gb); free(gwt); free(dh);
}

static void test_live_model_ball_flow_wiring(void)
{
    WuBuConfig cfg = wubu_preset(WUBU_SCALE_TINY);
    cfg.ball_flow_weight = 0.02f;
    cfg.ball_flow_steps = 2;
    cfg.ball_flow_noise = 0.05f;
    WuBuModel m;
    memset(&m, 0, sizeof(m));
    if (wubu_init(&m, &cfg, 9876ULL) != 0) {
        CHECK(0, "live tiny model init with ball flow");
        return;
    }
    CHECK(m.off_flow_w != SIZE_MAX, "live model always allocates the velocity head");
    size_t n_params = m.n_params;
    double *g = (double *)calloc(n_params, sizeof(double));
    CHECK(g != NULL, "live gradient buffer allocated");
    if (!g) { wubu_free(&m); return; }
    uint8_t toks[8] = { 1, 2, 3, 4, 5, 6, 7, 8 };
    double max_bn2 = 0.0;
    double loss = wubu_seq_forward_backward(&m, toks, 8, g, &max_bn2);
    CHECK(isfinite(loss) && loss > 0.0, "live model forward_backward with ball flow succeeds");
    CHECK(isfinite(max_bn2) && max_bn2 < 1.0, "live flow training stays on the ball");
    double gnorm = 0.0;
    for (size_t i = 0; i < (size_t)cfg.d_model * cfg.d_model; i++)
        gnorm += fabs(g[m.off_flow_w + i]);
    CHECK(gnorm > 0.0, "live trainer writes nonzero velocity-head gradients");
    const size_t flow_off = m.off_flow_w;
    double g0 = g[flow_off];
    double g1 = g[flow_off + 1];
    free(g);
    wubu_free(&m);

    WuBuConfig cfg2 = cfg;
    cfg2.ball_flow_steps = 4;
    WuBuModel m2;
    memset(&m2, 0, sizeof(m2));
    if (wubu_init(&m2, &cfg2, 9876ULL) != 0) {
        CHECK(0, "live tiny model init with four Heun steps");
        return;
    }
    double *g2 = (double *)calloc(m2.n_params, sizeof(double));
    if (!g2) { wubu_free(&m2); return; }
    (void)wubu_seq_forward_backward(&m2, toks, 8, g2, &max_bn2);
    double diff = fabs(g0 - g2[flow_off]) + fabs(g1 - g2[flow_off + 1]);
    CHECK(diff > 0.0, "live trainer consumes ball_flow_steps");
    free(g2);
    wubu_free(&m2);
}

int main(void)
{
    test_geodesic_endpoints();
    test_target_velocity_tangent();
    test_heun_rollout_on_manifold();
    test_tangent_noise_on_ball();
    test_hidden_and_param_grad_finite_difference();
    test_ball_flow_steps_and_hidden_update();
    test_training_reduces_flow_loss();
    test_live_model_ball_flow_wiring();
    printf("test_ball_flow_matching: %d checks, %d failed\n", tests_run, tests_failed);
    return tests_failed ? 1 : 0;
}
