/*
 * test_ball_vae.c -- Hyperbolic VAE / Poincare KL gates.
 *
 * Deterministic contract (ported from WuBuMath test_wubu_hvae.c and
 * test_wubu_hvae_kl.c):
 *   1. samples stay inside the Poincare ball
 *   2. samples cluster around mu (empirical mean within tolerance)
 *   3. sigma controls spread (larger sigma -> larger spread)
 *   4. log-density is finite and higher at mu than far away
 *   5. KL(q||q) == 0
 *   6. KL(q||p) > 0 when the distributions differ
 *   7. sharper q (smaller sigma) gives larger KL
 *   8. bottleneck backward matches central finite differences
 *   9. the live trainer consumes --ball-vae-weight / --ball-vae-sigma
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

static void test_samples_on_ball(void)
{
    const size_t D = 8;
    const double c = 1.0, sigma = 0.2;
    double mu[8];
    fill_ball_point(mu, D, 0.35, 11u);
    double max_bn2 = 0.0;
    for (uint64_t s = 0; s < 2000; s++) {
        double z[8];
        wubu_hvae_sample(c, mu, sigma, z, D, 1000ULL + s);
        double bn2 = c * wubu_vec_norm_sq(z, D);
        if (bn2 > max_bn2) max_bn2 = bn2;
    }
    CHECK(max_bn2 < 1.0, "all HVAE samples stay inside the Poincare ball");
}

static void test_samples_cluster_around_mu(void)
{
    const size_t D = 8;
    const double c = 1.0, sigma = 0.2;
    double mu[8], mean[8];
    fill_ball_point(mu, D, 0.35, 23u);
    memset(mean, 0, sizeof(mean));
    const int N = 4000;
    for (int i = 0; i < N; i++) {
        double z[8];
        wubu_hvae_sample(c, mu, sigma, z, D, 50000ULL + (uint64_t)i);
        for (size_t d = 0; d < D; d++) mean[d] += z[d];
    }
    for (size_t d = 0; d < D; d++) mean[d] /= (double)N;
    double dist2 = 0.0;
    for (size_t d = 0; d < D; d++) {
        double diff = mean[d] - mu[d];
        dist2 += diff * diff;
    }
    CHECK(sqrt(dist2) < 0.05, "HVAE sample mean clusters around mu");
}

static double empirical_spread(const double *mu, size_t D, double c,
                               double sigma, uint64_t seed, int N)
{
    double acc = 0.0;
    for (int i = 0; i < N; i++) {
        double z[8];
        wubu_hvae_sample(c, mu, sigma, z, D, seed + (uint64_t)i);
        double n2 = 0.0;
        for (size_t d = 0; d < D; d++) {
            double diff = z[d] - mu[d];
            n2 += diff * diff;
        }
        acc += sqrt(n2);
    }
    return acc / (double)N;
}

static void test_sigma_controls_spread(void)
{
    const size_t D = 8;
    const double c = 1.0;
    double mu[8];
    fill_ball_point(mu, D, 0.30, 37u);
    double small = empirical_spread(mu, D, c, 0.05, 90000ULL, 500);
    double large = empirical_spread(mu, D, c, 0.50, 90000ULL, 500);
    CHECK(large > small * 2.0, "larger sigma gives larger sample spread");
}

static void test_log_density_ordering(void)
{
    const size_t D = 8;
    const double c = 1.0, sigma = 0.2;
    double mu[8], near[8], far[8];
    fill_ball_point(mu, D, 0.25, 53u);
    double ld_mu = wubu_hvae_log_density(c, mu, mu, sigma, D);
    for (size_t d = 0; d < D; d++) {
        near[d] = mu[d] * 1.2;
        far[d] = mu[d] * 1.8;
    }
    double ld_near = wubu_hvae_log_density(c, near, mu, sigma, D);
    double ld_far = wubu_hvae_log_density(c, far, mu, sigma, D);
    CHECK(isfinite(ld_mu) && isfinite(ld_near) && isfinite(ld_far),
          "log density is finite");
    CHECK(ld_mu > ld_near && ld_near > ld_far,
          "log density is higher at mu than far away");
}

static void test_kl_invariants(void)
{
    const size_t D = 8;
    const double c = 1.0;
    double mu_q[8], mu_p[8], shifted[8];
    fill_ball_point(mu_q, D, 0.20, 101u);
    fill_ball_point(mu_p, D, 0.30, 202u);
    for (size_t d = 0; d < D; d++) shifted[d] = mu_q[d] * 0.2;

    double kl_self = wubu_hvae_kl(c, mu_q, 0.15, mu_q, 0.15, D);
    CHECK(fabs(kl_self) < 1e-12, "KL(q||q) == 0");

    double kl_diff = wubu_hvae_kl(c, shifted, 0.15, mu_p, 0.30, D);
    CHECK(kl_diff > 0.0 && isfinite(kl_diff), "KL(q||p) > 0 for different distributions");

    double kl_wide = wubu_hvae_kl(c, mu_q, 0.40, mu_p, 0.30, D);
    double kl_narrow = wubu_hvae_kl(c, mu_q, 0.08, mu_p, 0.30, D);
    CHECK(kl_narrow > kl_wide, "sharper q gives larger KL");

    double prior_kl = wubu_hvae_kl_prior(c, mu_q, 0.15, D);
    double prior_ref = wubu_hvae_kl(c, mu_q, 0.15, (double[8]){0}, 1.0, D);
    CHECK(fabs(prior_kl - prior_ref) < 1e-9,
          "KL prior matches KL(mu_q,sigma||origin,1)");
}

static void test_bottleneck_gradient_finite_difference(void)
{
    const size_t T = 3, D = 5;
    const double c = 1.0, sigma = 0.05, weight = 0.5;
    const uint64_t seed = 4242ULL;
    float h0[T * D], w[T * D];
    for (size_t i = 0; i < T * D; i++) {
        h0[i] = (float)(0.4 * sin(0.37 * (double)i + 0.1));
        w[i] = (float)(0.1 * cos(0.23 * (double)i + 0.7));
    }
    double *mu = (double *)malloc(T * D * sizeof(double));
    double *vn = (double *)malloc(T * D * sizeof(double));
    double *mu2 = (double *)malloc(T * D * sizeof(double));
    double *vn2 = (double *)malloc(T * D * sizeof(double));
    float *hz = (float *)malloc(T * D * sizeof(float));
    float *dh = (float *)malloc(T * D * sizeof(float));
    if (!mu || !vn || !mu2 || !vn2 || !hz || !dh) {
        CHECK(0, "finite-difference buffers allocated");
        free(mu); free(vn); free(mu2); free(vn2); free(hz); free(dh);
        return;
    }
    memcpy(hz, h0, T * D * sizeof(float));
    double kl = wubu_ball_vae_forward(c, hz, T, D, sigma, seed, mu, vn, NULL);
    CHECK(isfinite(kl) && kl >= 0.0, "bottleneck forward KL is finite and nonnegative");
    memset(dh, 0, T * D * sizeof(float));
    wubu_ball_vae_backward(c, mu, vn, h0, T, D, sigma, weight, w, dh);

    double max_err = 0.0;
    const double eps = 1e-4;
    for (size_t i = 0; i < T * D; i++) {
        double loss_p = 0.0, loss_m = 0.0;
        for (int dir = 0; dir < 2; dir++) {
            float hx[T * D];
            memcpy(hx, h0, T * D * sizeof(float));
            hx[i] += (dir == 0) ? (float)eps : (float)-eps;
            double klx = wubu_ball_vae_forward(c, hx, T, D, sigma, seed, mu2, vn2, NULL);
            double dotp = 0.0;
            for (size_t k = 0; k < T * D; k++) dotp += (double)w[k] * (double)hx[k];
            double lx = dotp + weight * klx;
            if (dir == 0) loss_p = lx; else loss_m = lx;
        }
        double fd = (loss_p - loss_m) / (2.0 * eps);
        double err = fabs(fd - (double)dh[i]);
        if (err > max_err) max_err = err;
    }
    CHECK(max_err < 5e-3, "bottleneck hidden-state gradient matches central finite differences");
    free(mu); free(vn); free(mu2); free(vn2); free(hz); free(dh);
}

static double live_loss_with(const WuBuConfig *cfg, uint8_t *toks, size_t T,
                             double *g_out, double *max_bn2_out)
{
    WuBuModel m;
    memset(&m, 0, sizeof(m));
    if (wubu_init(&m, cfg, 777ULL) != 0) return NAN;
    double *g = (double *)calloc(m.n_params, sizeof(double));
    if (!g) { wubu_free(&m); return NAN; }
    double mb = 0.0;
    double loss = wubu_seq_forward_backward(&m, toks, T, g, &mb);
    if (g_out) memcpy(g_out, g, m.n_params * sizeof(double));
    if (max_bn2_out) *max_bn2_out = mb;
    free(g);
    wubu_free(&m);
    return loss;
}

static void test_live_model_ball_vae_wiring(void)
{
    WuBuConfig cfg = wubu_preset(WUBU_SCALE_TINY);
    CHECK(cfg.ball_vae_weight > 0.0f, "ball_vae_weight defaults ON");
    CHECK(cfg.ball_vae_sigma > 0.0f, "ball_vae_sigma defaults positive");
    uint8_t toks[8] = { 1, 2, 3, 4, 5, 6, 7, 8 };

    WuBuConfig off = cfg;
    off.ball_vae_weight = 0.0f;
    double mb_off = 0.0, mb_on = 0.0;
    double loss_off = live_loss_with(&off, toks, 8, NULL, &mb_off);
    double loss_on = live_loss_with(&cfg, toks, 8, NULL, &mb_on);
    CHECK(isfinite(loss_off) && isfinite(loss_on), "live forward_backward finite both arms");
    CHECK(isfinite(loss_on) && loss_on > 0.0, "live all-on loss positive");
    CHECK(fabs(loss_on - loss_off) > 1e-9, "live trainer consumes ball_vae_weight");
    CHECK(mb_on < 1.0 && mb_off < 1.0, "live VAE bottleneck leaves states on-ball");

    WuBuConfig sig = cfg;
    sig.ball_vae_sigma = 0.20f;
    double loss_sig = live_loss_with(&sig, toks, 8, NULL, NULL);
    CHECK(fabs(loss_sig - loss_on) > 1e-9, "live trainer consumes ball_vae_sigma");
}

static void test_eval_mean_deterministic(void)
{
    WuBuConfig cfg = wubu_preset(WUBU_SCALE_TINY);
    uint8_t toks[8] = { 1, 2, 3, 4, 5, 6, 7, 8 };
    WuBuModel m;
    memset(&m, 0, sizeof(m));
    if (wubu_init(&m, &cfg, 555ULL) != 0) {
        CHECK(0, "eval deterministic tiny model init");
        return;
    }
    double mb1 = 0.0, mb2 = 0.0;
    double l1 = wubu_seq_forward_backward(&m, toks, 8, NULL, &mb1);
    double l2 = wubu_seq_forward_backward(&m, toks, 8, NULL, &mb2);
    CHECK(isfinite(l1) && l1 == l2, "eval bottleneck mean is deterministic");
    CHECK(mb1 < 1.0 && mb1 == mb2, "eval bottleneck mean stays on ball");
    wubu_free(&m);

    WuBuConfig off = cfg;
    off.ball_vae_weight = 0.0f;
    WuBuModel m2;
    memset(&m2, 0, sizeof(m2));
    if (wubu_init(&m2, &off, 555ULL) != 0) {
        CHECK(0, "eval control tiny model init");
        return;
    }
    double l3 = wubu_seq_forward_backward(&m2, toks, 8, NULL, NULL);
    CHECK(fabs(l3 - l1) > 1e-9, "eval uses the bottleneck mean (weight 0 control differs)");
    wubu_free(&m2);
}

int main(void)
{
    test_samples_on_ball();
    test_samples_cluster_around_mu();
    test_sigma_controls_spread();
    test_log_density_ordering();
    test_kl_invariants();
    test_bottleneck_gradient_finite_difference();
    test_live_model_ball_vae_wiring();
    test_eval_mean_deterministic();
    printf("test_ball_vae: %d checks, %d failed\n", tests_run, tests_failed);
    return tests_failed ? 1 : 0;
}
