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

static uint64_t tmc_mix64(uint64_t z)
{
    z += 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static double tmc_normal(uint64_t seed, uint64_t idx)
{
    uint64_t s = seed ^ (idx * 0x9E3779B97F4A7C15ULL);
    uint64_t a = tmc_mix64(s);
    uint64_t b = tmc_mix64(s ^ 0xA5A5A5A5A5A5A5A5ULL);
    double u1 = ((double)(a >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    double u2 = (double)(b >> 11) * (1.0 / 9007199254740992.0);
    return sqrt(-2.0 * log(u1)) * cos(6.28318530717958647692 * u2);
}

/* Independent Monte-Carlo estimate of KL(N(uq,sq^2 I) || N(up,sp^2 I))
 * computed straight from the Gaussian log densities (no closed form). */
static double mc_kl_tangent(const double *uq, const double *up,
                            double sq, double sp, size_t d,
                            uint64_t seed, int nsamp)
{
    const double logq_const = -0.5 * (double)d * log(6.28318530717958647692 * sq * sq);
    const double logp_const = -0.5 * (double)d * log(6.28318530717958647692 * sp * sp);
    double acc = 0.0;
    for (int i = 0; i < nsamp; i++) {
        double lq = logq_const, lp = logp_const;
        for (size_t j = 0; j < d; j++) {
            double x = uq[j] + sq * tmc_normal(seed, (uint64_t)i * d + j);
            double dq = x - uq[j];
            double dp = x - up[j];
            lq -= 0.5 * dq * dq / (sq * sq);
            lp -= 0.5 * dp * dp / (sp * sp);
        }
        acc += (lq - lp);
    }
    return acc / (double)nsamp;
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

    /* Independent Monte-Carlo reference (computed from the Gaussian log
     * densities, not the closed-form expression) for KL and the prior KL. */
    {
        double uq[8], up[8], zero[8];
        memset(zero, 0, sizeof(zero));
        wubu_log_map_zero(c, mu_q, uq, D);
        wubu_log_map_zero(c, mu_p, up, D);

        double kl_ref = wubu_hvae_kl(c, mu_q, 0.15, mu_p, 0.30, D);
        double kl_mc = mc_kl_tangent(uq, up, 0.15, 0.30, D, 7777ULL, 20000);
        CHECK(fabs(kl_ref - kl_mc) < 0.05,
              "KL(q||p) matches independent Monte-Carlo reference");

        double prior_kl = wubu_hvae_kl_prior(c, mu_q, 0.15, D);
        double prior_mc = mc_kl_tangent(uq, zero, 0.15, 1.0, D, 8888ULL, 20000);
        CHECK(fabs(prior_kl - prior_mc) < 0.05,
              "KL prior matches independent Monte-Carlo reference");
    }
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

static double live_grad_loss(WuBuModel *m, const uint8_t *toks, size_t T,
                             double *g)
{
    memset(g, 0, m->n_params * sizeof(double));
    double mb = 0.0;
    return wubu_seq_forward_backward(m, toks, T, g, &mb);
}

/* The auxiliary objectives (entail-cone, ball InfoNCE, MTP) consume the
 * sampled latent z = exp_0(log_0(mu) + sigma*eps).  Their gradients wrt z must
 * pass through the VAE backward (exp_0/log_0) before reaching the pre-VAE
 * hidden state, so a finite difference over the final RMSNorm gain (which
 * enters the hidden state before the bottleneck) must match the analytic
 * gradient returned by the live trainer. */
static void test_live_vae_gradient_with_aux_paths(void)
{
    WuBuConfig cfg = wubu_preset(WUBU_SCALE_TINY);
    cfg.entail_cone_weight = 0.05f;
    cfg.ball_infonce_weight = 0.0f;
    cfg.ball_flow_weight = 0.0f;
    cfg.ball_vae_weight = 0.05f;
    cfg.ball_vae_sigma = 0.05f;
    cfg.mtp_steps = 2u;
    cfg.mtp_weight = 0.3f;

    static const char *src = "# P\n  child\n    subchild\n";
    uint8_t toks[64];
    size_t T = strlen(src);
    memcpy(toks, src, T);

    WuBuModel m;
    memset(&m, 0, sizeof(m));
    if (wubu_init(&m, &cfg, 4242ULL) != 0) {
        CHECK(0, "live VAE aux gradient tiny model init");
        return;
    }
    double *g = (double *)calloc(m.n_params, sizeof(double));
    if (!g) { CHECK(0, "live VAE aux gradient buffer"); wubu_free(&m); return; }

    double base = live_grad_loss(&m, toks, T, g);
    CHECK(isfinite(base) && base > 0.0, "live VAE aux forward loss finite");

    const size_t D = (size_t)m.cfg.d_model;
    const double eps = 1e-3;
    double ana[4];
    size_t idx[4];
    for (size_t k = 0; k < 4; k++) {
        idx[k] = m.off_ln_f + (k * 7u + 1u) % D;
        ana[k] = g[idx[k]];
    }
    double max_err = 0.0;
    for (size_t k = 0; k < 4; k++) {
        double orig = (double)m.params[idx[k]];
        m.params[idx[k]] = (float)(orig + eps);
        double lp = live_grad_loss(&m, toks, T, g);
        m.params[idx[k]] = (float)(orig - eps);
        double lm = live_grad_loss(&m, toks, T, g);
        m.params[idx[k]] = (float)orig;
        double fd = (lp - lm) / (2.0 * eps);
        double err = fabs(fd - ana[k]);
        if (err > max_err) max_err = err;
    }
    fprintf(stderr, "  live VAE aux gradient max FD err: %.6g\n", max_err);
    CHECK(max_err < 5e-3,
          "live gradient through VAE matches FD with entail+MTP aux paths");

    free(g);
    wubu_free(&m);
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
    CHECK(isnan(wubu_model_last_vae_log_density()),
          "live wrapped-normal log density is unset when bottleneck disabled");
    double loss_on = live_loss_with(&cfg, toks, 8, NULL, &mb_on);
    CHECK(isfinite(loss_off) && isfinite(loss_on), "live forward_backward finite both arms");
    CHECK(isfinite(loss_on) && loss_on > 0.0, "live all-on loss positive");
    CHECK(fabs(loss_on - loss_off) > 1e-9, "live trainer consumes ball_vae_weight");
    CHECK(mb_on < 1.0 && mb_off < 1.0, "live VAE bottleneck leaves states on-ball");
    CHECK(isfinite(wubu_model_last_vae_log_density()),
          "live trainer consumes wubu_hvae_log_density");

    WuBuConfig sig = cfg;
    sig.ball_vae_sigma = 0.20f;
    double loss_sig = live_loss_with(&sig, toks, 8, NULL, NULL);
    CHECK(fabs(loss_sig - loss_on) > 1e-9, "live trainer consumes ball_vae_sigma");
}

static void test_eval_mean_deterministic(void)
{
    WuBuConfig cfg = wubu_preset(WUBU_SCALE_TINY);
    uint8_t toks[8] = { 1, 2, 3, 4, 5, 6, 7, 8 };
    const size_t T = 8;
    const size_t D = (size_t)cfg.d_model;

    WuBuModel m;
    memset(&m, 0, sizeof(m));
    if (wubu_init(&m, &cfg, 555ULL) != 0) {
        CHECK(0, "eval deterministic tiny model init");
        return;
    }
    double mb1 = 0.0, mb2 = 0.0;
    double l1 = wubu_seq_forward_backward(&m, toks, T, NULL, &mb1);
    double l2 = wubu_seq_forward_backward(&m, toks, T, NULL, &mb2);
    CHECK(isfinite(l1) && l1 == l2, "eval bottleneck mean is deterministic");
    CHECK(mb1 < 1.0 && mb1 == mb2, "eval bottleneck mean stays on ball");
    CHECK(isfinite(wubu_model_last_vae_log_density()),
          "eval bottleneck mean computes wrapped-normal log density");
    {
        float saved_sigma = m.cfg.ball_vae_sigma;
        m.cfg.ball_vae_sigma = 0.5f;
        double l_sig = wubu_seq_forward_backward(&m, toks, T, NULL, NULL);
        m.cfg.ball_vae_sigma = saved_sigma;
        CHECK(l_sig == l1, "eval bottleneck mean does not depend on sigma");
    }
    wubu_free(&m);

    /* The eval hidden state must equal the ball projection of the VAE-off
     * hidden state (the deterministic bottleneck mean), not a sample. */
    WuBuConfig off = cfg;
    off.ball_vae_weight = 0.0f;
    WuBuModel m_on, m_off;
    memset(&m_on, 0, sizeof(m_on));
    memset(&m_off, 0, sizeof(m_off));
    if (wubu_init(&m_on, &cfg, 555ULL) != 0 ||
        wubu_init(&m_off, &off, 555ULL) != 0) {
        CHECK(0, "eval mean projection tiny model init");
        if (m_on.params) wubu_free(&m_on);
        if (m_off.params) wubu_free(&m_off);
        return;
    }
    float *h_on = (float *)malloc(T * D * sizeof(float));
    float *h_off = (float *)malloc(T * D * sizeof(float));
    if (!h_on || !h_off) {
        CHECK(0, "eval mean projection buffers");
        free(h_on); free(h_off);
        wubu_free(&m_on); wubu_free(&m_off);
        return;
    }
    int rc_on = wubu_seq_eval_hidden(&m_on, toks, T, h_on, T * D, NULL);
    int rc_off = wubu_seq_eval_hidden(&m_off, toks, T, h_off, T * D, NULL);
    CHECK(rc_on == 0 && rc_off == 0, "eval hidden accessor succeeds");
    double curv = wubu_layer_curvature(&m_on, 0u);
    double inv_sqrt_d = 1.0 / sqrt((double)D);
    double max_proj_err = 0.0;
    for (size_t t = 0; t < T; t++) {
        double *xr = (double *)malloc(D * sizeof(double));
        double *mu = (double *)malloc(D * sizeof(double));
        if (!xr || !mu) { free(xr); free(mu); continue; }
        for (size_t j = 0; j < D; j++)
            xr[j] = (double)h_off[t * D + j] * inv_sqrt_d;
        wubu_lorentz_project_to_ball(curv, xr, mu, D);
        for (size_t j = 0; j < D; j++) {
            double dev = fabs((double)h_on[t * D + j] - mu[j]);
            if (dev > max_proj_err) max_proj_err = dev;
        }
        free(xr); free(mu);
    }
    fprintf(stderr, "  eval mean projection max err: %.6g\n", max_proj_err);
    CHECK(max_proj_err < 1e-5,
          "eval hidden equals proj_ball(h/sqrt(D)) (bottleneck mean)");

    /* A reparameterized training sample with the same sigma is not the mean. */
    float *hz = (float *)malloc(T * D * sizeof(float));
    double *mu_o = (double *)malloc(T * D * sizeof(double));
    double *vn_o = (double *)malloc(T * D * sizeof(double));
    double sample_dev = 0.0;
    if (hz && mu_o && vn_o) {
        memcpy(hz, h_off, T * D * sizeof(float));
        double vkl = wubu_ball_vae_forward(curv, hz, T, D,
                                            (double)cfg.ball_vae_sigma, 12345ULL,
                                            mu_o, vn_o, NULL);
        (void)vkl;
        for (size_t i = 0; i < T * D; i++) {
            double dev = fabs((double)hz[i] - (double)h_on[i]);
            if (dev > sample_dev) sample_dev = dev;
        }
    }
    CHECK(sample_dev > 1e-5,
          "training reparameterization sample z differs from eval mean mu");
    free(hz); free(mu_o); free(vn_o);
    free(h_on); free(h_off);
    wubu_free(&m_on);
    wubu_free(&m_off);
}

int main(void)
{
    test_samples_on_ball();
    test_samples_cluster_around_mu();
    test_sigma_controls_spread();
    test_log_density_ordering();
    test_kl_invariants();
    test_bottleneck_gradient_finite_difference();
    test_live_vae_gradient_with_aux_paths();
    test_live_model_ball_vae_wiring();
    test_eval_mean_deterministic();
    printf("test_ball_vae: %d checks, %d failed\n", tests_run, tests_failed);
    return tests_failed ? 1 : 0;
}
