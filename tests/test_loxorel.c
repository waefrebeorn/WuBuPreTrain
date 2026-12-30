#include "wubu_loxorel.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_fail = 0;
static int g_pass = 0;

#define CHECK(cond, fmt, ...) do { \
    if (cond) { g_pass++; } \
    else { g_fail++; fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); } \
} while (0)

static uint64_t g_rng = 0x9E3779B97F4A7C15ULL;
static double frand_in(double lo, double hi)
{
    g_rng ^= g_rng >> 12;
    g_rng ^= g_rng << 25;
    g_rng ^= g_rng >> 27;
    const double u = (double)((g_rng * 0x2545F4914F6CDD1DULL) >> 11) * (1.0 / 9007199254740992.0);
    return lo + (hi - lo) * u;
}

static double rel_err(double a, double b)
{
    double d = fabs(a - b);
    double m = fmax(1.0, fmax(fabs(a), fabs(b)));
    return d / m;
}

static void fill_cfg_buffers(uint32_t H, uint32_t DH, double gamma,
                             double *g, double *eta, double *om,
                             double *eta_minus, double *eta_plus)
{
    const size_t m = DH / 2u;
    for (uint32_t h = 0; h < H; h++) {
        g[h] = gamma;
        for (size_t r = 0; r < m; r++) {
            const size_t idx = (size_t)h * m + r;
            eta[idx] = frand_in(-gamma, gamma);
            om[idx] = frand_in(-3.0, 3.0);
            eta_minus[idx] = frand_in(-gamma, 0.0);
            eta_plus[idx] = frand_in(0.0, gamma);
        }
    }
}

static void test_validate_fail_closed(void)
{
    double g[2] = {0.5, 0.5};
    double eta[4] = {0.1, -0.1, 0.05, -0.05};
    double om[4] = {1.0, 0.5, 0.25, 0.125};
    WuBuLoxoRelCfg cfg = {2u, 4u, 1e-3, g, eta, om};
    CHECK(wubu_loxorel_validate(&cfg) == 0, "valid config accepted");
    CHECK(wubu_loxorel_validate(NULL) < 0, "NULL cfg rejected");

    WuBuLoxoRelCfg bad = cfg;
    bad.d_head = 3u;
    CHECK(wubu_loxorel_validate(&bad) < 0, "odd d_head rejected");
    bad = cfg; bad.d_head = 0u;
    CHECK(wubu_loxorel_validate(&bad) < 0, "zero d_head rejected");
    bad = cfg; bad.eps_rel = 0.0;
    CHECK(wubu_loxorel_validate(&bad) < 0, "eps_rel == 0 rejected");
    bad = cfg; bad.eps_rel = -1e-3;
    CHECK(wubu_loxorel_validate(&bad) < 0, "eps_rel < 0 rejected");
    bad = cfg; bad.gamma = NULL;
    CHECK(wubu_loxorel_validate(&bad) < 0, "NULL gamma rejected");
    bad = cfg; bad.eta = NULL;
    CHECK(wubu_loxorel_validate(&bad) < 0, "NULL eta rejected");
    bad = cfg; bad.omega = NULL;
    CHECK(wubu_loxorel_validate(&bad) < 0, "NULL omega rejected");
    double gneg[2] = {-0.1, 0.5};
    bad = cfg; bad.gamma = gneg;
    CHECK(wubu_loxorel_validate(&bad) < 0, "negative gamma rejected");
    double ebad[4] = {0.6, 0.0, 0.0, 0.0};
    bad = cfg; bad.eta = ebad;
    CHECK(wubu_loxorel_validate(&bad) < 0, "|eta| > Gamma rejected");
    double g0[2] = {0.0, 0.0};
    double e0[4] = {0.0, 0.0, 0.0, 0.0};
    bad = cfg; bad.gamma = g0; bad.eta = e0;
    CHECK(wubu_loxorel_validate(&bad) == 0, "Gamma=eta=0 accepted");

    double out[4] = {9, 9, 9, 9};
    double k[4] = {1, 2, 3, 4};
    CHECK(wubu_loxorel_propagate(NULL, 0u, 1.0, k, out) < 0, "NULL cfg propagate fails");
    CHECK(wubu_loxorel_propagate(&cfg, 5u, 1.0, k, out) < 0, "head out of range fails");
    CHECK(wubu_loxorel_propagate(&cfg, 0u, 1.0, NULL, out) < 0, "NULL k fails");
    CHECK(wubu_loxorel_propagate(&cfg, 0u, 1.0, k, NULL) < 0, "NULL out fails");
    CHECK(wubu_loxorel_survival(NULL, 0u, 1.0, k) == 0.0, "NULL cfg survival 0");
    CHECK(wubu_loxorel_survival(&cfg, 0u, -1.0, k) == 0.0, "negative lag survival 0");
    CHECK(wubu_loxorel_validate(&cfg) == 0, "config still valid after failures");
}

static void test_passivity_and_eps(void)
{
    enum { H = 4, DH = 8, M = DH / 2 };
    double g[H], eta[H * M], om[H * M], em[H * M], ep[H * M];
    for (int trial = 0; trial < 20; trial++) {
        fill_cfg_buffers(H, DH, frand_in(0.001, 1.0), g, eta, om, em, ep);
        WuBuLoxoRelCfg cfg = {(uint32_t)H, (uint32_t)DH, frand_in(1e-4, 0.1), g, eta, om};
        double k[DH], out[DH], keps[DH];
        for (int j = 0; j < DH; j++) k[j] = frand_in(-2.0, 2.0);
        double k2 = 0.0;
        for (int j = 0; j < DH; j++) k2 += k[j] * k[j];
        const double eps = cfg.eps_rel;
        const uint32_t h = (uint32_t)(trial % H);
        const double lags[4] = {0.0, 0.5, 3.0, 25.0};
        for (int li = 0; li < 4; li++) {
            const double D = lags[li];
            CHECK(wubu_loxorel_propagate(&cfg, h, D, k, out) == 0, "propagate ok");
            double o2 = 0.0;
            for (int j = 0; j < DH; j++) o2 += out[j] * out[j];
            CHECK(o2 <= k2 * (1.0 + 1e-12) + 1e-15,
                  "passivity norm %.17g <= initial %.17g (D=%.2f)", o2, k2, D);
            const double K = wubu_loxorel_survival(&cfg, h, D, k);
            CHECK(isfinite(K) && K > 0.0, "K_rel finite positive");
            CHECK(wubu_loxorel_transport_key(&cfg, h, D, k, keps) == 0, "transport ok");
            double e2 = 0.0;
            for (int j = 0; j < DH; j++) e2 += keps[j] * keps[j];
            CHECK(e2 <= k2 + eps * eps + 1e-12,
                  "transported key norm %.17g <= ||k||^2+eps^2 %.17g", e2, k2 + eps * eps);
        }
    }
}

static void test_retarded(void)
{
    enum { DH = 4, M = DH / 2 };
    double g[1] = {0.7};
    double eta[M] = {0.2, -0.3};
    double om[M] = {1.3, 0.4};
    WuBuLoxoRelCfg cfg = {1u, (uint32_t)DH, 1e-3, g, eta, om};
    double k[DH] = {1.0, -2.0, 0.5, 0.25}, out[DH], keps[DH];
    CHECK(wubu_loxorel_propagate(&cfg, 0u, -1e-9, k, out) == 0, "negative lag ok");
    CHECK(out[0] == 0.0 && out[1] == 0.0 && out[2] == 0.0 && out[3] == 0.0,
          "negative lag propagator is zero");
    CHECK(wubu_loxorel_survival(&cfg, 0u, -0.5, k) == 0.0, "negative lag survival zero");
    CHECK(wubu_loxorel_transport_key(&cfg, 0u, -0.5, k, keps) == 0, "negative lag transport ok");
    CHECK(keps[0] == 0.0 && keps[1] == 0.0 && keps[2] == 0.0 && keps[3] == 0.0,
          "negative lag transported key is zero");

    /* Non-monotonic taus: only keys with tau_j <= tau_i contribute. */
    const double q[8] = {0.3, -0.1, 0.2, 0.5,  1.0, 1.0, 1.0, 1.0};
    const double kk[8] = {0.4, 0.2, -0.1, 0.3,  0.9, 0.9, 0.9, 0.9};
    const double vv[8] = {0.1, 0.2, 0.3, 0.4,  2.0, 2.0, 2.0, 2.0};
    const double taus[2] = {5.0, 3.0}; /* second key is in the future of first */
    double aout[8];
    CHECK(wubu_loxorel_attention_forward(&cfg, 0u, q, kk, vv, taus, 2u, 0.5, aout) == 0,
          "attention forward ok");
    CHECK(rel_err(aout[0], 0.1) < 1e-12 && rel_err(aout[1], 0.2) < 1e-12 &&
          rel_err(aout[2], 0.3) < 1e-12 && rel_err(aout[3], 0.4) < 1e-12,
          "future key ignored by retarded causal mask");
}

static void test_commutativity(void)
{
    enum { H = 1, DH = 6, M = DH / 2 };
    double g[H] = {0.4}, eta[M] = {0.15, -0.2, 0.05}, om[M] = {0.7, 1.9, -0.3};
    WuBuLoxoRelCfg cfg = {H, DH, 1e-3, g, eta, om};
    double k[DH], a[DH], b[DH], c[DH], d[DH];
    for (int j = 0; j < DH; j++) k[j] = frand_in(-1.5, 1.5);
    const double d1 = 0.7, d2 = 1.9;
    wubu_loxorel_propagate(&cfg, 0u, d1, k, a);
    wubu_loxorel_propagate(&cfg, 0u, d2, a, b);
    wubu_loxorel_propagate(&cfg, 0u, d1 + d2, k, c);
    for (int j = 0; j < DH; j++)
        CHECK(rel_err(b[j], c[j]) < 1e-12, "G(d2)G(d1) == G(d1+d2) (j=%d)", j);
    wubu_loxorel_propagate(&cfg, 0u, d2, k, a);
    wubu_loxorel_propagate(&cfg, 0u, d1, a, b);
    for (int j = 0; j < DH; j++)
        CHECK(rel_err(b[j], c[j]) < 1e-12, "G(d1)G(d2) == G(d1+d2) (j=%d)", j);
    /* Orthogonal planes commute: zero out all but one plane, apply both orders. */
    for (int j = 0; j < DH; j++) k[j] = 0.0;
    k[0] = 1.0; k[1] = 2.0;
    wubu_loxorel_propagate(&cfg, 0u, d1, k, a);
    wubu_loxorel_propagate(&cfg, 0u, d2, a, b);
    wubu_loxorel_propagate(&cfg, 0u, d1 + d2, k, c);
    for (int j = 0; j < DH; j++)
        CHECK(rel_err(b[j], c[j]) < 1e-12, "single-plane commute (j=%d)", j);
    (void)d;
}

static void test_limits(void)
{
    enum { H = 2, DH = 8, M = DH / 2 };
    double g[H], eta[H * M], om[H * M];
    for (int trial = 0; trial < 5; trial++) {
        for (int h = 0; h < H; h++) {
            g[h] = 0.35 + 0.1 * trial;
            for (int r = 0; r < M; r++) {
                eta[h * M + r] = 0.0;                      /* eta = 0 limit */
                om[h * M + r] = frand_in(-2.0, 2.0);
            }
        }
        WuBuLoxoRelCfg cfg = {H, DH, 1e-3, g, eta, om};
        double k[DH];
        for (int j = 0; j < DH; j++) k[j] = frand_in(-1.5, 1.5);
        const double D = 2.25;
        const double K = wubu_loxorel_survival(&cfg, 0u, D, k);
        CHECK(rel_err(K, exp(-g[0] * D)) < 1e-12,
              "eta=0 survival exact e^{-Gamma D}: got %.17g want %.17g", K, exp(-g[0] * D));
    }

    /* Omega = 0, eta = 0: pure isotropic decay (scalar e^{-Gamma D/2}). */
    double g0[1] = {0.6}, e0[M] = {0.0, 0.0, 0.0, 0.0}, o0[M] = {0.0, 0.0, 0.0, 0.0};
    WuBuLoxoRelCfg cdec = {1u, DH, 1e-3, g0, e0, o0};
    double k[DH];
    for (int j = 0; j < DH; j++) k[j] = frand_in(-1.5, 1.5);
    const double D = 1.75;
    double out[DH];
    wubu_loxorel_propagate(&cdec, 0u, D, k, out);
    const double sc = exp(-0.5 * g0[0] * D);
    for (int j = 0; j < DH; j++)
        CHECK(rel_err(out[j], sc * k[j]) < 1e-12, "Omega=0 eta=0 pure decay (j=%d)", j);
    CHECK(rel_err(wubu_loxorel_survival(&cdec, 0u, D, k), exp(-g0[0] * D)) < 1e-12,
          "pure decay survival e^{-Gamma D}");

    /* Gamma = 0, eta = 0: pure rotation, survival identically 1. */
    double g1[1] = {0.0};
    WuBuLoxoRelCfg crot = {1u, DH, 1e-3, g1, e0, o0};
    crot.omega = o0;
    for (int r = 0; r < M; r++) o0[r] = 0.3 + 0.4 * r;
    double a[DH], b[DH];
    wubu_loxorel_propagate(&crot, 0u, D, k, a);
    double k2 = 0.0, a2 = 0.0;
    for (int j = 0; j < DH; j++) { k2 += k[j] * k[j]; a2 += a[j] * a[j]; }
    CHECK(rel_err(a2, k2) < 1e-12, "pure rotation preserves norm");
    CHECK(rel_err(wubu_loxorel_survival(&crot, 0u, D, k), 1.0) < 1e-12,
          "pure rotation survival constant 1");
    wubu_loxorel_transport_key(&crot, 0u, D, k, b);
    double b2 = 0.0;
    for (int j = 0; j < DH; j++) b2 += b[j] * b[j];
    CHECK(rel_err(b2, k2) < 1e-12, "pure rotation transported key preserves norm");
}

static void test_eps_floor_at_zero_key(void)
{
    enum { DH = 6, M = DH / 2 };
    double g[1] = {0.5}, eta[M] = {0.2, 0.0, -0.1}, om[M] = {1.0, 0.5, 0.25};
    WuBuLoxoRelCfg cfg = {1u, DH, 0.01, g, eta, om};
    double k[DH] = {0, 0, 0, 0, 0, 0}, out[DH];
    const double K = wubu_loxorel_survival(&cfg, 0u, 2.0, k);
    CHECK(isfinite(K) && K > 0.0 && K < 1.0, "k=0 survival finite in (0,1)");
    CHECK(wubu_loxorel_transport_key(&cfg, 0u, 2.0, k, out) == 0, "k=0 transport ok");
    for (int j = 0; j < DH; j++) CHECK(out[j] == 0.0, "k=0 transported key exact zero");
    double tiny[DH] = {1e-12, -1e-12, 0, 0, 0, 0};
    for (int e = 0; e < 3; e++) {
        const double lagf = 1e-9 * pow(10.0, e);
        const double K2 = wubu_loxorel_survival(&cfg, 0u, lagf, tiny);
        CHECK(isfinite(K2) && K2 > 0.0, "C-infinity smoothing near k=0");
    }
}

static double attn_objective(const WuBuLoxoRelCfg *cfg, const double *q,
                             const double *k, const double *v,
                             const double *taus, size_t T, double beta,
                             const double *w, double *outbuf)
{
    wubu_loxorel_attention_forward(cfg, 0u, q, k, v, taus, T, beta, outbuf);
    double L = 0.0;
    for (size_t i = 0; i < T * (size_t)cfg->d_head; i++) L += w[i] * outbuf[i];
    return L;
}

static void test_attention_fd_gate(void)
{
    enum { DH = 4, M = DH / 2, T = 5 };
    double g[1] = {0.45}, eta[M] = {0.12, -0.18}, om[M] = {0.8, 1.4};
    WuBuLoxoRelCfg cfg = {1u, DH, 5e-3, g, eta, om};
    double q[T * DH], k[T * DH], v[T * DH], w[T * DH];
    double dq[T * DH], dk[T * DH], dv[T * DH], out[T * DH], alt[T * DH];
    double taus[T];
    for (size_t i = 0; i < T; i++) taus[i] = (double)i * 1.3;
    for (size_t i = 0; i < T * DH; i++) {
        q[i] = frand_in(-0.6, 0.6);
        k[i] = frand_in(-0.6, 0.6);
        v[i] = frand_in(-0.6, 0.6);
        w[i] = frand_in(-0.8, 0.8);
    }
    const double beta = 0.75;
    CHECK(wubu_loxorel_attention_forward(&cfg, 0u, q, k, v, taus, T, beta, out) == 0,
          "attention forward for FD");
    memset(dq, 0, sizeof(dq));
    memset(dk, 0, sizeof(dk));
    memset(dv, 0, sizeof(dv));
    CHECK(wubu_loxorel_attention_backward(&cfg, 0u, q, k, v, taus, T, beta, w,
                                          dq, dk, dv) == 0, "attention backward for FD");
    const double h = 1e-6;
    const double scale = fmax(1.0, fabs(attn_objective(&cfg, q, k, v, taus, T, beta, w, alt)));
    double max_err_q = 0.0, max_err_k = 0.0, max_err_v = 0.0;
    for (size_t i = 0; i < T * DH; i++) {
        double save = q[i];
        q[i] = save + h; double lp = attn_objective(&cfg, q, k, v, taus, T, beta, w, alt);
        q[i] = save - h; double lm = attn_objective(&cfg, q, k, v, taus, T, beta, w, alt);
        q[i] = save;
        double fd = (lp - lm) / (2.0 * h);
        max_err_q = fmax(max_err_q, fabs(fd - dq[i]));
        save = k[i];
        k[i] = save + h; lp = attn_objective(&cfg, q, k, v, taus, T, beta, w, alt);
        k[i] = save - h; lm = attn_objective(&cfg, q, k, v, taus, T, beta, w, alt);
        k[i] = save;
        fd = (lp - lm) / (2.0 * h);
        max_err_k = fmax(max_err_k, fabs(fd - dk[i]));
        save = v[i];
        v[i] = save + h; lp = attn_objective(&cfg, q, k, v, taus, T, beta, w, alt);
        v[i] = save - h; lm = attn_objective(&cfg, q, k, v, taus, T, beta, w, alt);
        v[i] = save;
        fd = (lp - lm) / (2.0 * h);
        max_err_v = fmax(max_err_v, fabs(fd - dv[i]));
    }
    CHECK(max_err_q / scale < 1e-6, "attention FD dq max rel err %.3e", max_err_q / scale);
    CHECK(max_err_k / scale < 1e-6, "attention FD dk max rel err %.3e", max_err_k / scale);
    CHECK(max_err_v / scale < 1e-6, "attention FD dv max rel err %.3e", max_err_v / scale);
}

static void test_sequence_fd_and_determinism(void)
{
    enum { H = 2, DH = 4, T = 4 };
    double g[H] = {0.3, 0.5}, eta[H * (DH / 2)], om[H * (DH / 2)];
    for (int r = 0; r < H * (DH / 2); r++) {
        eta[r] = frand_in(-0.1, 0.1);
        om[r] = frand_in(-2.0, 2.0);
    }
    WuBuLoxoRelCfg cfg = {(uint32_t)H, (uint32_t)DH, 1e-3, g, eta, om};
    float x[T * H * DH], out1[T * H * DH], out2[T * H * DH], dy[T * H * DH];
    float dx[T * H * DH];
    for (size_t i = 0; i < T * H * DH; i++) {
        x[i] = (float)frand_in(-0.7, 0.7);
        dy[i] = (float)frand_in(-0.7, 0.7);
    }
    const double beta = 0.6;
    CHECK(wubu_loxorel_sequence_forward(&cfg, beta, x, T, 0u, out1) == 0, "seq forward ok");
    CHECK(wubu_loxorel_sequence_forward(&cfg, beta, x, T, 0u, out2) == 0, "seq forward repeat");
    CHECK(memcmp(out1, out2, sizeof(out1)) == 0, "sequence forward deterministic");

    memset(dx, 0, sizeof(dx));
    CHECK(wubu_loxorel_sequence_backward(&cfg, beta, x, T, 0u, dy, dx) == 0,
          "seq backward ok");
    float dx2[T * H * DH];
    memset(dx2, 0, sizeof(dx2));
    CHECK(wubu_loxorel_sequence_backward(&cfg, beta, x, T, 0u, dy, dx2) == 0,
          "seq backward repeat");
    CHECK(memcmp(dx, dx2, sizeof(dx)) == 0, "sequence backward deterministic");

    /* Objective L = sum dy * out : compare analytic dx to central FD. */
    const float h = 1e-3f;
    const double scale = 1.0;
    double max_err = 0.0;
    for (size_t i = 0; i < T * H * DH; i++) {
        float save = x[i];
        x[i] = save + h;
        wubu_loxorel_sequence_forward(&cfg, beta, x, T, 0u, out1);
        double lp = 0.0;
        for (size_t j = 0; j < T * H * DH; j++) lp += (double)dy[j] * (double)out1[j];
        x[i] = save - h;
        wubu_loxorel_sequence_forward(&cfg, beta, x, T, 0u, out2);
        double lm = 0.0;
        for (size_t j = 0; j < T * H * DH; j++) lm += (double)dy[j] * (double)out2[j];
        x[i] = save;
        double fd = (lp - lm) / (2.0 * (double)h);
        max_err = fmax(max_err, fabs(fd - (double)dx[i]));
    }
    CHECK(max_err / scale < 5e-3, "sequence FD max abs err %.3e", max_err);
}

static void test_sequence_fail_closed(void)
{
    enum { H = 1, DH = 4, T = 2 };
    double g[1] = {0.3}, eta[2] = {0.0, 0.0}, om[2] = {1.0, 0.5};
    WuBuLoxoRelCfg cfg = {1u, DH, 1e-3, g, eta, om};
    float x[T * H * DH] = {1, 2, 3, 4, 5, 6, 7, 8};
    float out[T * H * DH];
    for (size_t i = 0; i < T * H * DH; i++) out[i] = 123.0f;
    CHECK(wubu_loxorel_sequence_forward(&cfg, 0.5, NULL, T, 0u, out) < 0, "NULL x rejected");
    CHECK(wubu_loxorel_sequence_forward(&cfg, 0.5, x, T, 0u, NULL) < 0, "NULL out rejected");
    CHECK(wubu_loxorel_sequence_forward(&cfg, 0.5, x, 0u, 0u, out) < 0, "T=0 rejected");
    CHECK(out[0] == 123.0f, "fail-closed leaves output untouched");
    CHECK(wubu_loxorel_sequence_forward(NULL, 0.5, x, T, 0u, out) < 0, "NULL cfg rejected");
    float k[4] = {1, 2, 3, 4}, o[4];
    CHECK(wubu_loxorel_step_forward(&cfg, 0.5, x, 0u, H, DH, o) < 0, "step count=0 rejected");
    CHECK(wubu_loxorel_step_forward(&cfg, 0.5, x, T, 2u, DH, o) < 0, "step shape mismatch rejected");
    (void)k;
}

int main(void)
{
    test_validate_fail_closed();
    test_passivity_and_eps();
    test_retarded();
    test_commutativity();
    test_limits();
    test_eps_floor_at_zero_key();
    test_attention_fd_gate();
    test_sequence_fd_and_determinism();
    test_sequence_fail_closed();
    printf("test_loxorel: pass=%d fail=%d\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
