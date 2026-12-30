#include "wubu_llb.h"
#include "wubu_space.h"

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

static unsigned long long g_rng = 0x9E3779B97F4A7C15ULL;
static double frand_in(double lo, double hi)
{
    g_rng ^= g_rng >> 12;
    g_rng ^= g_rng << 25;
    g_rng ^= g_rng >> 27;
    double u = (double)((g_rng * 0x2545F4914F6CDD1DULL) >> 11) * (1.0 / 9007199254740992.0);
    return lo + (hi - lo) * u;
}

static double rel_err(double a, double b)
{
    double m = fmax(1.0, fmax(fabs(a), fabs(b)));
    return fabs(a - b) / m;
}

static double dotp(const double *a, const double *b, size_t n)
{
    double s = 0.0;
    for (size_t i = 0; i < n; i++) s += a[i] * b[i];
    return s;
}

static double norm2(const double *a, size_t n) { return dotp(a, a, n); }

static void fill_ball(const double *dir, double target_purity, double c,
                      double *out, size_t n)
{
    double n2 = norm2(dir, n);
    double scale = sqrt(target_purity / c / (n2 > 1e-30 ? n2 : 1.0));
    for (size_t i = 0; i < n; i++) out[i] = dir[i] * scale;
}

static WuBuLlbParams default_params(double c)
{
    WuBuLlbParams p;
    p.c_h = c;
    p.lambda_anc = WUBU_LLB_LAMBDA_ANC_DEF;
    p.gamma_h = WUBU_LLB_GAMMA_H_DEF;
    p.r_omega = 0.37;
    p.dt = 1.0;
    p.vtilde_max = WUBU_LLB_VTILDE_MAX_DEF;
    p.m_e2 = WUBU_LLB_M_E2_INIT;
    p.lambda_par = WUBU_LLB_LAMBDA_PAR_DEF;
    p.e_cap = WUBU_LLB_E_CAP_DEF;
    p.q_max = WUBU_LLB_Q_MAX_DEF;
    return p;
}

/* Loss for FD: L = dot(gx, x_out) + dot(gread, readout). */
static double llb_loss(const WuBuLlbParams *p,
                       const double *x0, const double *x1, const double *F,
                       const double *gx, const double *gread, size_t n)
{
    double xo[64], ro[64];
    if (wubu_llb_step_forward(p, x0, x1, F, xo, ro, n) != 0) return NAN;
    return dotp(gx, xo, n) + dotp(gread, ro, n);
}

static void test_validation_fail_closed(void)
{
    const size_t n = 8;
    WuBuLlbParams p = default_params(0.45);
    double x0[8], x1[8], F[8], xo[8], ro[8];
    for (size_t i = 0; i < n; i++) { x0[i] = 0.1; x1[i] = 0.05 * (double)(i + 1); F[i] = 0.2; }
    CHECK(wubu_llb_step_forward(&p, x0, x1, F, xo, ro, n) == 0, "valid forward accepted");
    CHECK(wubu_llb_step_forward(NULL, x0, x1, F, xo, ro, n) < 0, "NULL p rejected");
    CHECK(wubu_llb_step_forward(&p, NULL, x1, F, xo, ro, n) < 0, "NULL x0 rejected");
    CHECK(wubu_llb_step_forward(&p, x0, NULL, F, xo, ro, n) < 0, "NULL x1 rejected");
    CHECK(wubu_llb_step_forward(&p, x0, x1, NULL, xo, ro, n) < 0, "NULL F rejected");
    CHECK(wubu_llb_step_forward(&p, x0, x1, F, NULL, ro, n) < 0, "NULL x_out rejected");
    CHECK(wubu_llb_step_forward(&p, x0, x1, F, xo, NULL, n) < 0, "NULL readout rejected");
    CHECK(wubu_llb_step_forward(&p, x0, x1, F, xo, ro, 0) < 0, "dh=0 rejected");
    WuBuLlbParams bad = p;
    bad.c_h = 0.0;
    CHECK(wubu_llb_step_forward(&bad, x0, x1, F, xo, ro, n) < 0, "c=0 rejected");
    bad = p; bad.lambda_par = 0.0;
    CHECK(wubu_llb_step_forward(&bad, x0, x1, F, xo, ro, n) < 0, "lambda_par=0 rejected");
    bad = p; bad.q_max = 1.0;
    CHECK(wubu_llb_step_forward(&bad, x0, x1, F, xo, ro, n) < 0, "q_max=1 rejected");
    double out[8];
    for (size_t i = 0; i < n; i++) out[i] = 0.0;
    fill_ball(x0, 1.1, p.c_h, out, n);
    CHECK(wubu_llb_step_forward(&p, out, x1, F, xo, ro, n) < 0, "x0 outside ball rejected");
    fill_ball(x1, 1.1, p.c_h, out, n);
    CHECK(wubu_llb_step_forward(&p, x0, out, F, xo, ro, n) < 0, "x1 outside ball rejected");
    CHECK(wubu_llb_step_backward(&p, NULL, x1, F, xo, ro, NULL, NULL, NULL, NULL, n) < 0,
          "backward NULL x0 rejected");
}

static void test_invariants_and_limits(void)
{
    const size_t n = 16;
    WuBuLlbParams p = default_params(0.45);
    double x0[16], x1[16], F[16], xo[16], ro[16];
    for (size_t i = 0; i < n; i++) {
        x0[i] = frand_in(-0.2, 0.2);
        x1[i] = frand_in(-0.2, 0.2);
        F[i] = frand_in(-1.0, 1.0);
    }
    CHECK(wubu_llb_step_forward(&p, x0, x1, F, xo, ro, n) == 0, "random forward accepted");
    CHECK(p.c_h * norm2(xo, n) < p.q_max, "strict interior trapping q < q_max");
    double rn = sqrt(norm2(ro, n));
    CHECK(isfinite(rn) && rn >= 0.0, "log readout finite");

    double xo2[16], ro2[16], xo3[16], ro3[16];
    WuBuLlbParams p0 = p;
    p0.lambda_anc = 0.0;
    WuBuLlbParams p1 = p;
    p1.lambda_anc = 1.0;
    /* When x1 == x0 the anchor correction (-x1) (+) x0 vanishes. */
    CHECK(wubu_llb_step_forward(&p0, x0, x0, F, xo2, ro2, n) == 0, "anchor-off case runs");
    CHECK(wubu_llb_step_forward(&p1, x0, x0, F, xo3, ro3, n) == 0, "anchor-on case runs");
    double maxdiff = 0.0;
    for (size_t i = 0; i < n; i++) {
        maxdiff = fmax(maxdiff, fabs(xo2[i] - xo3[i]));
        maxdiff = fmax(maxdiff, fabs(ro2[i] - ro3[i]));
    }
    CHECK(maxdiff < 1e-12, "anchor vanishes at x1=x0 (diff=%.3e)", maxdiff);

    /* Log map small-radius Taylor branch must stay finite (no 0/0). */
    double tiny0[8] = {0}, tiny1[8] = {0}, tinyF[8] = {0}, tx[8], tro[8];
    tiny1[0] = 1e-8;
    WuBuLlbParams pt = default_params(0.45);
    CHECK(wubu_llb_step_forward(&pt, tiny0, tiny1, tinyF, tx, tro, 8) == 0,
          "tiny radius forward accepted");
    int tiny_finite = 1;
    for (size_t i = 0; i < 8; i++)
        if (!isfinite(tro[i])) tiny_finite = 0;
    CHECK(tiny_finite, "tiny-radius readout finite");

    /* L16 safety net must pull an interior-but-high-purity state below q_max. */
    WuBuLlbParams ps = default_params(0.45);
    ps.m_e2 = 0.25;
    ps.lambda_par = 0.01;
    ps.lambda_anc = 0.0;
    double hi0[4], hi1[4], hiF[4] = {0}, hxo[4], hro[4];
    for (size_t i = 0; i < 4; i++) { hi0[i] = 1.0; hi1[i] = 1.0; }
    fill_ball(hi0, 0.98, ps.c_h, hi0, 4);
    memcpy(hi1, hi0, sizeof(hi0));
    CHECK(wubu_llb_step_forward(&ps, hi0, hi1, hiF, hxo, hro, 4) == 0,
          "high-purity forward accepted");
    CHECK(ps.c_h * norm2(hxo, 4) < ps.q_max, "L16 safety net confines q < q_max");

    /* Denom positivity / non-interior checks. */
    double badx[4] = {10.0, 0.0, 0.0, 0.0};
    CHECK(wubu_llb_step_forward(&ps, badx, hi1, hiF, hxo, hro, 4) < 0,
          "non-interior Möbius input rejected");

    /* Determinism. */
    double xa[16], ra[16], xb[16], rb[16];
    CHECK(wubu_llb_step_forward(&p, x0, x1, F, xa, ra, n) == 0, "det run 1");
    CHECK(wubu_llb_step_forward(&p, x0, x1, F, xb, rb, n) == 0, "det run 2");
    double dd = 0.0;
    for (size_t i = 0; i < n; i++) dd = fmax(dd, fabs(xa[i] - xb[i]) + fabs(ra[i] - rb[i]));
    CHECK(dd == 0.0, "bitwise determinism");
}

static void test_fd_gradients(void)
{
    const size_t n = 8;
    WuBuLlbParams p = default_params(0.55);
    p.lambda_anc = 0.31;
    p.gamma_h = 1.27;
    p.r_omega = 0.63;
    p.dt = 0.83;
    p.vtilde_max = 0.37;
    p.m_e2 = 0.42;
    p.lambda_par = 0.19;
    p.e_cap = 3.7;
    p.q_max = 0.88;

    double x0[8], x1[8], F[8], gx[8], gr[8];
    for (size_t i = 0; i < n; i++) {
        x0[i] = frand_in(-0.25, 0.25);
        x1[i] = frand_in(-0.25, 0.25);
        F[i] = frand_in(-0.8, 0.8);
        gx[i] = frand_in(-1.0, 1.0);
        gr[i] = frand_in(-1.0, 1.0);
    }
    double dx0[8], dx1[8], dF[8];
    WuBuLlbGradParams g;
    CHECK(wubu_llb_step_backward(&p, x0, x1, F, gx, gr, dx0, dx1, dF, &g, n) == 0,
          "backward accepted");

    const double eps = 1e-6;
    double max_vecerr = 0.0, max_e0 = 0.0, max_e1 = 0.0, max_eF = 0.0;
    for (size_t i = 0; i < n; i++) {
        double e0[8], e1[8], eF[8];
        memcpy(e0, x0, sizeof(x0)); memcpy(e1, x1, sizeof(x1)); memcpy(eF, F, sizeof(F));
        double p0 = e0[i], p1 = e1[i], pF = eF[i];
        e0[i] = p0 + eps; double lp = llb_loss(&p, e0, e1, eF, gx, gr, n);
        e0[i] = p0 - eps; double lm = llb_loss(&p, e0, e1, eF, gx, gr, n);
        e0[i] = p0;
        double num = (lp - lm) / (2.0 * eps);
        { double ee = rel_err(dx0[i], num); max_e0 = fmax(max_e0, ee); max_vecerr = fmax(max_vecerr, ee); }

        e1[i] = p1 + eps; lp = llb_loss(&p, e0, e1, eF, gx, gr, n);
        e1[i] = p1 - eps; lm = llb_loss(&p, e0, e1, eF, gx, gr, n);
        e1[i] = p1;
        num = (lp - lm) / (2.0 * eps);
        { double ee = rel_err(dx1[i], num); max_e1 = fmax(max_e1, ee); max_vecerr = fmax(max_vecerr, ee); }

        eF[i] = pF + eps; lp = llb_loss(&p, e0, e1, eF, gx, gr, n);
        eF[i] = pF - eps; lm = llb_loss(&p, e0, e1, eF, gx, gr, n);
        eF[i] = pF;
        num = (lp - lm) / (2.0 * eps);
        { double ee = rel_err(dF[i], num); max_eF = fmax(max_eF, ee); max_vecerr = fmax(max_vecerr, ee); }
    }
    CHECK(max_vecerr < 2e-5, "vector FD grads (x0,x1,F) max rel err %.3e (e0=%.3e e1=%.3e eF=%.3e)", max_vecerr, max_e0, max_e1, max_eF);

    for (int k = 0; k < 10; k++) {
        WuBuLlbParams pp = p, pm = p;
        double analytic = 0.0;
        double cur = 0.0;
        switch (k) {
            case 0: cur = p.c_h; pp.c_h = cur + eps; pm.c_h = cur - eps; analytic = g.d_c_h; break;
            case 1: cur = p.lambda_anc; pp.lambda_anc = cur + eps; pm.lambda_anc = cur - eps; analytic = g.d_lambda_anc; break;
            case 2: cur = p.gamma_h; pp.gamma_h = cur + eps; pm.gamma_h = cur - eps; analytic = g.d_gamma_h; break;
            case 3: cur = p.r_omega; pp.r_omega = cur + eps; pm.r_omega = cur - eps; analytic = g.d_r_omega; break;
            case 4: cur = p.dt; pp.dt = cur + eps; pm.dt = cur - eps; analytic = g.d_dt; break;
            case 5: cur = p.vtilde_max; pp.vtilde_max = cur + eps; pm.vtilde_max = cur - eps; analytic = g.d_vtilde_max; break;
            case 6: cur = p.m_e2; pp.m_e2 = cur + eps; pm.m_e2 = cur - eps; analytic = g.d_m_e2; break;
            case 7: cur = p.lambda_par; pp.lambda_par = cur + eps; pm.lambda_par = cur - eps; analytic = g.d_lambda_par; break;
            case 8: cur = p.e_cap; pp.e_cap = cur + eps; pm.e_cap = cur - eps; analytic = g.d_e_cap; break;
            default: cur = p.q_max; pp.q_max = cur + eps; pm.q_max = cur - eps; analytic = g.d_q_max; break;
        }
        (void)cur;
        double lp = llb_loss(&pp, x0, x1, F, gx, gr, n);
        double lm = llb_loss(&pm, x0, x1, F, gx, gr, n);
        double num = (lp - lm) / (2.0 * eps);
        double e = rel_err(analytic, num);
        CHECK(e < 2e-5, "scalar FD idx %d rel err %.3e (analytic %.6g num %.6g)",
              k, e, analytic, num);
    }
}

static void test_raw_maps(void)
{
    CHECK(fabs(wubu_llb_softplus(0.0) - log(2.0)) < 1e-12, "softplus(0)=ln2");
    CHECK(wubu_llb_softplus(-40.0) > 0.0, "softplus negative positive");
    double raw[3] = {0.0, 0.0, 0.0};
    double s = wubu_llb_softmax_head(raw, 3, 1);
    CHECK(fabs(s - 1.0 / 3.0) < 1e-12, "softmax equal heads");
    double me = wubu_llb_m_e2_from_raw(0.0);
    CHECK(fabs(me - 0.5 * (WUBU_LLB_M_E2_MIN + WUBU_LLB_M_E2_MAX)) < 1e-12,
          "m_e2 midpoint init");
    double a[8], b[8];
    CHECK(wubu_llb_anchor_stem(0.45, WUBU_LLB_STEM_R0_DEF, WUBU_LLB_Q_MAX_DEF, a, 8) == 0,
          "stem anchor accepted");
    CHECK(0.45 * norm2(a, 8) < WUBU_LLB_Q_MAX_DEF, "stem anchor interior");
    CHECK(wubu_llb_anchor_stem(0.0, 0.75, 0.90, b, 8) < 0, "stem anchor bad c rejected");
}

int main(void)
{
    test_validation_fail_closed();
    test_invariants_and_limits();
    test_fd_gradients();
    test_raw_maps();
    printf("test_llb: pass=%d fail=%d\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
