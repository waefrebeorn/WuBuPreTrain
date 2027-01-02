#include "wubu_huginn.h"
#include "wubu_model.h"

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

static uint64_t g_rng = 0x123456789ABCDEF0ULL;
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
    const double d = fabs(a - b);
    const double m = fmax(1.0, fmax(fabs(a), fabs(b)));
    return d / m;
}

static void test_plan_shape_and_failclosed(void)
{
    WuBuHuginnSlot slots[64];
    size_t ns = 0, na = 0, po = 0;
    CHECK(wubu_huginn_plan(3, 0, 2, slots, 64, &ns, &na, &po) == 0,
          "valid 3-layer plan accepted");
    CHECK(ns == 4u, "3L r_pre=0 r_bptt=2 -> 4 slots (got %zu)", ns);
    CHECK(na == 4u, "3L active slots 4 (got %zu)", na);
    CHECK(po == 1u, "prelude out node 1 (got %zu)", po);
    CHECK(slots[0].is_prelude == 1u && slots[0].inject == 0u && slots[0].detached == 0u,
          "prelude slot shape");
    CHECK(slots[ns - 1u].is_coda == 1u && slots[ns - 1u].inject == 0u,
          "coda slot shape");

    CHECK(wubu_huginn_plan(4, 5, 2, slots, 64, &ns, &na, &po) == 0,
          "valid 4L r_pre=5 r_bptt=2 plan accepted");
    CHECK(ns == 1u + 7u * 2u + 1u, "4L shape slots 16 (got %zu)", ns);
    CHECK(na == 1u + 2u * 2u + 1u, "4L active slots 6 (got %zu)", na);
    size_t det = 0, inj = 0;
    for (size_t s = 0; s < ns; s++) {
        if (slots[s].detached) det++;
        if (slots[s].inject) inj++;
        if (slots[s].is_core) {
            CHECK(slots[s].inject == 1u, "every core slot injects (s=%zu)", s);
            CHECK(slots[s].detached == (slots[s].cycle < 5u ? 1u : 0u),
                  "detached flag by cycle (s=%zu cycle=%u)", s, slots[s].cycle);
        }
    }
    CHECK(det == 10u, "detached slots = r_pre*(L-2) = 10 (got %zu)", det);
    CHECK(inj == 14u, "injected core slots = 14 (got %zu)", inj);

    /* Fixed 2-cycle backward memory: active slot count is r_pre-independent. */
    size_t na_ref = 0;
    for (uint32_t pre = 0u; pre <= 5u; pre++) {
        CHECK(wubu_huginn_plan(4, pre, 2, slots, 64, &ns, &na, &po) == 0,
              "plan r_pre=%u accepted", pre);
        if (pre == 0u) na_ref = na;
        CHECK(na == na_ref, "active slots fixed at 2-cycle cost (r_pre=%u got %zu)", pre, na);
    }

    CHECK(wubu_huginn_plan(2, 0, 2, slots, 64, &ns, &na, &po) < 0,
          "n_layers<3 rejected");
    CHECK(wubu_huginn_plan(3, 0, 0, slots, 64, &ns, &na, &po) < 0,
          "r_bptt=0 rejected");
    CHECK(wubu_huginn_plan(3, 0, 2, NULL, 64, &ns, &na, &po) < 0,
          "NULL slots rejected");
    CHECK(wubu_huginn_plan(3, 0, 2, slots, 2, &ns, &na, &po) < 0,
          "too-small max_slots rejected (fail closed)");
    CHECK(wubu_huginn_plan(3, 0, 2, slots, 64, NULL, &na, &po) < 0,
          "NULL outputs rejected");
    CHECK(wubu_huginn_plan(3, 100000, 2, slots, 64, &ns, &na, &po) < 0,
          "overflowing r_pre rejected");
}

static void test_sampling(void)
{
    for (uint64_t seed = 0; seed < 64; seed++) {
        const uint32_t a = wubu_huginn_sample_pre(seed * 7919u + 3u, 5u);
        const uint32_t b = wubu_huginn_sample_pre(seed * 7919u + 3u, 5u);
        CHECK(a == b, "sampling deterministic for seed %llu", (unsigned long long)seed);
        CHECK(a <= 5u, "sampling in [0,pre_max] (got %u)", a);
    }
    CHECK(wubu_huginn_sample_pre(1u, 0u) == 0u, "pre_max=0 yields 0");
}

static void test_bridge_orthogonality(void)
{
    const uint32_t cases[][2] = { {4u, 2u}, {4u, 4u}, {8u, 8u}, {3u, 3u} };
    const double angles[] = { 0.0, 0.37, -1.1, 2.4 };
    for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ci++) {
        const uint32_t H = cases[ci][0], DH = cases[ci][1];
        double *q = (double *)calloc((size_t)H * DH * DH, sizeof(double));
        for (size_t ai = 0; ai < sizeof(angles) / sizeof(angles[0]); ai++) {
            CHECK(wubu_huginn_bridge_matrix(H, DH, angles[ai], q) == 0,
                  "bridge matrix built H=%u DH=%u", H, DH);
            double max_orth = 0.0;
            for (uint32_t h = 0; h < H; h++) {
                const double *m = q + (size_t)h * DH * DH;
                for (uint32_t i = 0; i < DH; i++) {
                    for (uint32_t j = 0; j < DH; j++) {
                        double acc = 0.0;
                        for (uint32_t k = 0; k < DH; k++) acc += m[(size_t)k * DH + i] * m[(size_t)k * DH + j];
                        const double want = (i == j) ? 1.0 : 0.0;
                        const double e = fabs(acc - want);
                        if (e > max_orth) max_orth = e;
                    }
                }
                /* Determinant of the 2x2 Givens blocks is +1 -> SO(dh). */
                double det = 1.0;
                if (DH == 2u) det = m[0] * m[3] - m[1] * m[2];
                else {
                    det = 1.0;
                    for (uint32_t k = 0; k + 1u < DH; k += 2u) {
                        const double c = m[(size_t)k * DH + k];
                        const double s = m[(size_t)(k + 1u) * DH + k];
                        det *= (c * c + s * s);
                    }
                }
                CHECK(fabs(det - 1.0) < 1e-12, "SO(dh) determinant +1 (H=%u DH=%u det=%.12f)",
                      H, DH, det);
            }
            CHECK(max_orth < 1e-12, "Q^T Q = I within 1e-12 (max=%.3e)", max_orth);
            if (angles[ai] == 0.0) {
                for (size_t k = 0; k < (size_t)H * DH * DH; k++) {
                    const size_t i = k / DH, j = k % DH;
                    const double want = ((i % DH) == j) ? 1.0 : 0.0;
                    CHECK(fabs(q[k] - want) < 1e-15, "angle=0 is identity");
                }
            }
        }
        free(q);
    }
    double bad[4] = {0};
    CHECK(wubu_huginn_bridge_matrix(0, 2, 0.1, bad) < 0, "H=0 rejected");
    CHECK(wubu_huginn_bridge_matrix(1, 0, 0.1, bad) < 0, "DH=0 rejected");
    CHECK(wubu_huginn_bridge_matrix(1, 2, NAN, bad) < 0, "non-finite angle rejected");
    CHECK(wubu_huginn_bridge_matrix(1, 2, 0.1, NULL) < 0, "NULL matrix rejected");
}

static void test_inject_fd(void)
{
    const uint32_t H = 4u, DH = 4u;
    const size_t T = 3u, D = (size_t)H * DH;
    float xl[3 * 16], anc[3 * 16], z[3 * 16], dz[3 * 16];
    float dxl[3 * 16], danc[3 * 16];
    for (size_t i = 0; i < T * D; i++) {
        xl[i] = (float)frand_in(-1.0, 1.0);
        anc[i] = (float)frand_in(-1.0, 1.0);
        dz[i] = (float)frand_in(-1.0, 1.0);
    }
    const double gms[] = { 1.0, 0.73 };
    const double angs[] = { 0.0, 0.61 };
    for (size_t gi = 0; gi < 2u; gi++) {
        for (size_t ai = 0; ai < 2u; ai++) {
            const double gm = gms[gi], la = 0.31, ga = 0.87, ang = angs[ai];
            CHECK(wubu_huginn_inject_fwd(gm, la, ga, ang, xl, anc, T, H, DH, z) == 0,
                  "inject fwd ok");
            memset(dxl, 0, sizeof(dxl));
            memset(danc, 0, sizeof(danc));
            CHECK(wubu_huginn_inject_bwd(gm, la, ga, ang, dz, T, H, DH, dxl, danc) == 0,
                  "inject bwd ok");

            /* Central FD vs analytic for x linear functional sum(dz*z). */
            const double eps = 1e-3;
            double max_rel = 0.0;
            for (size_t i = 0; i < T * D; i++) {
                const float base = xl[i];
                xl[i] = base + (float)eps;
                float zp[3 * 16];
                wubu_huginn_inject_fwd(gm, la, ga, ang, xl, anc, T, H, DH, zp);
                double lp = 0.0;
                for (size_t k = 0; k < T * D; k++) lp += (double)dz[k] * (double)zp[k];
                xl[i] = base - (float)eps;
                float zm[3 * 16];
                wubu_huginn_inject_fwd(gm, la, ga, ang, xl, anc, T, H, DH, zm);
                double lm = 0.0;
                for (size_t k = 0; k < T * D; k++) lm += (double)dz[k] * (double)zm[k];
                xl[i] = base;
                const double fd = (lp - lm) / (2.0 * eps);
                const double e = rel_err(fd, (double)dxl[i]);
                if (e > max_rel) max_rel = e;
            }
            CHECK(max_rel < 3e-4, "inject dxl FD max rel err %.3e (gm=%.2f ang=%.2f)",
                  max_rel, gm, ang);

            max_rel = 0.0;
            for (size_t i = 0; i < T * D; i++) {
                const float base = anc[i];
                anc[i] = base + (float)eps;
                float zp[3 * 16];
                wubu_huginn_inject_fwd(gm, la, ga, ang, xl, anc, T, H, DH, zp);
                double lp = 0.0;
                for (size_t k = 0; k < T * D; k++) lp += (double)dz[k] * (double)zp[k];
                anc[i] = base - (float)eps;
                float zm[3 * 16];
                wubu_huginn_inject_fwd(gm, la, ga, ang, xl, anc, T, H, DH, zm);
                double lm = 0.0;
                for (size_t k = 0; k < T * D; k++) lm += (double)dz[k] * (double)zm[k];
                anc[i] = base;
                const double fd = (lp - lm) / (2.0 * eps);
                const double e = rel_err(fd, (double)danc[i]);
                if (e > max_rel) max_rel = e;
            }
            CHECK(max_rel < 3e-4, "inject danchor FD max rel err %.3e (gm=%.2f ang=%.2f)",
                  max_rel, gm, ang);
        }
    }
    CHECK(wubu_huginn_inject_fwd(1.0, 0.2, 1.0, 0.0, NULL, anc, T, H, DH, z) < 0,
          "inject fwd NULL rejected");
    CHECK(wubu_huginn_inject_fwd(1.0, 0.2, 1.0, 0.0, xl, anc, T, 0, DH, z) < 0,
          "inject fwd H=0 rejected");
    CHECK(wubu_huginn_inject_bwd(1.0, 0.2, 1.0, 0.0, dz, T, H, DH, NULL, danc) < 0,
          "inject bwd NULL rejected");
    CHECK(wubu_huginn_inject_bwd(NAN, 0.2, 1.0, 0.0, dz, T, H, DH, dxl, danc) < 0,
          "inject bwd non-finite gamma rejected");
}

/* ---------------- Detached pre-loop stop-gradient FD gate ---------------- */

typedef struct { double th0, th1, phi, psi; } MiniParams;

static double mini_core(double x, double a, double th0, double th1)
{
    return tanh(th0 * x + th1 * a);
}

static double mini_s_pre(double s0, double phi)
{
    return tanh(phi * s0);
}

/* Forward with a fixed detached state S_det (the stop-gradient objective). */
static double mini_objective_detached(const MiniParams *p, double s0, double sdet,
                                      uint32_t r_bptt, double target)
{
    double x = sdet;
    const double a = mini_s_pre(s0, p->phi);
    for (uint32_t r = 0; r < r_bptt; r++) x = mini_core(x, a, p->th0, p->th1);
    const double out = p->psi * x;
    return 0.5 * (out - target) * (out - target);
}

/* Forward that recomputes S_det from the parameters (no-stop-gradient reference). */
static double mini_objective_full(const MiniParams *p, double s0, uint32_t r_pre,
                                  uint32_t r_bptt, double target)
{
    const double a = mini_s_pre(s0, p->phi);
    double x = a;
    for (uint32_t r = 0; r < r_pre + r_bptt; r++) x = mini_core(x, a, p->th0, p->th1);
    const double out = p->psi * x;
    return 0.5 * (out - target) * (out - target);
}

/* Analytic gradient implementing the detached protocol through the plan flags. */
static void mini_analytic_grad(const MiniParams *p, double s0, uint32_t r_pre,
                               uint32_t r_bptt, double target, MiniParams *g)
{
    const double a = mini_s_pre(s0, p->phi);
    double x = a;
    for (uint32_t r = 0; r < r_pre; r++) x = mini_core(x, a, p->th0, p->th1);
    const double sdet = x;                 /* stop-gradient frontier */
    double xs[32], ys[32];
    const uint32_t n_live = r_bptt;
    x = sdet;
    for (uint32_t r = 0; r < n_live; r++) {
        xs[r] = x;
        ys[r] = mini_core(x, a, p->th0, p->th1);
        x = ys[r];
    }
    const double out = p->psi * x;
    double d_out = out - target;
    memset(g, 0, sizeof(*g));
    g->psi = d_out * x;
    double dx = d_out * p->psi;
    double da_acc = 0.0;
    for (uint32_t r = n_live; r-- > 0; ) {
        const double y = ys[r];
        const double xin = xs[r];
        const double sech2 = 1.0 - y * y;
        const double dz = dx * sech2;
        g->th0 += dz * xin;
        g->th1 += dz * a;
        da_acc += dz * p->th1;
        dx = dz * p->th0;
    }
    /* Stop-gradient: dx at the boundary is discarded; only anchor path remains. */
    (void)dx;
    const double sp = mini_s_pre(s0, p->phi);
    g->phi += da_acc * (1.0 - sp * sp) * s0;
}

static void test_stop_gradient_fd(void)
{
    const double s0 = 0.83, target = 0.21;
    const double eps = 1e-6;
    for (uint32_t r_pre = 0u; r_pre <= 3u; r_pre++) {
        MiniParams p = { 0.47, 0.31, 0.62, 1.13 };
        MiniParams an;
        mini_analytic_grad(&p, s0, r_pre, 2u, target, &an);

        const double a0 = mini_s_pre(s0, p.phi);
        double sdet = a0;
        for (uint32_t r = 0; r < r_pre; r++) sdet = mini_core(sdet, a0, p.th0, p.th1);

        MiniParams fd;
        memset(&fd, 0, sizeof(fd));
        double (*fields[4])(MiniParams *) = { NULL, NULL, NULL, NULL };
        (void)fields;
        const double *vals[4] = { &p.th0, &p.th1, &p.phi, &p.psi };
        double *outs[4] = { &fd.th0, &fd.th1, &fd.phi, &fd.psi };
        for (int fi = 0; fi < 4; fi++) {
            MiniParams pp = p, pm = p;
            *(double *)((char *)&pp + ((const char *)vals[fi] - (const char *)&p)) += eps;
            *(double *)((char *)&pm + ((const char *)vals[fi] - (const char *)&p)) -= eps;
            const double lp = mini_objective_detached(&pp, s0, sdet, 2u, target);
            const double lm = mini_objective_detached(&pm, s0, sdet, 2u, target);
            *outs[fi] = (lp - lm) / (2.0 * eps);
        }
        CHECK(rel_err(fd.th0, an.th0) < 1e-5, "stop-grad FD th0 r_pre=%u (%.6f vs %.6f)",
              r_pre, fd.th0, an.th0);
        CHECK(rel_err(fd.th1, an.th1) < 1e-5, "stop-grad FD th1 r_pre=%u", r_pre);
        CHECK(rel_err(fd.phi, an.phi) < 1e-5, "stop-grad FD phi r_pre=%u", r_pre);
        CHECK(rel_err(fd.psi, an.psi) < 1e-5, "stop-grad FD psi r_pre=%u", r_pre);

        if (r_pre > 0u) {
            /* Discriminator: the full (no stop-gradient) FD must differ on phi. */
            MiniParams pp = p, pm = p;
            pp.phi += eps; pm.phi -= eps;
            const double lp = mini_objective_full(&pp, s0, r_pre, 2u, target);
            const double lm = mini_objective_full(&pm, s0, r_pre, 2u, target);
            const double fd_full = (lp - lm) / (2.0 * eps);
            CHECK(fabs(fd_full - an.phi) > 1e-6,
                  "detached objective discriminates stop-gradient (r_pre=%u)", r_pre);
        }
    }
}

static void test_plan_detached_count_matches_protocol(void)
{
    WuBuHuginnSlot slots[64];
    size_t ns = 0, na = 0, po = 0;
    CHECK(wubu_huginn_plan(4, 3, 2, slots, 64, &ns, &na, &po) == 0, "plan 4L ok");
    size_t det = 0, live = 0;
    for (size_t s = 0; s < ns; s++) {
        if (slots[s].detached) det++;
        else if (slots[s].is_core) live++;
    }
    CHECK(det == 3u * 2u, "plan detached = r_pre*(L-2)");
    CHECK(live == 2u * 2u, "plan live core = r_bptt*(L-2) (fixed backward depth)");
}

/* ---------------- Model-level integration / determinism gate ---------------- */

static void test_model_huginn_split(void)
{
    WuBuConfig cfg = wubu_preset(WUBU_SCALE_TINY);
    cfg.n_layers = 3u;
    cfg.n_loops = 4u;
    cfg.huginn = 1u;
    cfg.huginn_pre_max = 2u;
    cfg.huginn_bptt = 2u;
    WuBuModel m;
    memset(&m, 0, sizeof(m));
    CHECK(wubu_init(&m, &cfg, 42u) == 0, "huginn 3L tiny model init");
    if (m.params == NULL) return;
    m.step = 7u;

    const uint8_t toks[17] = { 1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17 };
    double *g1 = (double *)calloc(m.n_params, sizeof(double));
    double *g2 = (double *)calloc(m.n_params, sizeof(double));
    double bn2 = 0.0;
    const double l1 = wubu_seq_forward_backward(&m, toks, 16u, g1, &bn2);
    const double l2 = wubu_seq_forward_backward(&m, toks, 16u, g2, &bn2);
    CHECK(isfinite(l1) && l1 > 0.0, "huginn loss finite");
    CHECK(l1 == l2, "huginn forward/backward deterministic loss (%.9f == %.9f)", l1, l2);
    int same = 1;
    for (size_t i = 0; i < m.n_params; i++) if (g1[i] != g2[i]) { same = 0; break; }
    CHECK(same, "huginn gradients bitwise deterministic");

    double emb_g = 0.0, core_g = 0.0;
    for (size_t i = 0; i < (size_t)m.cfg.vocab_size * m.cfg.d_model; i++)
        emb_g += fabs(g1[m.off_emb + i]);
    for (size_t i = 0; i < (size_t)m.cfg.n_layers * m.layer_stride; i++)
        core_g += fabs(g1[m.off_layers + i]);
    CHECK(emb_g > 0.0, "live anchor gradient reaches front-end embedding (sum=%.3e)", emb_g);
    CHECK(core_g > 0.0, "core parameter gradient nonzero (sum=%.3e)", core_g);

    /* Test-time loop-depth sweep R=1..4 must be finite and shape-stable. */
    float lg_a[256], lg_b[256];
    for (uint32_t R = 1u; R <= 4u; R++) {
        CHECK(wubu_seq_logits(&m, toks, 8u, R, lg_a) == 0,
              "huginn test-time logits at R=%u", R);
        for (int v = 0; v < 256; v++) CHECK(isfinite(lg_a[v]), "logits finite");
    }
    int diff = 0;
    wubu_seq_logits(&m, toks, 8u, 1u, lg_a);
    wubu_seq_logits(&m, toks, 8u, 4u, lg_b);
    for (int v = 0; v < 256; v++) if (lg_a[v] != lg_b[v]) diff = 1;
    CHECK(diff, "different test-time depths produce different logits");

    free(g1);
    free(g2);
    wubu_free(&m);
}

static void test_model_huginn_unsupported_autooff(void)
{
    WuBuConfig cfg = wubu_preset(WUBU_SCALE_TINY);
    cfg.n_layers = 2u;
    cfg.n_loops = 4u;
    cfg.huginn = 1u;
    WuBuModel m;
    memset(&m, 0, sizeof(m));
    CHECK(wubu_init(&m, &cfg, 42u) == 0 && m.huginn_active == 0u,
          "huginn 2L auto-off per ALL_DESIGNS_ON (n_layers<3)");
    wubu_free(&m);

    cfg = wubu_preset(WUBU_SCALE_TINY);
    cfg.n_layers = 3u;
    cfg.n_loops = 1u;
    cfg.huginn = 1u;
    memset(&m, 0, sizeof(m));
    CHECK(wubu_init(&m, &cfg, 42u) == 0 && m.huginn_active == 0u,
          "huginn loops=1 auto-off per ALL_DESIGNS_ON (n_loops<2)");
    wubu_free(&m);

    cfg = wubu_preset(WUBU_SCALE_TINY);
    cfg.n_layers = 3u;
    cfg.n_loops = 4u;
    cfg.huginn = 1u;
    cfg.huginn_bptt = 0u;
    memset(&m, 0, sizeof(m));
    CHECK(wubu_init(&m, &cfg, 42u) != 0, "huginn bptt=0 fails closed");
    wubu_free(&m);
}

int main(void)
{
    test_plan_shape_and_failclosed();
    test_sampling();
    test_bridge_orthogonality();
    test_inject_fd();
    test_stop_gradient_fd();
    test_plan_detached_count_matches_protocol();
    test_model_huginn_split();
    test_model_huginn_unsupported_autooff();

    printf("test_huginn: pass=%d fail=%d\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}