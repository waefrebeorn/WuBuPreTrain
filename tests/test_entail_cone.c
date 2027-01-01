/*
 * test_entail_cone.c -- deterministic regression test for the GAP-D030
 * Poincare entailment-cone auxiliary loss.
 *
 * Covers the WuBuMath wubu_entail2 contract:
 *   - aperture in (0, pi/2] for interior parents
 *   - inward child is entailed, far off-axis child is not
 *   - loss for the entailed child is lower than the off-axis child
 *   - analytic gradients match central finite differences
 *   - parent/child spans are recovered from document structure
 *   - the config default is enabled and the live trainer's aux loss is active
 */
#include "wubu_model.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, fmt, ...)                                                  \
    do {                                                                       \
        if (cond) {                                                            \
            g_pass++;                                                          \
        } else {                                                               \
            g_fail++;                                                          \
            fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__,     \
                    ##__VA_ARGS__);                                            \
        }                                                                      \
    } while (0)

static void test_contract(void)
{
    enum { D = 8 };
    float parent[D], inward[D], offaxis[D];
    memset(parent, 0, sizeof(parent));
    memset(inward, 0, sizeof(inward));
    memset(offaxis, 0, sizeof(offaxis));
    parent[0] = 0.4f;          /* norm 0.4 */
    inward[0] = 0.16f;         /* 0.4 * parent, straight inward */
    offaxis[1] = 0.4f;         /* orthogonal direction at the same norm */
    const double c = 1.0;

    double ap = wubu_entail_cone_aperture_f64(c, parent, D);
    CHECK(ap > 0.0 && ap <= 1.57079632679489661923,
          "aperture out of (0, pi/2]: %.9f", ap);
    CHECK(wubu_entail_cone_entailed_f64(c, 0.0, parent, inward, D) == 1,
          "inward child must be entailed");
    CHECK(wubu_entail_cone_entailed_f64(c, 0.0, parent, offaxis, D) == 0,
          "far off-axis child must not be entailed");
    CHECK(wubu_entail_cone_entailed_f64(c, 0.5, parent, inward, D) == 1,
          "inward child must be entailed at explicit aperture 0.5");
    CHECK(wubu_entail_cone_entailed_f64(c, 0.5, parent, offaxis, D) == 0,
          "off-axis child must not be entailed at explicit aperture 0.5");

    double l_in = wubu_entail_cone_pair_loss_grad(c, 0.0, D, parent, inward, NULL, NULL);
    double l_off = wubu_entail_cone_pair_loss_grad(c, 0.0, D, parent, offaxis, NULL, NULL);
    CHECK(l_in == 0.0, "entailed child loss must be zero (got %.9g)", l_in);
    CHECK(l_off > 0.0 && l_in < l_off,
          "entailed child loss %.9g must be lower than off-axis %.9g", l_in, l_off);
}

static void test_gradients(void)
{
    enum { D = 4 };
    float parent[D] = { 0.30f, 0.12f, -0.05f, 0.03f };
    float child[D]  = { -0.10f, 0.28f, 0.06f, -0.02f };
    const double c = 1.0;
    const double aperture = 0.35;
    float gp[D], gc[D];
    double base = wubu_entail_cone_pair_loss_grad(c, aperture, D, parent, child, gp, gc);
    CHECK(base > 0.0, "FD fixture must have a positive violation");
    const double h = 2e-3;
    double max_err_p = 0.0, max_err_c = 0.0;
    for (int i = 0; i < D; i++) {
        float p_plus[D], p_minus[D], c_plus[D], c_minus[D];
        memcpy(p_plus, parent, sizeof(parent));
        memcpy(p_minus, parent, sizeof(parent));
        memcpy(c_plus, child, sizeof(child));
        memcpy(c_minus, child, sizeof(child));
        p_plus[i] += (float)h;
        p_minus[i] -= (float)h;
        c_plus[i] += (float)h;
        c_minus[i] -= (float)h;
        double lp = wubu_entail_cone_pair_loss_grad(c, aperture, D, p_plus, child, NULL, NULL);
        double lm = wubu_entail_cone_pair_loss_grad(c, aperture, D, p_minus, child, NULL, NULL);
        double fd_p = (lp - lm) / (2.0 * h);
        double lcp = wubu_entail_cone_pair_loss_grad(c, aperture, D, parent, c_plus, NULL, NULL);
        double lcm = wubu_entail_cone_pair_loss_grad(c, aperture, D, parent, c_minus, NULL, NULL);
        double fd_c = (lcp - lcm) / (2.0 * h);
        double ep = fabs(fd_p - (double)gp[i]);
        double ec = fabs(fd_c - (double)gc[i]);
        if (ep > max_err_p) max_err_p = ep;
        if (ec > max_err_c) max_err_c = ec;
    }
    CHECK(max_err_p < 2e-2, "parent FD mismatch max_err=%.6g", max_err_p);
    CHECK(max_err_c < 2e-2, "child FD mismatch max_err=%.6g", max_err_c);
}

static void test_hierarchy_spans(void)
{
    const char *doc = "# Root\n## Child A\n  - item one\n  - item two\n## Child B\nplain line\n";
    uint32_t ps[16], pe[16], cs[16], ce[16];
    size_t np = wubu_hierarchy_span_pairs((const uint8_t *)doc, strlen(doc),
                                          ps, pe, cs, ce, 16u);
    CHECK(np >= 3u, "expected structured pairs, got %zu", np);
    int saw_root = 0, saw_item = 0;
    for (size_t i = 0; i < np; i++) {
        size_t pl = (size_t)(pe[i] - ps[i]);
        size_t cl = (size_t)(ce[i] - cs[i]);
        const char *p = doc + ps[i], *ch = doc + cs[i];
        if (pl >= 4u && memcmp(p, "Root", 4u) == 0 &&
            cl >= 7u && memcmp(ch, "Child A", 7u) == 0) saw_root = 1;
        if (pl >= 7u && memcmp(p, "Child A", 7u) == 0 &&
            cl >= 4u && memcmp(ch, "item", 4u) == 0) saw_item = 1;
    }
    CHECK(saw_root, "missing Root -> Child A hierarchy pair");
    CHECK(saw_item, "missing Child A -> item hierarchy pair");
}

static void test_config_and_live_path(void)
{
    WuBuConfig cfg = wubu_preset(WUBU_SCALE_TINY);
    CHECK(cfg.entail_cone_weight > 0.0f, "entail cone weight must be ON by default");
    CHECK(cfg.entail_cone_aperture > 0.0f &&
          cfg.entail_cone_aperture <= 1.5707964f,
          "entail cone aperture default out of range");

    const char *doc = "# Root\n## Child A\n  - item one\n  - item two\n## Child B\nplain line\n";
    size_t n = strlen(doc);
    if (n < 3u) return;
    size_t T = n - 1u;
    if (T > (size_t)cfg.ctx_len) T = (size_t)cfg.ctx_len;
    if (T < 2u) return;

    WuBuModel m;
    if (wubu_init(&m, &cfg, 42u) != 0) {
        CHECK(0, "tiny model init failed");
        return;
    }
    double *grad_ce = (double *)calloc(m.n_params, sizeof(double));
    double *grad_aux = (double *)calloc(m.n_params, sizeof(double));
    if (!grad_ce || !grad_aux) {
        free(grad_ce); free(grad_aux);
        wubu_free(&m);
        CHECK(0, "gradient allocation failed");
        return;
    }
    m.cfg.entail_cone_weight = 0.0f;
    double loss_ce = wubu_seq_forward_backward(&m, (const uint8_t *)doc, T, grad_ce, NULL);
    m.cfg.entail_cone_weight = 1.0f;
    m.cfg.entail_cone_aperture = 0.25f;
    double loss_aux = wubu_seq_forward_backward(&m, (const uint8_t *)doc, T, grad_aux, NULL);
    CHECK(isfinite(loss_ce), "CE loss must be finite (got %.9g)", loss_ce);
    CHECK(isfinite(loss_aux), "aux loss must be finite (got %.9g)", loss_aux);
    CHECK(loss_aux >= loss_ce, "aux term must not reduce the loss (%.9g vs %.9g)",
          loss_aux, loss_ce);
    double diff = 0.0;
    for (size_t i = 0; i < m.n_params; i++) {
        if (!isfinite(grad_aux[i])) {
            CHECK(0, "aux gradient non-finite at %zu", i);
            break;
        }
        diff += fabs(grad_aux[i] - grad_ce[i]);
    }
    CHECK(diff > 0.0, "aux loss must change the gradient");
    free(grad_ce);
    free(grad_aux);
    wubu_free(&m);
}

int main(void)
{
    test_contract();
    test_gradients();
    test_hierarchy_spans();
    test_config_and_live_path();
    printf("RESULT pass=%d fail=%d\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}