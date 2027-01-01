/*
 * test_wubu_geo_audit.c -- Deterministic C11 tests for the live WuBuMath
 * geometry invariant audit (include/wubu_geo_audit.h).
 */
#include "wubu_geo_audit.h"
#include "wubu_riemann_opt.h"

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

static double quad_obj(const double *x, size_t d, void *ctx)
{
    const double *t = (const double *)ctx;
    double s = 0.0;
    for (size_t i = 0; i < d; i++) {
        double e = x[i] - t[i];
        s += e * e;
    }
    return 0.5 * s;
}

typedef struct {
    const double *target;
    double scale;
} ScaledQuadCtx;

static double scaled_quad_obj(const double *x, size_t d, void *ctx)
{
    const ScaledQuadCtx *q = (const ScaledQuadCtx *)ctx;
    double s = 0.0;
    for (size_t i = 0; i < d; i++) {
        double e = x[i] - q->target[i];
        s += e * e;
    }
    return 0.5 * q->scale * s;
}

static void test_default_audit_passes(void)
{
    WuBuGeoAuditCfg cfg;
    wubu_geo_audit_cfg_default(&cfg);
    CHECK(cfg.enabled == 1, "geo audit cfg is enabled by default");
    CHECK(cfg.tol > 0.0, "geo audit default tolerance comes from config");
    cfg.enabled = 1;
    cfg.curvature = 1.0;
    cfg.dim = 4u;
    WuBuGeoAuditResult res;
    int rc = wubu_geo_audit_run(&cfg, &res);
    CHECK(rc == 0, "default geo audit should pass");
    CHECK(res.failures == 0u, "default geo audit must have zero failures");
    CHECK(res.checks > 0u, "geo audit must execute checks");
    CHECK(res.max_rel_err <= cfg.tol, "geo audit max_rel_err within tol");
    printf("[audit] c=%.3f dim=%u checks=%u failures=%u max=%.3e\n",
           cfg.curvature, cfg.dim, res.checks, res.failures,
           res.max_rel_err);
}

static void test_curvature_and_dim_sweep(void)
{
    const double curvs[3] = {0.25, 1.0, 2.0};
    const uint32_t dims[3] = {2u, 4u, 8u};
    for (int ci = 0; ci < 3; ci++) {
        for (int di = 0; di < 3; di++) {
            WuBuGeoAuditCfg cfg;
            wubu_geo_audit_cfg_default(&cfg);
            cfg.enabled = 1;
            cfg.curvature = curvs[ci];
            cfg.dim = dims[di];
            cfg.tol = 1e-4;
            WuBuGeoAuditResult res;
            int rc = wubu_geo_audit_run(&cfg, &res);
            CHECK(rc == 0 && res.failures == 0u,
                  "geo audit sweep should pass");
        }
    }
}

static void test_boundary_adjacent_and_determinism(void)
{
    WuBuGeoAuditCfg cfg;
    wubu_geo_audit_cfg_default(&cfg);
    cfg.enabled = 1;
    cfg.probe_radius = 0.99;
    cfg.tol = 1e-4;
    WuBuGeoAuditResult a, b;
    int rca = wubu_geo_audit_run(&cfg, &a);
    int rcb = wubu_geo_audit_run(&cfg, &b);
    CHECK(rca == 0 && rcb == 0, "boundary-adjacent probes should pass");
    CHECK(a.max_rel_err == b.max_rel_err && a.checks == b.checks &&
          a.failures == b.failures, "geo audit must be deterministic");
}

static void test_tight_tolerance_fails(void)
{
    WuBuGeoAuditCfg cfg;
    wubu_geo_audit_cfg_default(&cfg);
    cfg.enabled = 1;
    cfg.tol = 1e-14;
    WuBuGeoAuditResult res;
    int rc = wubu_geo_audit_run(&cfg, &res);
    CHECK(rc == 1, "impossibly tight tolerance must fail closed");
    CHECK(res.failures > 0u, "tight tolerance must report failures");
    CHECK(res.max_rel_err > cfg.tol, "reported error must exceed tight tol");
}

static void mutated_egrad_map(double c, const double *x,
                              const double *euc_grad, double *g_riem, size_t d)
{
    wubu_riem_riemannian_grad(c, x, euc_grad, g_riem, d);
    for (size_t i = 0; i < d; i++) g_riem[i] *= 2.0;
}

static void test_mutation_is_rejected_through_audit(void)
{
    WuBuGeoAuditCfg cfg;
    wubu_geo_audit_cfg_default(&cfg);
    cfg.enabled = 1;
    cfg.dim = 4u;
    cfg.tol = 1e-4;

    WuBuGeoAuditResult good;
    int rc_good = wubu_geo_audit_run(&cfg, &good);
    CHECK(rc_good == 0 && good.failures == 0u,
          "unmutated production gradient passes the audit");

    cfg.grad_fn = mutated_egrad_map;
    WuBuGeoAuditResult bad;
    int rc_bad = wubu_geo_audit_run(&cfg, &bad);
    CHECK(rc_bad == 1, "mutated gradient map must be rejected by the audit");
    CHECK(bad.failures > 0u, "mutated gradient map must report failures");
    CHECK(bad.egrad_rel_err > cfg.tol,
          "mutated gradient error must exceed tol");
}

static void test_fd_relative_normalization(void)
{
    const size_t d = 4u;
    double x[4] = {1.0, 1.0, 1.0, 1.0};
    double target[4] = {0.0, 0.0, 0.0, 0.0};
    ScaledQuadCtx ctx = { target, 1.0 };
    double ref[4] = {1.0, 1.0, 1.0, 1.0};
    double err_good = wubu_geo_audit_fd_grad_rel_err(
        x, ref, d, 1e-6, scaled_quad_obj, &ctx);
    CHECK(isfinite(err_good) && err_good < 1e-6,
          "exact FD gradient has zero relative error");

    /* A 1.5e-4 single-component error divided by the old L2 norm (2.0)
     * hid under tol 1e-4; matched max-component normalization must catch it. */
    ref[0] += 1.5e-4;
    double err_bad = wubu_geo_audit_fd_grad_rel_err(
        x, ref, d, 1e-6, scaled_quad_obj, &ctx);
    CHECK(err_bad > 1e-4,
          "single bad component must exceed tol under matched normalization");

    double ref_s[4] = {10.0, 10.0, 10.0, 10.0};
    ref_s[0] += 1.5e-3;
    ScaledQuadCtx ctx_s = { target, 10.0 };
    double err_scaled = wubu_geo_audit_fd_grad_rel_err(
        x, ref_s, d, 1e-6, scaled_quad_obj, &ctx_s);
    CHECK(fabs(err_scaled - err_bad) < 1e-6,
          "relative FD error is invariant under shared objective scaling");
}

static void test_every_zero_means_every_step(void)
{
    CHECK(wubu_geo_audit_due(1u, 0u, 1u) == 1,
          "every=0 must run on step 1");
    CHECK(wubu_geo_audit_due(1u, 0u, 7u) == 1,
          "every=0 must run on every step");
    CHECK(wubu_geo_audit_due(1u, 3u, 1u) == 0,
          "every=3 must skip step 1");
    CHECK(wubu_geo_audit_due(1u, 3u, 3u) == 1,
          "every=3 must run on step 3");
    CHECK(wubu_geo_audit_due(0u, 0u, 1u) == 0,
          "disabled audit must never run");
}

static void test_fd_helpers_are_wired(void)
{
    const double c = 1.0;
    const size_t d = 4u;
    double x[4] = {0.20, -0.10, 0.05, 0.02};
    double target[4] = {0.1, 0.2, -0.1, 0.0};
    double euc[4];
    double g_riem[4];
    for (size_t i = 0; i < d; i++) euc[i] = x[i] - target[i];
    wubu_riem_riemannian_grad(c, x, euc, g_riem, d);
    double fdg = wubu_riem_fd_gradient_check(x, euc, d, 1e-6, quad_obj,
                                             target);
    CHECK(isfinite(fdg) && fdg < 1e-6, "fd gradient check is wired and exact");
    double dir[4] = {0.5, -0.5, 0.5, -0.5};
    double fdd = wubu_riem_fd_directional_check(c, x, g_riem, dir, d, 1e-6,
                                                quad_obj, target);
    CHECK(isfinite(fdd) && fdd < 1e-6, "fd directional check is wired");
}

static void test_json_record(void)
{
    WuBuGeoAuditCfg cfg;
    wubu_geo_audit_cfg_default(&cfg);
    cfg.enabled = 1;
    WuBuGeoAuditResult res;
    (void)wubu_geo_audit_run(&cfg, &res);
    FILE *fp = tmpfile();
    CHECK(fp != NULL, "tmpfile for json record");
    if (!fp) return;
    int rc = wubu_geo_audit_write_json(fp, 7u, &cfg, &res);
    CHECK(rc == 0, "json record written");
    fseek(fp, 0, SEEK_SET);
    char buf[1024];
    size_t n = fread(buf, 1, sizeof(buf) - 1u, fp);
    buf[n] = '\0';
    fclose(fp);
    CHECK(strstr(buf, "\"event\":\"geo_audit\"") != NULL,
          "json record names the event");
    CHECK(strstr(buf, "\"failures\":0") != NULL,
          "json record reports zero failures");
}

int main(void)
{
    printf("[test_wubu_geo_audit]\n");
    test_default_audit_passes();
    test_curvature_and_dim_sweep();
    test_boundary_adjacent_and_determinism();
    test_tight_tolerance_fails();
    test_mutation_is_rejected_through_audit();
    test_fd_relative_normalization();
    test_every_zero_means_every_step();
    test_fd_helpers_are_wired();
    test_json_record();
    printf("PASS %d FAIL %d\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
