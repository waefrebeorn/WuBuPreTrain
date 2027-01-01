/*
 * wubu_geo_audit.h -- Live WuBuMath geometry invariant audit.
 *
 * Verifies the production Poincare-ball primitives (Riemannian gradient,
 * exp/log maps, Mobius closure, distance, parallel transport, curvature and
 * geodesic acceleration) against independent closed forms and central finite
 * differences at deterministic probe points (origin + boundary-adjacent).
 *
 * Every threshold is passed in through WuBuGeoAuditCfg (from config/CLI);
 * nothing is hardcoded in the training loop.
 */
#ifndef WUBU_GEO_AUDIT_H
#define WUBU_GEO_AUDIT_H

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#include "wubu_riemann_opt.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef void (*WuBuGeoAuditGradFn)(double c, const double *x,
                                   const double *euc_grad, double *g_riem,
                                   size_t d);

typedef struct {
    int      enabled;       /* 1 = run the audit */
    uint32_t every;         /* steps between audits (0 = every step) */
    uint32_t dim;           /* probe dimension */
    uint64_t seed;          /* deterministic probe generator seed */
    double   curvature;     /* Poincare ball curvature c > 0 */
    double   tol;           /* relative-error tolerance */
    double   fd_eps;        /* central-difference base step */
    double   probe_radius;  /* boundary-adjacent probe radius as fraction of 1/sqrt(c) */
    double   rk4_h;         /* RK4 geodesic integration step */
    uint32_t rk4_steps;     /* RK4 steps per geodesic integration */
    WuBuGeoAuditGradFn grad_fn; /* NULL = production wubu_riem_riemannian_grad */
} WuBuGeoAuditCfg;

typedef struct {
    double   max_rel_err;
    double   egrad_rel_err;
    double   roundtrip_rel_err;
    double   mobius_rel_err;
    double   distance_rel_err;
    double   pt_rel_err;
    double   curvature_rel_err;
    double   accel_rel_err;
    uint32_t checks;
    uint32_t failures;
} WuBuGeoAuditResult;

void wubu_geo_audit_cfg_default(WuBuGeoAuditCfg *cfg);

/* Shared every-N-steps predicate for the CPU and GPU training hooks.
 * enabled == 0 never fires; every == 0 means every step. */
static inline int wubu_geo_audit_due(uint32_t enabled, uint32_t every,
                                     uint64_t step)
{
    if (!enabled) return 0;
    if (every == 0u) return 1;
    return (step % (uint64_t)every) == 0u;
}

/* Max-component relative error of a central finite-difference ambient
 * gradient against euc_grad: max_i |num_i - g_i| / max(1, max_i |g_i|). */
double wubu_geo_audit_fd_grad_rel_err(const double *x, const double *euc_grad,
                                      size_t d, double eps,
                                      WuBuRiemObjectiveFn f, void *ctx);

/* Returns 0 when every invariant is within cfg->tol, 1 on any failure,
 * -1 on invalid arguments. */
int  wubu_geo_audit_run(const WuBuGeoAuditCfg *cfg, WuBuGeoAuditResult *out);

/* Emit one compact JSONL record for the audit result. */
int  wubu_geo_audit_write_json(FILE *fp, uint64_t step,
                               const WuBuGeoAuditCfg *cfg,
                               const WuBuGeoAuditResult *res);

#ifdef __cplusplus
}
#endif

#endif /* WUBU_GEO_AUDIT_H */
