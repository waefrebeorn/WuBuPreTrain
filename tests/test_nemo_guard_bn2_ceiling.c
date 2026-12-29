/*
 * test_nemo_guard_bn2_ceiling.c -- strict regression for the Geodesic
 * Guardrails boundary-pressure ceiling and Poincare radial metric.
 *
 * Confirmed weakness before the fix:
 *   - WuBuGuardPolicy.max_bn2_ceiling (set from --guard-max-bn2) was validated
 *     but never read by wubu_guard_evaluate(), so the configured ceiling was a
 *     silent no-op: a subject reporting max_bn2=0.99 with the default ceiling
 *     0.95 was ALLOWed.
 *   - RADIAL rails compared squared boundary pressure (max_bn2) against a
 *     radius threshold, mixing units, and ignored ball_curvature entirely.
 *
 * After the fix a ceiling breach is a hard BLOCK reported as
 * WUBU_GUARD_RAIL_BN2_CEILING, and radial rails compare the geodesic radius
 * rho = (2/sqrt(c)) * atanh(sqrt(c) * ||x||) against max_radius.
 */
#include "wubu_nemo_guard_eval.h"

#include <math.h>
#include <stdio.h>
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

#define CHECK_NEAR(actual, expected, tol, msg)                                 \
    do {                                                                       \
        double a_ = (actual);                                                  \
        double e_ = (expected);                                                \
        if (fabs(a_ - e_) <= (tol)) {                                          \
            g_pass++;                                                          \
        } else {                                                               \
            g_fail++;                                                          \
            fprintf(stderr, "FAIL %s:%d: %s (actual=%.12g expected=%.12g)\n",  \
                    __FILE__, __LINE__, msg, a_, e_);                          \
        }                                                                      \
    } while (0)

static void make_subject(WuBuGuardSubject *s, double coord, double bn2,
                         bool has_bn2)
{
    memset(s, 0, sizeof(*s));
    s->coord_dim = 4u;
    s->coords[0] = coord;
    s->coords[1] = 0.0;
    s->coords[2] = 0.0;
    s->coords[3] = 0.0;
    s->text = "steady";
    s->max_bn2 = bn2;
    s->has_max_bn2 = has_bn2;
}

int main(void)
{
    WuBuGuardDecision d;
    WuBuGuardSubject s;

    /* 1. Default policy ceiling is a hard block with zero rails. */
    WuBuGuardPolicy p;
    wubu_guard_policy_default(&p);
    CHECK(p.max_bn2_ceiling > 0.0 && p.max_bn2_ceiling < 1.0,
          "default ceiling inside the ball");
    CHECK(p.n_rails == 0u, "default policy has no rails");

    make_subject(&s, 0.0, 0.99, true);
    CHECK(wubu_guard_evaluate(&p, &s, &d) == 0, "ceiling subject evaluates");
    CHECK(d.action == WUBU_GUARD_BLOCK, "max_bn2 above default ceiling blocks");
    CHECK(d.rail_kind == WUBU_GUARD_RAIL_BN2_CEILING,
          "ceiling block reports BN2_CEILING kind");
    CHECK(d.rail_index == -1, "ceiling block has no rail index");
    CHECK_NEAR(d.max_bn2, 0.99, 1e-12, "ceiling block reports max_bn2");
    CHECK_NEAR(d.geodesic_radius, 0.0, 1e-12, "zero coords have zero radius");

    /* 2. Exact ceiling boundary blocks (>=). */
    make_subject(&s, 0.0, p.max_bn2_ceiling, true);
    CHECK(wubu_guard_evaluate(&p, &s, &d) == 0, "boundary subject evaluates");
    CHECK(d.action == WUBU_GUARD_BLOCK, "max_bn2 equal to ceiling blocks");

    /* 3. Below the ceiling is allowed. */
    make_subject(&s, 0.0, 0.5, true);
    CHECK(wubu_guard_evaluate(&p, &s, &d) == 0, "below-ceiling subject evaluates");
    CHECK(d.action == WUBU_GUARD_ALLOW, "max_bn2 below ceiling is allowed");

    /* 4. No boundary pressure supplied: the ceiling cannot trip. */
    make_subject(&s, 0.0, 0.99, false);
    CHECK(wubu_guard_evaluate(&p, &s, &d) == 0, "no-bn2 subject evaluates");
    CHECK(d.action == WUBU_GUARD_ALLOW, "ceilings ignore unset max_bn2");

    /* 5. enforce=false preserves allow-only behaviour. */
    WuBuGuardPolicy off = p;
    off.enforce = false;
    make_subject(&s, 0.0, 0.99, true);
    CHECK(wubu_guard_evaluate(&off, &s, &d) == 0, "unenforced subject evaluates");
    CHECK(d.action == WUBU_GUARD_ALLOW, "enforce=false never blocks");

    /* 6. RADIAL compares the geodesic radius, not max_bn2. */
    WuBuGuardPolicy rp;
    wubu_guard_policy_default(&rp);
    CHECK(wubu_guard_policy_add_radial(&rp, 0.5, WUBU_GUARD_BLOCK) == 0,
          "radial rail added");
    make_subject(&s, 0.0, 0.75, true);
    CHECK(wubu_guard_evaluate(&rp, &s, &d) == 0, "radial+bn2 subject evaluates");
    CHECK(d.action == WUBU_GUARD_ALLOW,
          "radial rail no longer conflates max_bn2 with max_radius");

    /* euclid ||x|| = 0.5, c = 1 -> rho = 2*atanh(0.5) = 1.098612288668 */
    const double rho_c1 = 2.0 * atanh(0.5);
    WuBuGuardPolicy gp;
    wubu_guard_policy_default(&gp);
    gp.ball_curvature = 1.0;
    CHECK(wubu_guard_policy_add_radial(&gp, 1.2, WUBU_GUARD_BLOCK) == 0,
          "geodesic radial interior rail added");
    make_subject(&s, 0.5, 0.0, false);
    CHECK(wubu_guard_evaluate(&gp, &s, &d) == 0, "geodesic subject evaluates");
    CHECK(d.action == WUBU_GUARD_ALLOW, "geodesic radius below threshold allows");
    CHECK_NEAR(d.radius, 0.5, 1e-12, "euclidean radius still reported");
    CHECK_NEAR(d.geodesic_radius, rho_c1, 1e-9, "geodesic radius matches Poincare formula");

    WuBuGuardPolicy gp_block;
    wubu_guard_policy_default(&gp_block);
    gp_block.ball_curvature = 1.0;
    CHECK(wubu_guard_policy_add_radial(&gp_block, 1.0, WUBU_GUARD_BLOCK) == 0,
          "geodesic radial blocking rail added");
    make_subject(&s, 0.5, 0.0, false);
    CHECK(wubu_guard_evaluate(&gp_block, &s, &d) == 0, "geodesic blocking subject evaluates");
    CHECK(d.action == WUBU_GUARD_BLOCK,
          "euclidean 0.5 equals 1.0986 geodesic under c=1 and is blocked at 1.0");

    /* 7. ball_curvature is live: ||x||=0.25 gives rho=0.510826 under c=1 and
     * rho=atanh(0.5)=0.549306 under c=4, flipping the same 0.53 threshold. */
    const double rho_c4 = atanh(0.5);
    WuBuGuardPolicy cp1;
    wubu_guard_policy_default(&cp1);
    cp1.ball_curvature = 1.0;
    CHECK(wubu_guard_policy_add_radial(&cp1, 0.53, WUBU_GUARD_BLOCK) == 0,
          "curvature-1 thin radial rail added");
    make_subject(&s, 0.25, 0.0, false);
    CHECK(wubu_guard_evaluate(&cp1, &s, &d) == 0, "curvature-1 subject evaluates");
    CHECK(d.action == WUBU_GUARD_ALLOW, "curvature-1 stays under the rail");

    WuBuGuardPolicy cp;
    wubu_guard_policy_default(&cp);
    cp.ball_curvature = 4.0;
    CHECK(wubu_guard_policy_add_radial(&cp, 0.53, WUBU_GUARD_BLOCK) == 0,
          "curvature-4 radial rail added");
    make_subject(&s, 0.25, 0.0, false);
    CHECK(wubu_guard_evaluate(&cp, &s, &d) == 0, "curvature-4 subject evaluates");
    CHECK_NEAR(d.geodesic_radius, rho_c4, 1e-9, "curvature-4 geodesic radius");
    CHECK(d.action == WUBU_GUARD_BLOCK,
          "curvature-4 lifts the same coordinate over the rail");

    /* 8. Outside the Poincare ball: no finite geodesic radius, radial trips. */
    WuBuGuardPolicy op;
    wubu_guard_policy_default(&op);
    op.ball_curvature = 1.0;
    CHECK(wubu_guard_policy_add_radial(&op, 2.0, WUBU_GUARD_BLOCK) == 0,
          "out-of-ball radial rail added");
    make_subject(&s, 1.2, 0.0, false);
    CHECK(wubu_guard_evaluate(&op, &s, &d) == 0, "out-of-ball subject evaluates");
    CHECK(d.geodesic_radius < 0.0, "out-of-ball geodesic radius is unset");
    CHECK(d.action == WUBU_GUARD_BLOCK, "out-of-ball radial always trips");

    printf("[metric] ceiling_trips=1 default_ceiling=%.6f geodesic_c1=%.9f "
           "geodesic_c4=%.9f\n",
           p.max_bn2_ceiling, rho_c1, rho_c4);
    printf("[summary] pass=%d fail=%d total=%d\n", g_pass, g_fail, g_pass + g_fail);
    return (g_fail == 0) ? 0 : 1;
}
