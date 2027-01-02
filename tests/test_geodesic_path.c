/*
 * tests/test_geodesic_path.c -- deterministic C11 gate for the constant-speed
 * geodesic and the Einstein midpoint checkpoint blend
 * (docs/GEODESIC_CHECKPOINT_MIDPOINT.md).
 *
 * Proves, with no training:
 *   1. wubu_nest_geodesic_point is a constant-speed geodesic: endpoints
 *      exact at alpha 0/1, d(a, gamma(t)) / d(a, b) == t, and the arc length
 *      is the direct distance (path excess ~ 0);
 *   2. the midpoint lies between the endpoints: d(a,m)+d(m,b) == d(a,b) and
 *      both legs are strictly shorter than the direct path;
 *   3. identical checkpoints are fixed points for every blend mode;
 *   4. the alpha-weighted Einstein midpoint equals the geodesic midpoint at
 *      alpha = 0.5, differs from the arithmetic mean, stays on-ball and
 *      preserves orientation;
 *   5. the row-group checkpoint blend uses the geometric mode only for
 *      ball-resident groups and falls back (counted) to arithmetic otherwise;
 *   6. the two-checkpoint blend is deterministic and reports its geometry.
 */
#include "wubu_nest_merge.h"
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

static double vnorm2(const double *x, size_t d)
{
    double s = 0.0;
    for (size_t i = 0u; i < d; i++) s += x[i] * x[i];
    return s;
}

static double vdot(const double *x, const double *y, size_t d)
{
    double s = 0.0;
    for (size_t i = 0u; i < d; i++) s += x[i] * y[i];
    return s;
}

/* Two points inside the ball B_c^d, far enough apart that the arithmetic
 * mean and the geodesic midpoint differ measurably. */
static void make_pair(double c, size_t d, double *a, double *b)
{
    for (size_t j = 0u; j < d; j++) {
        double t = (double)j / (double)(d ? d : 1u);
        a[j] = (1.0 - 0.5 * t) * ((j & 1u) ? 1.0 : -1.0) + 0.25 * t;
        b[j] = (0.5 + 0.5 * t) * ((j & 2u) ? 1.0 : -1.0) + 0.35 * (1.0 - t);
    }
    double na = sqrt(vnorm2(a, d)), nb = sqrt(vnorm2(b, d));
    double target_a = 0.85 / sqrt(c), target_b = 0.55 / sqrt(c);
    for (size_t j = 0u; j < d; j++) {
        a[j] *= target_a / (na > 0.0 ? na : 1.0);
        b[j] *= target_b / (nb > 0.0 ? nb : 1.0);
    }
}

static void test_geodesic_constant_speed(void)
{
    const double c = 1.0;
    const size_t d = 12u;
    double a[12], b[12], m[12], t_pts[5];
    make_pair(c, d, a, b);
    double dab = wubu_riem_distance(c, a, b, d);
    CHECK(dab > 0.1, "geodesic: endpoint distance is positive");
    CHECK(c * vnorm2(a, d) < 1.0 && c * vnorm2(b, d) < 1.0,
          "geodesic: endpoints are on-ball");

    /* Endpoints exact. */
    CHECK(wubu_nest_geodesic_point(c, a, b, 0.0, d, m) == 0,
          "geodesic: alpha=0 returns ok");
    double e0 = 0.0;
    for (size_t j = 0u; j < d; j++) e0 += fabs(m[j] - a[j]);
    CHECK(e0 < 1e-15, "geodesic: alpha=0 is the start point");
    CHECK(wubu_nest_geodesic_point(c, a, b, 1.0, d, m) == 0,
          "geodesic: alpha=1 returns ok");
    double e1 = 0.0;
    for (size_t j = 0u; j < d; j++) e1 += fabs(m[j] - b[j]);
    CHECK(e1 < 1e-15, "geodesic: alpha=1 is the end point");

    /* Constant speed and on-ball at interior parameters. */
    const double ts[5] = { 0.1, 0.25, 0.5, 0.75, 0.9 };
    double worst_speed = 0.0, worst_onball = 0.0;
    for (size_t k = 0u; k < 5u; k++) {
        t_pts[k] = ts[k];
        CHECK(wubu_nest_geodesic_point(c, a, b, ts[k], d, m) == 0,
              "geodesic: interior point returns ok");
        double dat = wubu_riem_distance(c, a, m, d);
        double speed = dat / dab;
        double err = fabs(speed - ts[k]);
        if (err > worst_speed) worst_speed = err;
        double bn2 = c * vnorm2(m, d);
        if (bn2 > worst_onball) worst_onball = bn2;
    }
    CHECK_NEAR(worst_speed, 0.0, 1e-9, "geodesic: constant speed d(a,g(t))/d(a,b)=t");
    CHECK(worst_onball < 1.0, "geodesic: every interior point stays on-ball");

    /* Arc length equals the direct distance (path excess ~ 0). */
    double *pt = (double *)calloc(5u * d, sizeof(double));
    CHECK(pt != NULL, "geodesic: sample buffer");
    if (pt) {
        for (size_t k = 0u; k < 5u; k++) {
            (void)wubu_nest_geodesic_point(c, a, b, t_pts[k], d, pt + k * d);
        }
        double path = wubu_riem_distance(c, a, pt, d);
        for (size_t k = 1u; k < 5u; k++) {
            path += wubu_riem_distance(c, pt + (k - 1u) * d, pt + k * d, d);
        }
        path += wubu_riem_distance(c, pt + 4u * d, b, d);
        CHECK_NEAR(path, dab, 1e-9, "geodesic: path length equals the direct distance");
        free(pt);
    }

    /* Midpoint lies strictly between the endpoints. */
    CHECK(wubu_nest_geodesic_point(c, a, b, 0.5, d, m) == 0,
          "geodesic: midpoint returns ok");
    double dam = wubu_riem_distance(c, a, m, d);
    double dmb = wubu_riem_distance(c, m, b, d);
    CHECK_NEAR(dam + dmb, dab, 1e-9, "geodesic: midpoint is on the geodesic");
    CHECK(dam < dab && dmb < dab, "geodesic: each leg is shorter than the direct path");
    CHECK_NEAR(dam, dmb, 1e-9, "geodesic: midpoint legs are equal");
}

static void test_einstein_matches_geodesic_midpoint(void)
{
    const double c = 1.0;
    const size_t d = 8u;
    double a[8], b[8], geo[8], ein[8], euc[8];
    make_pair(c, d, a, b);
    CHECK(wubu_nest_geodesic_point(c, a, b, 0.5, d, geo) == 0,
          "einstein: geodesic midpoint computes");
    const double *pts[2] = { a, b };
    const double wts[2] = { 0.5, 0.5 };
    int rc = wubu_riem_einstein_midpoint(c, pts, wts, 2u, ein, d);
    CHECK(rc == 0, "einstein: midpoint returns");
    double diff = 0.0;
    for (size_t j = 0u; j < d; j++) {
        double e = fabs(ein[j] - geo[j]);
        if (e > diff) diff = e;
    }
    CHECK(diff < 1e-9, "einstein: equal-weight Einstein midpoint == geodesic midpoint");

    /* Weighted Einstein midpoint lies on the geodesic segment and is closer
     * to the heavier endpoint, and it is not the Euclidean mean. */
    const double wts2[2] = { 0.75, 0.25 };
    (void)wubu_riem_einstein_midpoint(c, pts, wts2, 2u, ein, d);
    double dab = wubu_riem_distance(c, a, b, d);
    double dam = wubu_riem_distance(c, a, ein, d);
    double dmb = wubu_riem_distance(c, ein, b, d);
    CHECK_NEAR(dam + dmb, dab, 1e-9, "einstein: weighted midpoint stays on the segment");
    CHECK(dam < dmb, "einstein: weighted midpoint is nearer the heavier endpoint");
    for (size_t j = 0u; j < d; j++) euc[j] = 0.75 * a[j] + 0.25 * b[j];
    double geo_diff = 0.0;
    for (size_t j = 0u; j < d; j++) {
        double e = fabs(ein[j] - euc[j]);
        if (e > geo_diff) geo_diff = e;
    }
    CHECK(geo_diff > 1e-6, "einstein: differs from the Euclidean mean on curved pairs");

    /* Orientation: the midpoint never collapses to the origin or flips sign
     * against both endpoints (positive dot product). */
    CHECK(c * vnorm2(ein, d) < 1.0, "einstein: weighted midpoint stays on-ball");
    double na = sqrt(vnorm2(a, d)), ne = sqrt(vnorm2(ein, d));
    double cos_ae = vdot(a, ein, d) / (na * ne + 1e-30);
    CHECK(cos_ae > 0.0, "einstein: orientation preserved against the parent");
}

static void test_identical_fixed_point(void)
{
    const double c = 1.0;
    const size_t d = 8u;
    double a[8];
    for (size_t j = 0u; j < d; j++) { a[j] = 0.21 * (double)((int)(j % 5u) - 2); }
    double geo[8], ein[8];
    CHECK(wubu_nest_geodesic_point(c, a, a, 0.5, d, geo) == 0,
          "fixed point: geodesic on identical points returns ok");
    double ge = 0.0;
    for (size_t j = 0u; j < d; j++) {
        double e = fabs(geo[j] - a[j]);
        if (e > ge) ge = e;
    }
    CHECK(ge < 1e-12, "fixed point: geodesic midpoint of identical points is the point");
    const double *pts[2] = { a, a };
    const double wts[2] = { 0.5, 0.5 };
    (void)wubu_riem_einstein_midpoint(c, pts, wts, 2u, ein, d);
    double ee = 0.0;
    for (size_t j = 0u; j < d; j++) {
        double e = fabs(ein[j] - a[j]);
        if (e > ee) ee = e;
    }
    CHECK(ee < 1e-12, "fixed point: Einstein midpoint of identical points is the point");

    /* Float checkpoint blend of identical checkpoints is exactly the same. */
    const size_t n_params = 4u * d, group_dim = d;
    float *ck = (float *)calloc(n_params, sizeof(float));
    float *out = (float *)calloc(n_params, sizeof(float));
    CHECK(ck != NULL && out != NULL, "fixed point: blend buffers");
    if (ck && out) {
        for (size_t i = 0u; i < n_params; i++) {
            ck[i] = 0.02f * (float)((int)(i % 7u) - 3);
        }
        int modes[3] = { WUBU_NEST_BLEND_ARITHMETIC, WUBU_NEST_BLEND_EINSTEIN,
                         WUBU_NEST_BLEND_GEODESIC };
        for (int k = 0; k < 3; k++) {
            WuBuNestMidpointReport rep;
            CHECK(wubu_nest_midpoint_blend(ck, ck, n_params, group_dim,
                                           modes[k], c, 0.5, 0.9, out, &rep) == 0,
                  "fixed point: checkpoint blend returns ok");
            double worst = 0.0;
            for (size_t i = 0u; i < n_params; i++) {
                double e = fabs((double)out[i] - (double)ck[i]);
                if (e > worst) worst = e;
            }
            CHECK(worst < 1e-6, "fixed point: blended identical checkpoint is unchanged");
            CHECK(rep.groups == (uint64_t)(n_params / group_dim),
                  "fixed point: every row-group is reported");
        }
    }
    free(ck);
    free(out);
}

static void test_checkpoint_blend(void)
{
    const double c = 0.25;
    const size_t group_dim = 8u;
    const size_t n_groups = 6u;
    const size_t n_params = group_dim * n_groups;
    float *parent = (float *)calloc(n_params, sizeof(float));
    float *peer = (float *)calloc(n_params, sizeof(float));
    float *out = (float *)calloc(n_params, sizeof(float));
    float *out2 = (float *)calloc(n_params, sizeof(float));
    CHECK(parent && peer && out && out2, "blend: buffers");
    if (!parent || !peer || !out || !out2) goto done;
    for (size_t g = 0u; g < n_groups; g++) {
        for (size_t j = 0u; j < group_dim; j++) {
            double sgn = (j & 1u) ? 1.0 : -1.0;
            parent[g * group_dim + j] = (float)(0.40 * sgn * (1.0 + 0.1 * (double)g));
            peer[g * group_dim + j] = (float)(0.35 * sgn * (1.0 + 0.05 * (double)j));
        }
    }

    WuBuNestMidpointReport rep;
    CHECK(wubu_nest_midpoint_blend(parent, peer, n_params, group_dim,
                                   WUBU_NEST_BLEND_EINSTEIN, c, 0.5, 0.9, out, &rep) == 0,
          "blend: einstein returns ok");
    CHECK(rep.groups == n_groups, "blend: all row-groups blended");
    CHECK(rep.geodesic_groups == n_groups, "blend: ball-resident rows use the geometric mode");
    CHECK(rep.fallback_groups == 0u, "blend: no fallback for in-ball rows");
    CHECK(rep.max_bn2 < 1.0, "blend: blended rows stay on-ball");
    CHECK_NEAR(rep.alpha, 0.5, 1e-12, "blend: report carries alpha");

    /* Deterministic: same inputs -> same outputs. */
    WuBuNestMidpointReport rep2;
    CHECK(wubu_nest_midpoint_blend(parent, peer, n_params, group_dim,
                                   WUBU_NEST_BLEND_EINSTEIN, c, 0.5, 0.9, out2, &rep2) == 0,
          "blend: einstein is repeatable");
    int same = 1;
    for (size_t i = 0u; i < n_params; i++) {
        if (out[i] != out2[i]) same = 0;
    }
    CHECK(same, "blend: deterministic output");

    /* Midpoint between endpoints row by row: both legs shorter than the
     * direct path and the path excess is zero within tolerance. */
    double max_ratio = 0.0, max_excess = 0.0;
    for (size_t g = 0u; g < n_groups; g++) {
        double a[8], b[8], m[8];
        for (size_t j = 0u; j < group_dim; j++) {
            a[j] = (double)parent[g * group_dim + j];
            b[j] = (double)peer[g * group_dim + j];
            m[j] = (double)out[g * group_dim + j];
        }
        double dab = wubu_riem_distance(c, a, b, group_dim);
        double dam = wubu_riem_distance(c, a, m, group_dim);
        double dmb = wubu_riem_distance(c, m, b, group_dim);
        double ratio = (dam > dmb ? dam : dmb) / dab;
        if (ratio > max_ratio) max_ratio = ratio;
        double excess = fabs(dam + dmb - dab);
        if (excess > max_excess) max_excess = excess;
        CHECK(dam < dab && dmb < dab, "blend: midpoint legs shorter than direct path");
    }
    CHECK(max_ratio < 1.0, "blend: reported midpoint is strictly between all rows");
    CHECK(max_excess < 1e-6, "blend: midpoint lies on the geodesic segment");

    /* Euclidean control: alpha=0.5 arithmetic mean differs from Einstein. */
    float *euc = (float *)calloc(n_params, sizeof(float));
    CHECK(euc != NULL, "blend: euclid buffer");
    if (euc) {
        WuBuNestMidpointReport erep;
        CHECK(wubu_nest_midpoint_blend(parent, peer, n_params, group_dim,
                                       WUBU_NEST_BLEND_ARITHMETIC, c, 0.5, 0.9, euc, &erep) == 0,
              "blend: arithmetic control returns ok");
        CHECK(erep.geodesic_groups == 0u, "blend: arithmetic mode is not geometric");
        CHECK(erep.fallback_groups == 0u,
              "blend: arithmetic mode is not counted as fallback");
        double delta = 0.0;
        for (size_t i = 0u; i < n_params; i++) {
            double e = fabs((double)out[i] - (double)euc[i]);
            if (e > delta) delta = e;
        }
        CHECK(delta > 1e-6, "blend: Einstein midpoint differs from the Euclidean mean");
        free(euc);
    }

    /* Endpoints: alpha=0 reproduces the parent, alpha=1 reproduces the peer. */
    WuBuNestMidpointReport r0;
    CHECK(wubu_nest_midpoint_blend(parent, peer, n_params, group_dim,
                                   WUBU_NEST_BLEND_EINSTEIN, c, 0.0, 0.9, out, &r0) == 0,
          "blend: alpha=0 returns ok");
    double e0 = 0.0;
    for (size_t i = 0u; i < n_params; i++) {
        double e = fabs((double)out[i] - (double)parent[i]);
        if (e > e0) e0 = e;
    }
    CHECK(e0 < 1e-6, "blend: alpha=0 is the parent checkpoint");
    WuBuNestMidpointReport r1;
    CHECK(wubu_nest_midpoint_blend(parent, peer, n_params, group_dim,
                                   WUBU_NEST_BLEND_EINSTEIN, c, 1.0, 0.9, out, &r1) == 0,
          "blend: alpha=1 returns ok");
    double e1 = 0.0;
    for (size_t i = 0u; i < n_params; i++) {
        double e = fabs((double)out[i] - (double)peer[i]);
        if (e > e1) e1 = e;
    }
    CHECK(e1 < 1e-6, "blend: alpha=1 is the peer checkpoint");

    /* Geodesic mode is also between the endpoints and stays on-ball. */
    WuBuNestMidpointReport grep;
    CHECK(wubu_nest_midpoint_blend(parent, peer, n_params, group_dim,
                                   WUBU_NEST_BLEND_GEODESIC, c, 0.5, 0.9, out, &grep) == 0,
          "blend: geodesic mode returns ok");
    CHECK(grep.geodesic_groups == n_groups && grep.max_bn2 < 1.0,
          "blend: geodesic mode blends every row on-ball");

    /* Fallback: a row beyond the ball bound falls back to arithmetic and is
     * counted, never silently blended off-manifold. */
    float *big = (float *)calloc(n_params, sizeof(float));
    float *big_out = (float *)calloc(n_params, sizeof(float));
    CHECK(big != NULL && big_out != NULL, "blend: fallback buffers");
    if (big && big_out) {
        memcpy(big, parent, n_params * sizeof(float));
        for (size_t j = 0u; j < group_dim; j++) big[j] = 200.0f; /* c*||row||^2 >> 1 */
        WuBuNestMidpointReport frep;
        CHECK(wubu_nest_midpoint_blend(parent, big, n_params, group_dim,
                                       WUBU_NEST_BLEND_EINSTEIN, c, 0.5, 0.9,
                                       big_out, &frep) == 0,
              "blend: out-of-ball group falls back instead of failing");
        CHECK(frep.fallback_groups == 1u, "blend: out-of-ball row is counted as fallback");
        CHECK(frep.geodesic_groups == (uint64_t)(n_groups - 1u),
              "blend: remaining ball-resident rows stay geometric");
        double want = 0.5 * (double)parent[0] + 0.5 * (double)big[0];
        CHECK_NEAR((double)big_out[0], want, 1e-5,
                   "blend: fallback row is the arithmetic mean");
    }
    free(big);
    free(big_out);

done:
    free(parent);
    free(peer);
    free(out);
    free(out2);
}

/* N-peer fold (the shape aether_outer calls with accepted+1 points), the
 * empty status contract of the Einstein midpoint, and the ordering caveat:
 * the Einstein fold is permutation invariant, the sequential geodesic fold
 * is order dependent but always lands on-ball. */
static void test_multi_point_fold(void)
{
    const double c = 1.0;
    const size_t d = 8u;
    double a[8], b[8], mid[8];
    make_pair(c, d, a, b);
    CHECK(wubu_nest_geodesic_point(c, a, b, 0.5, d, mid) == 0,
          "multipoint: two-point geodesic midpoint computes");

    float *fa = (float *)calloc(d, sizeof(float));
    float *fb = (float *)calloc(d, sizeof(float));
    float *out = (float *)calloc(d, sizeof(float));
    float *out2 = (float *)calloc(d, sizeof(float));
    float *f2 = (float *)calloc(d, sizeof(float));
    float *f3 = (float *)calloc(d, sizeof(float));
    CHECK(fa && fb && out && out2 && f2 && f3, "multipoint: buffers");
    if (!fa || !fb || !out || !out2 || !f2 || !f3) goto done;
    for (size_t j = 0u; j < d; j++) {
        fa[j] = (float)a[j];
        fb[j] = (float)b[j];
    }

    /* a with two identical copies of b must land on the alpha midpoint. */
    const float *pts[3] = { fa, fb, fb };
    const double wts[3] = { 0.5, 0.25, 0.25 };
    WuBuNestMidpointReport rep;
    CHECK(wubu_nest_midpoint_blend_multi(pts, wts, 3u, d, d,
                                         WUBU_NEST_BLEND_EINSTEIN, c, 0.9,
                                         out, &rep) == 0,
          "multipoint: three-point Einstein fold returns ok");
    CHECK(rep.groups == 1u && rep.geodesic_groups == 1u, "multipoint: one geometric group");
    CHECK(rep.fallback_groups == 0u, "multipoint: in-ball N-peer fold has no fallback");
    CHECK_NEAR(rep.alpha, 0.5, 1e-12, "multipoint: report carries the peer weight");
    double am[8];
    for (size_t j = 0u; j < d; j++) am[j] = (double)out[j];
    double dab = wubu_riem_distance(c, a, b, d);
    double dam = wubu_riem_distance(c, a, am, d);
    double dmb = wubu_riem_distance(c, am, b, d);
    CHECK(dam < dab && dmb < dab, "multipoint: fold legs shorter than the direct path");
    CHECK_NEAR(dam + dmb, dab, 1e-5, "multipoint: fold lands on the geodesic segment");
    CHECK_NEAR(dam, dmb, 1e-4, "multipoint: fold is the alpha-weighted midpoint");
    double to_mid = 0.0;
    for (size_t j = 0u; j < d; j++) {
        double e = fabs(am[j] - mid[j]);
        if (e > to_mid) to_mid = e;
    }
    CHECK(to_mid < 1e-4, "multipoint: N-peer fold equals the two-point geodesic midpoint");

    WuBuNestMidpointReport grep;
    CHECK(wubu_nest_midpoint_blend_multi(pts, wts, 3u, d, d,
                                         WUBU_NEST_BLEND_GEODESIC, c, 0.9,
                                         out2, &grep) == 0,
          "multipoint: three-point geodesic fold returns ok");
    CHECK(grep.geodesic_groups == 1u && grep.fallback_groups == 0u,
          "multipoint: geodesic fold stays geometric on-ball");
    double fold_diff = 0.0;
    for (size_t j = 0u; j < d; j++) {
        double e = fabs((double)out[j] - (double)out2[j]);
        if (e > fold_diff) fold_diff = e;
    }
    CHECK(fold_diff < 1e-4, "multipoint: geodesic fold agrees with Einstein on two endpoints");

    /* Ordering caveat with three distinct points. */
    for (size_t j = 0u; j < d; j++) {
        f2[j] = (float)(0.5 * (a[j] + b[j]));
    }
    for (size_t j = 0u; j < d; j++) {
        f3[j] = (float)(0.35 * a[j] - 0.25 * b[j]);
    }
    const float *ord_a[3] = { fa, fb, f2 };
    const float *ord_b[3] = { fb, f2, fa };
    const double w3a[3] = { 0.4, 0.3, 0.3 };
    const double w3b[3] = { 0.3, 0.3, 0.4 };
    WuBuNestMidpointReport r1, r2;
    CHECK(wubu_nest_midpoint_blend_multi(ord_a, w3a, 3u, d, d,
                                         WUBU_NEST_BLEND_EINSTEIN, c, 0.9,
                                         out, &r1) == 0 &&
          wubu_nest_midpoint_blend_multi(ord_b, w3b, 3u, d, d,
                                         WUBU_NEST_BLEND_EINSTEIN, c, 0.9,
                                         out2, &r2) == 0,
          "multipoint: permuted Einstein folds compute");
    double perm = 0.0;
    for (size_t j = 0u; j < d; j++) {
        double e = fabs((double)out[j] - (double)out2[j]);
        if (e > perm) perm = e;
    }
    CHECK(perm < 1e-5, "multipoint: Einstein fold is permutation invariant");
    CHECK(wubu_nest_midpoint_blend_multi(ord_a, w3a, 3u, d, d,
                                         WUBU_NEST_BLEND_GEODESIC, c, 0.9,
                                         out, &r1) == 0 &&
          wubu_nest_midpoint_blend_multi(ord_b, w3b, 3u, d, d,
                                         WUBU_NEST_BLEND_GEODESIC, c, 0.9,
                                         out2, &r2) == 0,
          "multipoint: permuted geodesic folds compute");
    double bn2_a = 0.0, bn2_b = 0.0;
    for (size_t j = 0u; j < d; j++) {
        bn2_a += (double)out[j] * (double)out[j];
        bn2_b += (double)out2[j] * (double)out2[j];
    }
    CHECK(c * bn2_a < 1.0 && c * bn2_b < 1.0,
          "multipoint: order-dependent geodesic fold stays on-ball");

    /* Status contract: the Einstein midpoint reports failure instead of a
     * silent 0.0, so the fold can fail closed on a stale row. */
    double poison[8];
    for (size_t j = 0u; j < d; j++) poison[j] = 42.0;
    const double *ein_pts[2] = { a, b };
    const double wts2[2] = { 0.5, 0.5 };
    CHECK(wubu_riem_einstein_midpoint(c, ein_pts, wts2, 2u, poison, 0u) == -1,
          "einstein: zero dimension fails instead of returning 0.0");
    CHECK(wubu_riem_einstein_midpoint(c, ein_pts, wts2, 0u, poison, d) == -1,
          "einstein: zero points fails instead of returning 0.0");

    /* The fold fails closed instead of reusing the previous row when the
     * Einstein aggregator refuses the input. */
    WuBuNestMidpointReport frep;
    float *big_in = (float *)calloc(d, sizeof(float));  /* placeholder */
    CHECK(big_in != NULL, "multipoint: donor-cap buffer");
    if (big_in) {
        for (size_t j = 0u; j < d; j++) big_in[j] = fb[j];
        const float *many[WUBU_NEST_MAX_DONORS + 3u];
        double mw[WUBU_NEST_MAX_DONORS + 3u];
        for (size_t k = 0u; k < WUBU_NEST_MAX_DONORS + 3u; k++) {
            many[k] = big_in;
            mw[k] = 1.0;
        }
        for (size_t j = 0u; j < d; j++) out[j] = -7.5f;
        CHECK(wubu_nest_midpoint_blend_multi(many, mw,
                                             WUBU_NEST_MAX_DONORS + 3u,
                                             d, d, WUBU_NEST_BLEND_EINSTEIN, c,
                                             0.9, out, &frep) == -1,
              "multipoint: too many donors fails closed");
    }
done:
    free(fa);
    free(fb);
    free(out);
    free(out2);
    free(f2);
    free(f3);
}

int main(void)
{
    test_geodesic_constant_speed();
    test_einstein_matches_geodesic_midpoint();
    test_identical_fixed_point();
    test_checkpoint_blend();
    test_multi_point_fold();
    printf("[summary] pass=%d fail=%d total=%d\n", g_pass, g_fail, g_pass + g_fail);
    return g_fail == 0 ? 0 : 1;
}
