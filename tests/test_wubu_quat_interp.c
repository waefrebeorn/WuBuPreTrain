/*
 * test_wubu_quat_interp.c -- deterministic SLERP / SCLERP invariants and the
 * nest-merge quaternion shell interpolation path.
 *
 * Reimplements the WuBuMath test_wubu_slerp_path.c / test_wubu_sclerp.c
 * invariants in C11:
 *   1. endpoints exact (after input normalization), unit norm over a t grid;
 *   2. constant angular speed: angle(a, out(t)) == t * angle(a, b);
 *   3. shortest arc: q and -q pick the same path, angle <= pi;
 *   4. malformed (zero-norm) quaternions fail closed instead of making NaN;
 *   5. dual-quaternion SCLERP: endpoints, unit/normal dual constraint, pure
 *      translation linear, and a screw midpoint that differs from the naive
 *      component-wise dual-quaternion lerp;
 *   6. the merge block interpolator routes 4- and 8-float quaternion slices
 *      through SLERP and rejects unsupported / malformed blocks;
 *   7. --quat-shell-interp is on by default and a d == 4 nest merge reports a
 *      routed SLERP block with unit-norm (qL, qR).
 */
#include "wubu_quat_interp.h"
#include "wubu_nest_merge.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int failures = 0;

#define CHECK(cond, msg)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "[FAIL] %s\n", msg);                               \
            failures++;                                                        \
        }                                                                      \
    } while (0)

static double qnorm4(const double q[4])
{
    return sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
}

static double qdot4(const double a[4], const double b[4])
{
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
}

static double qangle(const double a[4], const double b[4])
{
    double d = fabs(qdot4(a, b));
    if (d > 1.0) d = 1.0;
    return 2.0 * acos(d);
}

static void q_normalize(const double in[4], double out[4])
{
    double n = qnorm4(in);
    for (int i = 0; i < 4; i++) out[i] = in[i] / n;
}

/* Rotation of a unit quaternion by angle `deg` about axis (1,2,3)/sqrt(14). */
static void q_from_axis_angle(double deg, double out[4])
{
    const double half = 0.5 * deg * 3.14159265358979323846 / 180.0;
    const double axis[3] = { 1.0, 2.0, 3.0 };
    out[0] = cos(half);
    for (int i = 0; i < 3; i++)
        out[1 + i] = axis[i] / sqrt(14.0) * sin(half);
}

static void test_slerp_invariants(void)
{
    const double a_raw[4] = { 1.2, 0.4, -0.2, 0.6 };
    const double b_raw[4] = { 0.3, -0.9, 0.5, 0.1 };
    double a[4], b[4];
    q_normalize(a_raw, a);
    q_normalize(b_raw, b);
    const double total = qangle(a, b);

    /* Endpoints exact (non-unit inputs are normalized first). */
    double out[4];
    CHECK(wubu_quat_slerp(a_raw, b_raw, 0.0, out) == 0, "slerp t=0 returns 0");
    for (int i = 0; i < 4; i++)
        CHECK(fabs(out[i] - a[i]) < 1e-12, "slerp t=0 endpoint exact");
    CHECK(wubu_quat_slerp(a_raw, b_raw, 1.0, out) == 0, "slerp t=1 returns 0");
    /* shortest arc: the t=1 endpoint is b, or -b when a.b < 0 */
    for (int i = 0; i < 4; i++) {
        const double expect = (qdot4(a, b) < 0.0) ? -b[i] : b[i];
        CHECK(fabs(out[i] - expect) < 1e-12, "slerp t=1 endpoint exact");
    }

    /* Unit norm + constant angular speed across the grid. */
    for (int k = 0; k <= 20; k++) {
        const double t = (double)k / 20.0;
        CHECK(wubu_quat_slerp(a_raw, b_raw, t, out) == 0, "slerp grid returns 0");
        CHECK(fabs(qnorm4(out) - 1.0) < 1e-12, "slerp output unit norm");
        const double got = qangle(a, out);
        const double want = t * total;
        CHECK(fabs(got - want) < 1e-9, "slerp constant angular speed");
    }

    /* Shortest arc: negating b gives the same path (not the long way). */
    double b_neg[4];
    for (int i = 0; i < 4; i++) b_neg[i] = -b_raw[i];
    double m1[4], m2[4];
    CHECK(wubu_quat_slerp(a_raw, b_raw, 0.5, m1) == 0, "slerp midpoint returns 0");
    CHECK(wubu_quat_slerp(a_raw, b_neg, 0.5, m2) == 0, "slerp negated midpoint returns 0");
    CHECK(qdot4(m1, m2) > 0.9999999999, "shortest arc q and -q agree");
    CHECK(qangle(a, m1) <= total + 1e-9 && total <= 3.14159265358979323846 + 1e-9,
          "slerp takes the short arc (angle <= pi)");

    /* Near-identical inputs: normalized-lerp fallback stays deterministic. */
    double close[4] = { a[0] + 1e-9, a[1], a[2], a[3] };
    CHECK(wubu_quat_slerp(a, close, 0.5, out) == 0, "slerp near-identical returns 0");
    CHECK(fabs(qnorm4(out) - 1.0) < 1e-12, "slerp near-identical unit norm");

    /* Malformed input fails closed with no NaN. */
    const double zero[4] = { 0.0, 0.0, 0.0, 0.0 };
    CHECK(wubu_quat_slerp(zero, b, 0.5, out) == -1, "slerp rejects zero norm");
    CHECK(wubu_quat_slerp(a, zero, 0.5, out) == -1, "slerp rejects zero norm b");
}

static void dq_translation(const double dq[8], double t[3])
{
    /* translation = 2 * vec(d * conj(r)) for a unit dual quaternion */
    const double *r = dq;
    const double *d = dq + 4;
    const double rc[4] = { r[0], -r[1], -r[2], -r[3] };
    const double w = d[0] * rc[0] - d[1] * rc[1] - d[2] * rc[2] - d[3] * rc[3];
    const double x = d[0] * rc[1] + d[1] * rc[0] + d[2] * rc[3] - d[3] * rc[2];
    const double y = d[0] * rc[2] - d[1] * rc[3] + d[2] * rc[0] + d[3] * rc[1];
    const double z = d[0] * rc[3] + d[1] * rc[2] - d[2] * rc[1] + d[3] * rc[0];
    (void)w;
    t[0] = 2.0 * x;
    t[1] = 2.0 * y;
    t[2] = 2.0 * z;
}

static void test_sclerp_invariants(void)
{
    /* Dual quaternion for rotation R (axis-angle) and translation T. */
    double q[4];
    q_from_axis_angle(90.0, q);
    const double T[3] = { 1.0, -0.5, 2.0 };
    /* d = 1/2 * (0, T) * q */
    const double tq[4] = { 0.0, T[0], T[1], T[2] };
    double a[8];
    for (int i = 0; i < 4; i++) a[i] = q[i];
    /* quaternion product tq * q */
    a[4] = -tq[1] * q[1] - tq[2] * q[2] - tq[3] * q[3];
    a[5] = tq[0] * q[1] + tq[1] * q[0] + tq[2] * q[3] - tq[3] * q[2];
    a[6] = tq[0] * q[2] - tq[1] * q[3] + tq[2] * q[0] + tq[3] * q[1];
    a[7] = tq[0] * q[3] + tq[1] * q[2] - tq[2] * q[1] + tq[3] * q[0];
    for (int i = 4; i < 8; i++) a[i] *= 0.5;

    double qb[4];
    q_from_axis_angle(-120.0, qb);
    const double Tb[3] = { -2.0, 1.5, 0.25 };
    const double tqb[4] = { 0.0, Tb[0], Tb[1], Tb[2] };
    double b[8];
    for (int i = 0; i < 4; i++) b[i] = qb[i];
    b[4] = -tqb[1] * qb[1] - tqb[2] * qb[2] - tqb[3] * qb[3];
    b[5] = tqb[0] * qb[1] + tqb[1] * qb[0] + tqb[2] * qb[3] - tqb[3] * qb[2];
    b[6] = tqb[0] * qb[2] - tqb[1] * qb[3] + tqb[2] * qb[0] + tqb[3] * qb[1];
    b[7] = tqb[0] * qb[3] + tqb[1] * qb[2] - tqb[2] * qb[1] + tqb[3] * qb[0];
    for (int i = 4; i < 8; i++) b[i] *= 0.5;

    double out[8];
    CHECK(wubu_dualquat_sclerp(a, b, 0.0, out) == 0, "sclerp t=0 returns 0");
    CHECK(fabs(qdot4(out, a)) > 1.0 - 1e-12, "sclerp t=0 endpoint");
    CHECK(wubu_dualquat_sclerp(a, b, 1.0, out) == 0, "sclerp t=1 returns 0");
    double bout[4] = { out[0], out[1], out[2], out[3] };
    double bre[4] = { b[0], b[1], b[2], b[3] };
    CHECK(fabs(qdot4(bout, bre)) > 1.0 - 1e-12, "sclerp t=1 endpoint rotation");

    /* Unit dual constraint at every t and the rotation part equals SLERP. */
    double ra[4] = { a[0], a[1], a[2], a[3] };
    double rb[4] = { b[0], b[1], b[2], b[3] };
    for (int k = 0; k <= 10; k++) {
        const double t = (double)k / 10.0;
        CHECK(wubu_dualquat_sclerp(a, b, t, out) == 0, "sclerp grid returns 0");
        const double rn = qnorm4(out);
        CHECK(fabs(rn - 1.0) < 1e-12, "sclerp unit real quaternion");
        const double rd = qdot4(out, out + 4);
        CHECK(fabs(rd) < 1e-8, "sclerp dual part orthogonal");
        double sl[4];
        wubu_quat_slerp(ra, rb, t, sl);
        const double dot = fabs(qdot4(sl, out));
        CHECK(dot > 1.0 - 1e-9, "sclerp rotation equals slerp");
    }

    /* Pure translation blends linearly (translation interpolation). */
    double ta[8] = { 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
    double tb[8] = { 1.0, 0.0, 0.0, 0.0, 0.0, 1.5, -2.0, 0.5 };
    double tm[8];
    CHECK(wubu_dualquat_sclerp(ta, tb, 0.5, tm) == 0, "sclerp pure translation returns 0");
    double tv[3];
    dq_translation(tm, tv);
    CHECK(fabs(tv[0] - 1.5) < 1e-12 && fabs(tv[1] + 2.0) < 1e-12 &&
          fabs(tv[2] - 0.5) < 1e-12, "sclerp pure translation midpoint linear");
    CHECK(fabs(qnorm4(tm) - 1.0) < 1e-12, "sclerp pure translation unit quat");

    /* Screw motion: the midpoint must NOT be the component-wise dual lerp. */
    double mid[8];
    CHECK(wubu_dualquat_sclerp(a, b, 0.5, mid) == 0, "sclerp screw midpoint returns 0");
    double naive[8];
    for (int i = 0; i < 8; i++) naive[i] = 0.5 * (a[i] + b[i]);
    double nv = 0.0;
    for (int i = 0; i < 8; i++) nv += naive[i] * naive[i];
    nv = sqrt(nv);
    for (int i = 0; i < 8; i++) naive[i] /= nv;
    double diff = 0.0;
    for (int i = 0; i < 8; i++) diff += (mid[i] - naive[i]) * (mid[i] - naive[i]);
    CHECK(diff > 1e-6, "sclerp screw midpoint differs from component-wise lerp");

    /* Shortest arc: negating both parts of b yields the same midpoint. */
    double bneg[8];
    for (int i = 0; i < 8; i++) bneg[i] = -b[i];
    double midn[8];
    CHECK(wubu_dualquat_sclerp(a, bneg, 0.5, midn) == 0, "sclerp negated returns 0");
    double d2 = 0.0;
    for (int i = 0; i < 8; i++) d2 += (mid[i] - midn[i]) * (mid[i] - midn[i]);
    CHECK(d2 < 1e-12, "sclerp shortest arc sign-invariant");

    /* Zero-norm input is rejected. */
    double bad[8] = { 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
    CHECK(wubu_dualquat_sclerp(bad, b, 0.5, out) == -1, "sclerp rejects zero norm");
}

static void test_block_interp(void)
{
    float a4[4] = { 1.0f, 0.0f, 0.0f, 0.0f };
    float b4[4] = { 0.70710678f, 0.70710678f, 0.0f, 0.0f };
    const float *blocks4[2] = { a4, b4 };
    float out4[4];
    CHECK(wubu_quat_interp_blocks(blocks4, 2u, 4u, out4) == 0,
          "block interp 4-float returns 0");
    double da[4] = { 1.0, 0.0, 0.0, 0.0 };
    double db[4] = { 0.7071067811865476, 0.7071067811865476, 0.0, 0.0 };
    double want[4];
    wubu_quat_slerp(da, db, 0.5, want);
    for (int i = 0; i < 4; i++)
        CHECK(fabs((double)out4[i] - want[i]) < 1e-6, "block interp matches slerp midpoint");

    /* 8-float (qL, qR) pair */
    float a8[8] = { 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f };
    float b8[8] = { 0.70710678f, 0.0f, 0.70710678f, 0.0f,
                    0.70710678f, 0.70710678f, 0.0f, 0.0f };
    const float *blocks8[2] = { a8, b8 };
    float out8[8];
    CHECK(wubu_quat_interp_blocks(blocks8, 2u, 8u, out8) == 0,
          "block interp 8-float returns 0");
    double nL = 0.0, nR = 0.0;
    for (int i = 0; i < 4; i++) nL += (double)out8[i] * out8[i];
    for (int i = 4; i < 8; i++) nR += (double)out8[i] * out8[i];
    CHECK(fabs(nL - 1.0) < 1e-6 && fabs(nR - 1.0) < 1e-6,
          "block interp 8-float keeps both quaternions unit");

    /* Unsupported size and malformed block fail closed, leaving out untouched. */
    float sentinel[5] = { 9.0f, 9.0f, 9.0f, 9.0f, 9.0f };
    CHECK(wubu_quat_interp_blocks(blocks4, 2u, 5u, sentinel) == -1,
          "block interp rejects unsupported size");
    CHECK(sentinel[0] == 9.0f, "block interp leaves out untouched on size error");
    float zero4[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    const float *badblocks[2] = { a4, zero4 };
    CHECK(wubu_quat_interp_blocks(badblocks, 2u, 4u, sentinel) == -1,
          "block interp rejects malformed block");
}

static void test_nest_merge_quat_path(void)
{
    WuBuNestCfg cfg;
    wubu_nest_default_cfg(&cfg);
    CHECK(cfg.quat_shell_interp == true, "quat_shell_interp is on by default");

    /* d == 4 quaternion nest rotation: merge must route the rotation slice
     * through SLERP and leave both quaternions unit norm. */
    WuBuConfig mc = wubu_preset(WUBU_SCALE_TINY);
    mc.n_layers = 2u;
    mc.d_model = 4u;
    mc.n_heads = 1u;
    mc.d_ff = 8u;
    mc.ctx_len = 16u;
    mc.vocab_size = WUBU_MODEL_VOCAB;
    mc.nest_transition = 1u;
    mc.curv_router = 0u;

    WuBuModel rec, don;
    memset(&rec, 0, sizeof(rec));
    memset(&don, 0, sizeof(don));
    if (wubu_init(&rec, &mc, 11ULL) != 0 || wubu_init(&don, &mc, 23ULL) != 0) {
        CHECK(0, "d=4 tiny model init");
        wubu_free(&rec);
        wubu_free(&don);
        return;
    }
    CHECK(rec.lo_nest_rot != SIZE_MAX, "d=4 model has a nest rotation slice");

    /* Make the receiver rotation a known quaternion pair to verify blending
     * happens (non-identity donor rotation). */
    float *rl = rec.params + rec.off_layers + (size_t)0u * rec.layer_stride + rec.lo_nest_rot;
    float *dl = don.params + don.off_layers + (size_t)0u * don.layer_stride + don.lo_nest_rot;
    for (int i = 0; i < 4; i++) {
        rl[i] = (i == 0) ? 1.0f : 0.0f;
        dl[i] = (i == 0) ? 0.70710678f : (i == 1 ? 0.70710678f : 0.0f);
    }

    uint8_t anchors[512];
    const char *text = "the quick brown fox jumps over the lazy dog 0123456789 ";
    size_t tl = strlen(text);
    for (size_t i = 0; i < sizeof(anchors); i++) anchors[i] = (uint8_t)text[i % tl];

    WuBuNestCfg ncfg;
    wubu_nest_default_cfg(&ncfg);
    ncfg.max_anchors = 32u;
    ncfg.anchor_chunk = 32u;
    ncfg.n_chunks = 4u;
    ncfg.match_cka = 1e-6; /* every donor shell is redundant -> fuse */

    WuBuNestReport rep;
    WuBuModel *donors[1] = { &don };
    int rc = wubu_nest_merge(&rec, donors, 1u, anchors, sizeof(anchors), &ncfg, &rep);
    CHECK(rc == 0, "d=4 nest merge returns 0");
    if (rc == 0) {
        CHECK(rep.quat_slerp_blocks >= 1u, "nest merge routed at least one SLERP block");
        CHECK(rep.fused_shells >= 1u, "nest merge fused at least one shell");

        /* Fused shell lands at old_layers + slot (slot 0 for the first). */
        const uint32_t new_layer = rep.receiver_layers;
        if (new_layer < rec.cfg.n_layers) {
            const float *q = rec.params + rec.off_layers +
                             (size_t)new_layer * rec.layer_stride + rec.lo_nest_rot;
            double nL = 0.0, nR = 0.0;
            for (int i = 0; i < 4; i++) nL += (double)q[i] * q[i];
            for (int i = 4; i < 8; i++) nR += (double)q[i] * q[i];
            CHECK(fabs(nL - 1.0) < 1e-5, "merged qL is unit norm");
            CHECK(fabs(nR - 1.0) < 1e-5, "merged qR is unit norm");
        }
    }

    /* --no-quat-shell-interp keeps the Euclidean midpoint for the slice. */
    WuBuModel rec2, don2;
    memset(&rec2, 0, sizeof(rec2));
    memset(&don2, 0, sizeof(don2));
    if (wubu_init(&rec2, &mc, 11ULL) == 0 && wubu_init(&don2, &mc, 23ULL) == 0) {
        WuBuNestCfg ncfg2 = ncfg;
        ncfg2.quat_shell_interp = false;
        WuBuNestReport rep2;
        WuBuModel *donors2[1] = { &don2 };
        if (wubu_nest_merge(&rec2, donors2, 1u, anchors, sizeof(anchors),
                            &ncfg2, &rep2) == 0) {
            CHECK(rep2.quat_slerp_blocks == 0u,
                  "no-quat-shell-interp routes zero SLERP blocks");
            CHECK(rep2.quat_fallback_blocks == rep2.fused_shells,
                  "no-quat-shell-interp counts every fused shell as fallback");
        } else {
            CHECK(0, "d=4 nest merge (euclid arm) returns 0");
        }
    }
    wubu_free(&rec2);
    wubu_free(&don2);
    wubu_free(&rec);
    wubu_free(&don);
}

int main(void)
{
    test_slerp_invariants();
    test_sclerp_invariants();
    test_block_interp();
    test_nest_merge_quat_path();
    if (failures) {
        printf("quat_interp: %d FAILURE(S)\n", failures);
        return 1;
    }
    printf("quat_interp: all invariants PASS\n");
    return 0;
}
