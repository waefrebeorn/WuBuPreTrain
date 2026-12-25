/*
 * test_omni_world.c -- Focused deterministic tests for OMNI-059 .. OMNI-078.
 * Pure C11. Builds with -O2 -Wall -Wextra -Werror and ASan+UBSan.
 */
#include "wubu_omni_world.h"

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

static int vec_inside(double c, const double *x, size_t dim)
{
    return c * wubu_world_norm_sq(x, dim) < 1.0;
}

static double vec_norm(const double *x, size_t dim)
{
    return sqrt(wubu_world_norm_sq(x, dim));
}

static double ball_bn2(double c, const double *x, size_t dim)
{
    return c * wubu_world_norm_sq(x, dim);
}

static int all_finite(const double *x, size_t n)
{
    for (size_t i = 0; i < n; i++) {
        if (!isfinite(x[i])) return 0;
    }
    return 1;
}

/* ═══════════════════════════════════════════════════════════════════════════
 * Core geometry consistency
 * ═══════════════════════════════════════════════════════════════════════════ */

static void test_core_geometry(void)
{
    const double c = 1.0;
    const size_t dim = 3;
    double v[3] = {0.30, -0.20, 0.10};
    double x[3] = {0.25, 0.10, -0.05};
    double y[3] = {-0.10, 0.30, 0.20};
    double e[3], l[3], back[3], tmp[3];

    wubu_world_exp_zero(c, v, e, dim);
    CHECK(all_finite(e, dim), "exp_zero finite");
    wubu_world_log_zero(c, e, l, dim);
    CHECK(all_finite(l, dim), "log_zero finite");
    for (size_t i = 0; i < dim; i++) CHECK_NEAR(l[i], v[i], 1e-10, "exp/log roundtrip");

    wubu_world_log_at(c, x, y, tmp, dim);
    wubu_world_exp_at(c, x, tmp, back, dim);
    CHECK(all_finite(back, dim), "exp_at finite");
    for (size_t i = 0; i < dim; i++) CHECK_NEAR(back[i], y[i], 1e-10, "exp_at/log_at roundtrip");

    double zero[3] = {0.0, 0.0, 0.0};
    wubu_world_mobius_add(c, x, zero, tmp, dim);
    CHECK(all_finite(tmp, dim), "mobius_add finite");
    for (size_t i = 0; i < dim; i++) CHECK_NEAR(tmp[i], x[i], 1e-12, "mobius identity");

    double u[3] = {0.20, -0.10, 0.05};
    double w[3] = {0.30, 0.20, -0.15};
    double gyr[3];
    wubu_world_gyration(c, u, v, w, gyr, dim);
    CHECK(all_finite(gyr, dim), "gyration finite");
    CHECK_NEAR(vec_norm(gyr, dim), vec_norm(w, dim), 1e-9, "gyration orthogonality");

    double pt[3];
    wubu_world_parallel_transport(c, x, y, v, pt, dim);
    CHECK(all_finite(pt, dim), "parallel transport finite");
    double lx = wubu_world_conformal(c, x, dim);
    double ly = wubu_world_conformal(c, y, dim);
    CHECK_NEAR(ly * vec_norm(pt, dim), lx * vec_norm(v, dim), 1e-8,
               "parallel transport isometry");

    double dist_xy = wubu_world_distance(c, x, y, dim);
    double dist_yx = wubu_world_distance(c, y, x, dim);
    CHECK(isfinite(dist_xy) && dist_xy >= 0.0, "distance finite non-negative");
    CHECK_NEAR(dist_xy, dist_yx, 1e-12, "distance symmetry");
    CHECK_NEAR(wubu_world_distance(c, x, x, dim), 0.0, 1e-12, "distance self zero");

    const double *pts[2] = {x, x};
    double weights[2] = {0.3, 0.7};
    double mid[3];
    CHECK(wubu_world_einstein_midpoint(c, pts, weights, 2, dim, mid) == 0,
          "einstein midpoint allocates");
    for (size_t i = 0; i < dim; i++) CHECK_NEAR(mid[i], x[i], 1e-10, "einstein identical points");
}

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-059 temporal consistency, context, causal transport
 * ═══════════════════════════════════════════════════════════════════════════ */

static void test_omni_059_temporal(void)
{
    WuBuWorldCfg cfg;
    wubu_world_default_cfg(&cfg, 4);
    const size_t dim = 4;
    double identical[2 * dim];
    memset(identical, 0, sizeof(identical));
    CHECK_NEAR(wubu_world_flicker_loss(identical, 2, dim), 0.0, 1e-15,
               "OMNI-059 identical frames zero flicker");

    double changed[2 * dim];
    memset(changed, 0, sizeof(changed));
    changed[dim] = 0.2;
    double flicker = wubu_world_flicker_loss(changed, 2, dim);
    CHECK_NEAR(flicker, 0.05, 1e-12, "OMNI-059 mean L1 temporal difference");
    CHECK_NEAR(cfg.flicker_weight * flicker, 0.05, 1e-12, "OMNI-059 configurable flicker weight");

    /* Multi-frame context conditioning in tangent space. */
    const double c = 1.0;
    double frames[3 * 2] = {
        0.10, 0.0,
        0.50, 0.0,
        0.50, 0.0
    };
    double ctx[3 * 2];
    CHECK(wubu_world_temporal_context(frames, 3, 2, c, 1, 0.5, ctx) == 0,
          "OMNI-059 temporal context runs");
    CHECK(all_finite(ctx, 6), "OMNI-059 temporal context finite");
    CHECK_NEAR(ctx[0], frames[0], 1e-12, "OMNI-059 first frame anchored");
    CHECK(vec_norm(ctx + 2, 2) < vec_norm(frames + 2, 2),
          "OMNI-059 context smooths spike");
    CHECK(vec_inside(c, ctx + 2, 2), "OMNI-059 context stays inside ball");
    for (size_t i = 0; i < 3; i++) CHECK(vec_inside(c, ctx + i * 2, 2) != 0, "OMNI-059 ctx ball");

    /* Causal frame-to-frame hyperbolic transport. */
    double out[3 * 2];
    CHECK(wubu_world_causal_transport(frames, 3, 2, c, 0.5, out) == 0,
          "OMNI-059 causal transport runs");
    CHECK(all_finite(out, 6), "OMNI-059 causal transport finite");
    CHECK_NEAR(out[0], frames[0], 1e-12, "OMNI-059 causal anchor frame");
    double x1 = out[2];
    CHECK(x1 > 0.10 && x1 < 0.50, "OMNI-059 gated transport remains between frames");
    CHECK(vec_inside(c, out + 2, 2), "OMNI-059 transport stays inside ball");

    double full[3 * 2];
    CHECK(wubu_world_causal_transport(frames, 3, 2, c, 1.0, full) == 0,
          "OMNI-059 full-gate transport runs");
    for (size_t i = 0; i < 3 * 2; i++) CHECK_NEAR(full[i], frames[i], 1e-9,
                                                   "OMNI-059 full gate recovers frames");

    printf("[metric] OMNI-059 flicker=%.6f smooth_chi=%.6f spike_chi=%.6f\n",
           flicker, wubu_world_operating_point(c, ctx + 2, 2),
           wubu_world_operating_point(c, frames + 2, 2));
}

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-060 episodic keyframe bank
 * ═══════════════════════════════════════════════════════════════════════════ */

static void test_omni_060_episodic(void)
{
    WuBuWorldEpisodicBank bank;
    CHECK(wubu_world_episodic_init(&bank, 2, 4, 1.0) == 0, "OMNI-060 init");
    const double keys[5][2] = {
        {0.10, 0.0}, {0.50, 0.0}, {-0.10, 0.0}, {0.0, 0.40}, {0.20, 0.0}
    };
    for (int i = 0; i < 5; i++) {
        CHECK(wubu_world_episodic_push(&bank, keys[i], (double)i) == 0,
              "OMNI-060 push");
    }
    CHECK(bank.count == 4, "OMNI-060 bounded capacity holds");

    double query[2] = {0.45, 0.0};
    size_t indices[2] = {99, 99};
    size_t found = wubu_world_episodic_retrieve(&bank, query, 2, indices);
    CHECK(found == 2, "OMNI-060 top-k retrieval count");
    CHECK(indices[0] == 1, "OMNI-060 nearest keyframe slot");
    CHECK(indices[1] == 0, "OMNI-060 second nearest keyframe slot");

    double fused[2];
    CHECK(wubu_world_episodic_recall_fuse(&bank, query, 2, fused, NULL) == 0,
          "OMNI-060 recall fusion");
    CHECK(all_finite(fused, 2), "OMNI-060 fused centroid finite");
    CHECK(vec_inside(1.0, fused, 2), "OMNI-060 recalled ball inside parent");
    CHECK(fused[0] > 0.20 && fused[0] < 0.50, "OMNI-060 fused centroid between recalled keys");

    wubu_world_episodic_free(&bank);
    CHECK(bank.keys == NULL && bank.count == 0, "OMNI-060 free resets");

    printf("[metric] OMNI-060 retrieved_slots=(%zu,%zu) fused_radius=%.6f\n",
           indices[0], indices[1], vec_norm(fused, 2));
}

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-061 / 062 / 063 / 071 nested tree, curvature, cross transport
 * ═══════════════════════════════════════════════════════════════════════════ */

static void test_omni_061_to_063_tree(void)
{
    WuBuWorldCfg cfg;
    wubu_world_default_cfg(&cfg, 3);
    WuBuWorldTree tree;
    CHECK(wubu_world_tree_init(&tree, 3, cfg.parent_curvature,
                               cfg.parent_radius_scale, &cfg) == 0,
          "OMNI-061 tree init");
    CHECK(tree.n_balls == WUBU_WORLD_MAX_MODALITIES, "OMNI-061 all modality balls present");

    double x[3] = {0.4, 0.2, -0.1};
    double lifted[3];
    CHECK(wubu_world_tree_lift(&tree, WUBU_WORLD_MOD_IMAGE, x, lifted) == 0,
          "OMNI-061 lift image ball");
    CHECK(all_finite(lifted, 3), "OMNI-061 lifted point finite");
    for (size_t i = 0; i < 3; i++) {
        CHECK_NEAR(lifted[i], x[i], 1e-9, "OMNI-061 equal curvature lift identity");
    }

    /* Zephyr child curvature differs -> still lands inside parent ball. */
    double z[3] = {0.45, -0.2, 0.1};
    CHECK(wubu_world_tree_lift(&tree, WUBU_WORLD_MOD_ZEPHYR, z, lifted) == 0,
          "OMNI-061 lift zephyr ball");
    CHECK(vec_inside(tree.parent_curvature, lifted, 3),
          "OMNI-061 cross-curvature lift inside parent ball");

    /* Orthonormal rotation on the 2D subspace. */
    double theta = 0.6;
    double rot[9] = {
        cos(theta), -sin(theta), 0.0,
        sin(theta),  cos(theta), 0.0,
        0.0,         0.0,        1.0
    };
    CHECK(wubu_world_tree_set_rotation(&tree, WUBU_WORLD_MOD_IMAGE, rot) == 0,
          "OMNI-061 set orthonormal rotation");
    double rotated[3];
    CHECK(wubu_world_tree_lift(&tree, WUBU_WORLD_MOD_IMAGE, x, rotated) == 0,
          "OMNI-061 rotated lift");
    CHECK_NEAR(vec_norm(rotated, 3), vec_norm(x, 3), 1e-9,
               "OMNI-061 rotation preserves radius");

    /* OMNI-063 exact cross-curvature transport + inverse. */
    const double c_child = 2.0;
    const double c_parent = 0.5;
    double child_pt[3] = {0.25, 0.05, -0.05};
    double parent_pt[3], round[3];
    wubu_world_transport_cross(c_child, 1.0, NULL, c_parent, child_pt, parent_pt, 3);
    CHECK(vec_inside(c_parent, parent_pt, 3),
          "OMNI-063 transport stays inside parent ball");
    wubu_world_transport_cross(c_parent, 1.0, NULL, c_child, parent_pt, round, 3);
    for (size_t i = 0; i < 3; i++) CHECK_NEAR(round[i], child_pt[i], 1e-9,
                                               "OMNI-063 transport inverse exact");

    /* OMNI-062 golden-ratio shell schedule with per-modality floor. */
    double shells[WUBU_WORLD_MAX_SHELLS];
    CHECK(wubu_world_shell_schedule(&cfg.modality[WUBU_WORLD_MOD_TEXT], 6, shells) == 0,
          "OMNI-062 shell schedule");
    CHECK_NEAR(shells[0], cfg.modality[WUBU_WORLD_MOD_TEXT].curvature, 1e-12,
               "OMNI-062 first shell curvature");
    int monotone = 1;
    int above_floor = 1;
    int distinct = 0;
    for (size_t i = 1; i < 6; i++) {
        if (shells[i] > shells[i - 1] + 1e-12) monotone = 0;
        if (fabs(shells[i] - shells[i - 1]) > 1e-9) distinct++;
        if (shells[i] + 1e-12 < cfg.modality[WUBU_WORLD_MOD_TEXT].curvature_min) {
            above_floor = 0;
        }
    }
    CHECK(monotone, "OMNI-062 shell curvatures non-increasing");
    CHECK(above_floor, "OMNI-062 curvature floor respected");
    CHECK(distinct >= 2, "OMNI-062 shells distinct before floor");

    double raw0 = wubu_world_curvature_from_raw(0.0, 0.05);
    double raw1 = wubu_world_curvature_from_raw(1.0, 0.05);
    CHECK(raw0 >= 0.05 && raw1 > raw0, "OMNI-062 learnable curvature floor");
    cfg.modality[WUBU_WORLD_MOD_TEXT].curvature_lr_scale = 2.5;
    CHECK_NEAR(wubu_world_curvature_lr(0.01, &cfg.modality[WUBU_WORLD_MOD_TEXT]),
               0.025, 1e-12, "OMNI-062 decoupled curvature LR");

    wubu_world_tree_free(&tree);
    CHECK(tree.n_balls == 0, "OMNI-061 tree free");

    printf("[metric] OMNI-062 shells=(%.4f,%.4f,%.4f) transport_roundtrip=%.3g\n",
           shells[0], shells[1], shells[2],
           fabs(round[0] - child_pt[0]));
}

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-064 / 065 / 066 operating point, angular/radial, hierarchy, pooling
 * ═══════════════════════════════════════════════════════════════════════════ */

static void test_omni_064_to_066(void)
{
    WuBuWorldCfg cfg;
    wubu_world_default_cfg(&cfg, 2);
    const double c = 1.0;

    double at_target[2] = {0.6, 0.0};
    double near_edge[2] = {0.98, 0.0};
    double chi = wubu_world_operating_point(c, at_target, 2);
    CHECK_NEAR(chi, 0.6, 1e-12, "OMNI-064 chi = sqrt(c) rho");
    CHECK(wubu_world_operating_loss(c, at_target, 2, &cfg) < 1e-12,
          "OMNI-064 loss zero at target chi");
    CHECK(wubu_world_operating_loss(c, near_edge, 2, &cfg) > 0.01,
          "OMNI-064 boundary guard raises loss");

    /* OMNI-065 angular vs radial separation. */
    double aligned[2] = {0.3, 0.0};
    double orthogonal[2] = {0.0, 0.3};
    CHECK_NEAR(wubu_world_angular_loss(c, at_target, aligned, 2), 0.0, 1e-12,
               "OMNI-065 aligned angular loss zero");
    CHECK_NEAR(wubu_world_angular_loss(c, at_target, orthogonal, 2), 1.0, 1e-12,
               "OMNI-065 orthogonal angular loss one");

    double sensory[2] = {0.7, 0.0};
    double concept[2] = {0.1, 0.0};
    double good_radial = wubu_world_radial_order_loss(c, concept, sensory, 2, 0.15);
    double bad_radial = wubu_world_radial_order_loss(c, sensory, concept, 2, 0.15);
    CHECK_NEAR(good_radial, 0.0, 1e-12, "OMNI-065 radial order satisfied");
    CHECK(bad_radial > 1.0, "OMNI-065 reversed radial order penalized");

    double angular_term = 0.0, radial_term = 0.0;
    double combined = wubu_world_angular_radial_loss(c, concept, sensory, 2,
                                                     &cfg, &angular_term,
                                                     &radial_term);
    CHECK_NEAR(combined, cfg.angular_weight * angular_term +
                              cfg.radial_weight * cfg.radial_slope * radial_term,
               1e-12, "OMNI-065 combined loss decomposition");

    /* OMNI-066 multi-scale nested ball pooling + radial hierarchy prior. */
    double tokens[4 * 2] = {
        0.70, 0.0,
        0.68, 0.0,
        0.0, 0.0,
        -0.20, 0.0
    };
    uint32_t levels[4] = {0, 0, 1, 2};
    double pooled[3 * 2];
    CHECK(wubu_world_multiscale_pool(c, tokens, levels, 4, 3, 2, pooled) == 0,
          "OMNI-066 multi-scale pool");
    CHECK(all_finite(pooled, 6), "OMNI-066 pooled levels finite");
    CHECK(vec_norm(pooled, 2) > vec_norm(pooled + 2 * 2, 2),
          "OMNI-066 sensory shell outside concept shell");

    double ordered_points[4 * 2] = {
        0.70, 0.0,
        0.66, 0.0,
        0.30, 0.0,
        0.0, 0.0
    };
    uint32_t ordered_counts[3] = {2, 1, 1};
    double h_loss = wubu_world_hierarchy_loss(c, ordered_points, ordered_counts,
                                              3, 2, &cfg);
    CHECK_NEAR(h_loss, 0.0, 1e-12, "OMNI-066 hierarchy satisfied");

    double reversed_points[4 * 2] = {
        0.0, 0.0,
        0.30, 0.0,
        0.66, 0.0,
        0.70, 0.0
    };
    uint32_t reversed_counts[3] = {1, 1, 2};
    double h_bad = wubu_world_hierarchy_loss(c, reversed_points, reversed_counts,
                                             3, 2, &cfg);
    CHECK(h_bad > 0.1, "OMNI-066 hierarchy violation penalized");

    printf("[metric] OMNI-064 target_loss=%.3g edge_loss=%.6f "
           "OMNI-066 sensory_chi=%.4f concept_chi=%.4f h_bad=%.6f\n",
           wubu_world_operating_loss(c, at_target, 2, &cfg),
           wubu_world_operating_loss(c, near_edge, 2, &cfg),
           wubu_world_operating_point(c, pooled, 2),
           wubu_world_operating_point(c, pooled + 4, 2), h_bad);
}

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-067 / 068 / 069 / 074 fusion, SigLIP, prototypes, dropout, uncertainty
 * ═══════════════════════════════════════════════════════════════════════════ */

static void test_omni_067_to_069_and_074(void)
{
    WuBuWorldCfg cfg;
    wubu_world_default_cfg(&cfg, 2);
    const double c = 1.0;

    /* OMNI-067 Einstein midpoint fusion. */
    double p0[2] = {0.0, 0.0};
    double p1[2] = {0.6, 0.0};
    const double *pts[2] = {p0, p1};
    double fused[2];
    CHECK(wubu_world_einstein_midpoint(c, pts, NULL, 2, 2, fused) == 0,
          "OMNI-067 uniform fusion");
    CHECK(vec_inside(c, fused, 2), "OMNI-067 fused point inside ball");
    CHECK(fused[0] > 0.0 && fused[0] < 0.6, "OMNI-067 midpoint between inputs");

    /* OMNI-074 uncertainty weights down-weight boundary points. */
    double u_origin = wubu_world_uncertainty(c, p0, 2);
    double u_edge = wubu_world_uncertainty(c, p1, 2);
    CHECK(u_origin < u_edge, "OMNI-074 boundary more uncertain");
    double r_origin = wubu_world_reliability(c, p0, 2, cfg.uncertainty_temperature);
    double r_edge = wubu_world_reliability(c, p1, 2, cfg.uncertainty_temperature);
    CHECK(r_origin > r_edge, "OMNI-074 boundary less reliable");

    double conf[2] = {1.0, 1.0};
    double fusion_points[4] = {0.0, 0.0, 0.6, 0.0};
    double rel_fused[2];
    CHECK(wubu_world_fusion_with_reliability(c, fusion_points, conf, 2, 2,
                                             cfg.uncertainty_temperature,
                                             rel_fused) == 0,
          "OMNI-074 reliability fusion runs");
    double plain_fused[2];
    wubu_world_einstein_midpoint(c, pts, NULL, 2, 2, plain_fused);
    CHECK(vec_norm(rel_fused, 2) < vec_norm(plain_fused, 2),
          "OMNI-074 reliability pulls fusion toward confident modality");

    /* OMNI-068 hyperbolic SigLIP pairwise contrastive head. */
    double pos_u[2] = {0.30, 0.0};
    double pos_v[2] = {0.32, 0.0};
    double neg_u[2] = {0.30, 0.0};
    double neg_v[2] = {-0.40, 0.3};
    double good_loss = 0.0, bad_loss = 0.0;
    CHECK(wubu_world_siglip_loss(c, pos_u, pos_v, neg_u, neg_v, 1, 2,
                                 cfg.siglip_temperature, cfg.siglip_bias,
                                 &good_loss) == 0,
          "OMNI-068 siglip good pair");
    CHECK(wubu_world_siglip_loss(c, pos_u, neg_v, neg_u, pos_v, 1, 2,
                                 cfg.siglip_temperature, cfg.siglip_bias,
                                 &bad_loss) == 0,
          "OMNI-068 siglip swapped pair");
    CHECK(good_loss < bad_loss, "OMNI-068 contrastive loss orders pairs");
    CHECK_NEAR(wubu_world_siglip_pair_loss(c, pos_u, pos_u, 2, true, 1.0, 0.0),
               log(2.0), 1e-12, "OMNI-068 pair loss log(2) at zero distance");

    /* OMNI-069 hyperbolic prototype anchors + alignment + EMA update. */
    WuBuWorldPrototypes proto;
    double anchors[4] = {0.30, 0.0, -0.30, 0.0};
    CHECK(wubu_world_prototype_init(&proto, 2, 2, c, anchors) == 0,
          "OMNI-069 prototype init");
    double tok0[2] = {0.31, 0.02};
    double tok1[2] = {-0.29, -0.01};
    double probs[2];
    uint32_t best = 99;
    CHECK(wubu_world_prototype_assign(&proto, tok0, cfg.prototype_temperature,
                                      probs, &best) == 0,
          "OMNI-069 prototype assign");
    CHECK(best == 0 && probs[0] > probs[1], "OMNI-069 prototype routing");
    CHECK_NEAR(probs[0] + probs[1], 1.0, 1e-12, "OMNI-069 assignment probabilities sum one");

    double both_tokens[4] = {tok0[0], tok0[1], tok1[0], tok1[1]};
    uint32_t labels_good[2] = {0, 1};
    uint32_t labels_bad[2] = {1, 0};
    double align_good = wubu_world_prototype_align_loss(&proto, both_tokens,
                                                         labels_good, 2,
                                                         cfg.prototype_temperature);
    double align_bad = wubu_world_prototype_align_loss(&proto, both_tokens,
                                                        labels_bad, 2,
                                                        cfg.prototype_temperature);
    CHECK(align_good < align_bad, "OMNI-069 prototype alignment orders labels");

    double target[2] = {0.60, 0.0};
    double before = wubu_world_distance(c, proto.anchors, target, 2);
    CHECK(wubu_world_prototype_ema_update(&proto, 0, target, cfg.prototype_ema) == 0,
          "OMNI-069 prototype EMA update");
    double after = wubu_world_distance(c, proto.anchors, target, 2);
    CHECK(after < before, "OMNI-069 EMA anchor moves toward target");
    CHECK(vec_inside(c, proto.anchors, 2), "OMNI-069 anchor remains in ball");

    /* Modality dropout + masked reconstruction loss. */
    uint64_t rng = cfg.dropout_seed;
    uint8_t keep[64];
    CHECK(wubu_world_modality_dropout(64, 0.0, &rng, keep) == 0,
          "OMNI-069 dropout runs");
    int all_kept = 1;
    for (size_t i = 0; i < 64; i++) all_kept &= (keep[i] == 1);
    CHECK(all_kept, "OMNI-069 zero dropout keeps all");

    rng = cfg.dropout_seed;
    CHECK(wubu_world_modality_dropout(64, 1.0, &rng, keep) == 0,
          "OMNI-069 full dropout runs");
    int all_dropped = 1;
    for (size_t i = 0; i < 64; i++) all_dropped &= (keep[i] == 0);
    CHECK(all_dropped, "OMNI-069 full dropout drops all");

    uint64_t rng_a = 12345, rng_b = 12345;
    uint8_t mask_a[64], mask_b[64];
    wubu_world_modality_dropout(64, 0.5, &rng_a, mask_a);
    wubu_world_modality_dropout(64, 0.5, &rng_b, mask_b);
    CHECK(memcmp(mask_a, mask_b, sizeof(mask_a)) == 0,
          "OMNI-069 dropout deterministic");
    int mixed = 0;
    for (size_t i = 0; i < 64; i++) mixed |= (mask_a[i] ? 1 : 2);
    CHECK(mixed == 3, "OMNI-069 stochastic dropout mixes kept/dropped");

    double original[3 * 2] = {0.1, 0.2, 0.3, 0.4, 0.5, 0.6};
    double recon_same[3 * 2];
    memcpy(recon_same, original, sizeof(original));
    double recon_bad[3 * 2];
    for (size_t i = 0; i < 6; i++) recon_bad[i] = original[i] + 1.0;
    uint8_t drop_all[3] = {0, 0, 0};
    uint8_t keep_all[3] = {1, 1, 1};
    CHECK_NEAR(wubu_world_reconstruction_loss(original, recon_same, 3, 2, drop_all),
               0.0, 1e-15, "OMNI-069 reconstruction exact zero");
    CHECK_NEAR(wubu_world_reconstruction_loss(original, recon_bad, 3, 2, drop_all),
               1.0, 1e-12, "OMNI-069 reconstruction MSE on dropped tokens");
    CHECK_NEAR(wubu_world_reconstruction_loss(original, recon_bad, 3, 2, keep_all),
               0.0, 1e-15, "OMNI-069 kept tokens excluded from reconstruction");

    wubu_world_prototype_free(&proto);

    printf("[metric] OMNI-067 fused_chi=%.4f OMNI-068 siglip_good=%.5f bad=%.5f "
           "OMNI-069 align_good=%.5f bad=%.5f\n",
           wubu_world_operating_point(c, fused, 2), good_loss, bad_loss,
           align_good, align_bad);
}

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-070 / 071 / 072 gyro composition, tangent lift, product heads
 * ═══════════════════════════════════════════════════════════════════════════ */

static void test_omni_070_to_072(void)
{
    WuBuWorldCfg cfg;
    wubu_world_default_cfg(&cfg, 2);
    WuBuWorldTree tree;
    CHECK(wubu_world_tree_init(&tree, 2, cfg.parent_curvature,
                               cfg.parent_radius_scale, &cfg) == 0,
          "OMNI-071 tree init");
    const double c = 1.0;

    /* OMNI-071 adaptive tangent-lift beta. */
    double beta_mid = wubu_world_adaptive_beta(0.0, 0.25, 1.75);
    double beta_hi = wubu_world_adaptive_beta(10.0, 0.25, 1.75);
    double beta_lo = wubu_world_adaptive_beta(-10.0, 0.25, 1.75);
    CHECK_NEAR(beta_mid, 1.0, 1e-12, "OMNI-071 midpoint beta");
    CHECK(beta_hi < 1.75 && beta_hi > beta_mid, "OMNI-071 upper soft bound");
    CHECK(beta_lo > 0.25 && beta_lo < beta_mid, "OMNI-071 lower soft bound");

    double huge[2] = {100.0, 100.0};
    double lifted[2];
    wubu_world_tangent_lift(c, huge, 2, 1.0, lifted);
    CHECK(vec_inside(c, lifted, 2), "OMNI-071 tangent lift interior");
    CHECK(wubu_world_operating_point(c, lifted, 2) < 0.9999999,
          "OMNI-071 lift avoids boundary saturation");

    CHECK(wubu_world_tree_set_beta_raw(&tree, WUBU_WORLD_MOD_IMAGE, -5.0) == 0,
          "OMNI-071 set per-modality beta raw");
    double query[2] = {0.4, 0.2};
    double lift_low[2], lift_high[2];
    wubu_world_modality_lift(&tree, WUBU_WORLD_MOD_IMAGE, query, lift_low);
    CHECK(wubu_world_tree_set_beta_raw(&tree, WUBU_WORLD_MOD_IMAGE, 5.0) == 0,
          "OMNI-071 set high beta raw");
    wubu_world_modality_lift(&tree, WUBU_WORLD_MOD_IMAGE, query, lift_high);
    CHECK(wubu_world_operating_point(c, lift_high, 2) >
              wubu_world_operating_point(c, lift_low, 2),
          "OMNI-071 per-modality beta controls interior norm");

    /* OMNI-070 gyrovector relational composition. */
    double u[2] = {0.2, -0.1};
    double v[2] = {0.1, 0.3};
    double w[2] = {0.3, 0.2};
    double gyr[2];
    wubu_world_gyration(c, u, v, w, gyr, 2);
    CHECK_NEAR(vec_norm(gyr, 2), vec_norm(w, 2), 1e-9,
               "OMNI-070 gyration preserves norm");

    double visual[2] = {0.30, 0.0};
    double audio[2] = {0.20, 0.10};
    double action[2] = {0.0, 0.20};
    double composed[2];
    CHECK(wubu_world_gyro_compose(c, visual, audio, action, 1.0, 1.0, 1.0,
                                  2, composed) == 0,
          "OMNI-070 gyro compose");
    CHECK(vec_inside(c, composed, 2), "OMNI-070 composition inside ball");

    double zero_action[2] = {0.0, 0.0};
    double no_action[2];
    wubu_world_gyro_compose(c, visual, audio, zero_action, 1.0, 1.0, 1.0,
                            2, no_action);
    double swapped[2];
    wubu_world_gyro_compose(c, audio, visual, zero_action, 1.0, 1.0, 1.0,
                            2, swapped);
    CHECK(!(fabs(no_action[0] - swapped[0]) < 1e-9 &&
            fabs(no_action[1] - swapped[1]) < 1e-9),
          "OMNI-070 mobius composition non-commutative");

    /* OMNI-072 product-of-manifolds head split. */
    double vec[2] = {2.0, 0.0};
    double hyp[2], euc[2], sph[2];
    CHECK(wubu_world_head_project(WUBU_WORLD_HEAD_HYPERBOLIC, c, vec, 2, 1.0,
                                  hyp) == 0,
          "OMNI-072 hyperbolic head");
    CHECK(vec_inside(c, hyp, 2), "OMNI-072 hyperbolic head interior");
    CHECK(wubu_world_head_project(WUBU_WORLD_HEAD_EUCLIDEAN, c, vec, 2, 0.5,
                                  euc) == 0,
          "OMNI-072 euclidean head");
    CHECK_NEAR(euc[0], 1.0, 1e-12, "OMNI-072 euclidean metric scaling");
    CHECK(wubu_world_head_project(WUBU_WORLD_HEAD_SPHERICAL, c, vec, 2, 2.0,
                                  sph) == 0,
          "OMNI-072 spherical head");
    CHECK_NEAR(vec_norm(sph, 2), 2.0, 1e-12, "OMNI-072 spherical radius");

    wubu_world_tree_free(&tree);

    printf("[metric] OMNI-071 beta=(%.3f,%.3f,%.3f) lift_chi=%.6f "
           "OMNI-072 hyp_chi=%.6f sph_radius=%.4f\n",
           beta_lo, beta_mid, beta_hi,
           wubu_world_operating_point(c, lifted, 2),
           wubu_world_operating_point(c, hyp, 2), vec_norm(sph, 2));
}

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-073 cross-modal attention with modality-pair relative bias
 * ═══════════════════════════════════════════════════════════════════════════ */

static void test_omni_073_attention(void)
{
    WuBuWorldCfg cfg;
    wubu_world_default_cfg(&cfg, 2);
    WuBuWorldAttnBias bias;
    wubu_world_attn_bias_default(&bias, WUBU_WORLD_MAX_MODALITIES,
                                 cfg.attn_same_scale, cfg.attn_cross_scale);
    CHECK_NEAR(bias.inv_temp[WUBU_WORLD_MOD_TEXT][WUBU_WORLD_MOD_TEXT],
               cfg.attn_same_scale, 1e-12, "OMNI-073 same-modality scale");
    CHECK_NEAR(bias.inv_temp[WUBU_WORLD_MOD_TEXT][WUBU_WORLD_MOD_IMAGE],
               cfg.attn_cross_scale, 1e-12, "OMNI-073 cross-modality scale");

    const double c = 1.0;
    double query[2] = {0.05, 0.0};
    double keys[3 * 2] = {
        0.20, 0.0,
        0.20, 0.0,
        0.20, 0.0
    };
    uint32_t mods[3] = {WUBU_WORLD_MOD_IMAGE, WUBU_WORLD_MOD_IMAGE,
                        WUBU_WORLD_MOD_ZEPHYR};
    double weights[3], out[2];
    CHECK(wubu_world_cross_modal_attention(&bias, c, query, WUBU_WORLD_MOD_TEXT,
                                           keys, mods, 3, 2, weights, out) == 0,
          "OMNI-073 attention runs");
    CHECK_NEAR(weights[0] + weights[1] + weights[2], 1.0, 1e-12,
               "OMNI-073 attention weights sum one");
    for (size_t i = 0; i < 2; i++) CHECK_NEAR(out[i], keys[i], 1e-10,
                                               "OMNI-073 identical keys output");

    double varied_keys[3 * 2] = {
        0.10, 0.0,
        0.45, 0.0,
        0.45, 0.0
    };
    double base_weights[3];
    wubu_world_cross_modal_attention(&bias, c, query, WUBU_WORLD_MOD_TEXT,
                                     varied_keys, mods, 3, 2, base_weights, out);
    double base_cross = base_weights[2];

    bias.inv_temp[WUBU_WORLD_MOD_TEXT][WUBU_WORLD_MOD_ZEPHYR] = 0.25;
    double biased_weights[3];
    wubu_world_cross_modal_attention(&bias, c, query, WUBU_WORLD_MOD_TEXT,
                                     varied_keys, mods, 3, 2, biased_weights, out);
    CHECK(fabs(biased_weights[2] - base_cross) > 0.02,
          "OMNI-073 modality-pair bias changes attention");
    CHECK_NEAR(biased_weights[0] + biased_weights[1] + biased_weights[2], 1.0,
               1e-12, "OMNI-073 biased weights sum one");
    CHECK(vec_inside(c, out, 2), "OMNI-073 attention output in ball");

    printf("[metric] OMNI-073 cross_weight_base=%.4f biased=%.4f\n",
           base_cross, biased_weights[2]);
}

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-075 recursive loop refinement with orthogonal x_0 injection
 * ═══════════════════════════════════════════════════════════════════════════ */

static void test_omni_075_loops(void)
{
    const double c = 1.0;
    double state[2] = {0.20, 0.0};
    double sensory[2] = {0.0, 0.60};
    double delta = 0.0;
    CHECK(wubu_world_loop_refine(c, state, 2, sensory, 2, 0.2, 1.0, &delta) == 0,
          "OMNI-075 loop refine");
    CHECK(delta > 1e-6, "OMNI-075 loop changes state");
    CHECK(vec_inside(c, state, 2), "OMNI-075 state stays in ball");
    CHECK(state[1] > 0.0, "OMNI-075 injects orthogonal sensory component");

    /* Parallel sensory direction produces zero orthogonal injection. */
    double parallel_state[2] = {0.20, 0.0};
    double parallel_sensory[2] = {0.30, 0.0};
    double parallel_delta = 1.0;
    wubu_world_loop_refine(c, parallel_state, 2, parallel_sensory, 3, 0.2, 1.0,
                           &parallel_delta);
    CHECK_NEAR(parallel_delta, 0.0, 1e-12, "OMNI-075 parallel injection is orthogonal zero");

    double noop_state[2] = {0.20, 0.0};
    double noop_delta = 1.0;
    wubu_world_loop_refine(c, noop_state, 2, sensory, 0, 0.2, 1.0, &noop_delta);
    CHECK_NEAR(noop_delta, 0.0, 1e-15, "OMNI-075 zero loops no-op");

    printf("[metric] OMNI-075 delta=%.6f orth_delta=%.3g\n", delta, parallel_delta);
}

/* ═══════════════════════════════════════════════════════════════════════════
 * OMNI-076 / 077 / 078 loss weighting, gradnorm, AdaLN, conflict telemetry
 * ═══════════════════════════════════════════════════════════════════════════ */

static void test_omni_076_to_078(void)
{
    /* OMNI-076 per-modality token-count + entropy normalization. */
    uint32_t counts[2] = {10, 1000};
    double losses[2] = {5.0, 500.0}; /* same 0.5 per-token loss */
    double entropies[2] = {1.0, 1.0};
    double balance[2] = {1.0, 1.0};
    double balanced = wubu_world_balanced_modality_loss(losses, counts, entropies,
                                                        2, balance);
    CHECK_NEAR(balanced, 1.0, 1e-12, "OMNI-076 dense modality does not dominate");

    double balance2[2] = {1.0, 2.0};
    CHECK_NEAR(wubu_world_balanced_modality_loss(losses, counts, entropies, 2,
                                                 balance2),
               1.5, 1e-12, "OMNI-076 configurable balance weights");
    double entropies2[2] = {2.0, 1.0};
    CHECK_NEAR(wubu_world_balanced_modality_loss(losses, counts, entropies2, 2,
                                                 balance),
               0.75, 1e-12, "OMNI-076 entropy normalization");
    uint32_t zero_count[2] = {0, 1000};
    double only_loss[2] = {99.0, 500.0};
    CHECK_NEAR(wubu_world_balanced_modality_loss(only_loss, zero_count, NULL, 2,
                                                 NULL),
               0.5, 1e-12, "OMNI-076 inactive modality skipped");

    /* OMNI-077 gradient-norm balancing controller. */
    WuBuWorldGradNorm gn;
    wubu_world_gradnorm_init(&gn, 2, 1.0, 1.0, 0.9);
    double grads[2] = {10.0, 1.0};
    double gn_weights[2];
    CHECK(wubu_world_gradnorm_update(&gn, grads, gn_weights) == 0,
          "OMNI-077 gradnorm update");
    CHECK_NEAR(gn_weights[0] + gn_weights[1], 2.0, 1e-12,
               "OMNI-077 normalized weights sum modalities");
    CHECK(gn_weights[0] < gn_weights[1],
          "OMNI-077 large-gradient modality down-weighted");
    CHECK(gn.ema[0] > gn.ema[1], "OMNI-077 EMA gradient telemetry");
    double grad_weights_snapshot[2] = {gn_weights[0], gn_weights[1]};
    double zero_grads[2] = {0.0, 0.0};
    wubu_world_gradnorm_init(&gn, 2, 1.0, 1.0, 0.9);
    CHECK(wubu_world_gradnorm_update(&gn, zero_grads, gn_weights) == 0,
          "OMNI-077 zero gradient guard");
    CHECK_NEAR(gn_weights[0], 1.0, 1e-12, "OMNI-077 zero gradient neutral weight");

    /* OMNI-078 Modality-AdaLN forward + backward. */
    const size_t dim = 3;
    double x[3] = {0.3, -0.7, 1.1};
    double gain[3] = {1.2, 0.8, 1.5};
    double shift[3] = {0.1, -0.2, 0.3};
    double y[3];
    CHECK(wubu_world_adaln(x, dim, gain, shift, 1e-6, y) == 0,
          "OMNI-078 adaln forward");
    double grad_out[3] = {0.2, -0.4, 0.5};
    double grad_x[3], grad_gain[3], grad_shift[3];
    CHECK(wubu_world_adaln_backward(x, grad_out, dim, gain, 1e-6, grad_x,
                                    grad_gain, grad_shift) == 0,
          "OMNI-078 adaln backward");
    CHECK_NEAR(grad_shift[0], grad_out[0], 1e-12, "OMNI-078 shift gradient");

    double eps_fd = 1e-6;
    double max_err = 0.0;
    for (size_t i = 0; i < dim; i++) {
        double xp[3], xm[3], yp[3], ym[3];
        memcpy(xp, x, sizeof(x));
        memcpy(xm, x, sizeof(x));
        xp[i] += eps_fd;
        xm[i] -= eps_fd;
        double loss_p = 0.0, loss_m = 0.0;
        wubu_world_adaln(xp, dim, gain, shift, 1e-6, yp);
        wubu_world_adaln(xm, dim, gain, shift, 1e-6, ym);
        for (size_t j = 0; j < dim; j++) {
            loss_p += grad_out[j] * yp[j];
            loss_m += grad_out[j] * ym[j];
        }
        double numeric = (loss_p - loss_m) / (2.0 * eps_fd);
        double err = fabs(numeric - grad_x[i]);
        if (err > max_err) max_err = err;
    }
    CHECK(max_err < 1e-6, "OMNI-078 adaln backward matches finite differences");
    CHECK(all_finite(y, dim) && all_finite(grad_x, dim) &&
              all_finite(grad_gain, dim) && all_finite(grad_shift, dim),
          "OMNI-078 adaln outputs finite");

    /* RMS normalization property with unit affine. */
    double xrms[4] = {1.0, 1.0, 1.0, 1.0};
    double out_rms[4];
    wubu_world_adaln(xrms, 4, NULL, NULL, 1e-6, out_rms);
    double ms = wubu_world_norm_sq(out_rms, 4) / 4.0;
    CHECK_NEAR(ms, 1.0 / (1.0 + 1e-6), 1e-12, "OMNI-078 RMSNorm unit RMS");

    /* Position-resolved understanding/generation gradient conflict telemetry. */
    double gu[2 * 2] = {1.0, 0.0, 1.0, 0.0};
    double gg[2 * 2] = {1.0, 0.0, -1.0, 0.0};
    double cos_vals[2], conflict_vals[2];
    uint8_t conflict_mask[2];
    CHECK(wubu_world_position_conflict(gu, gg, 2, 2, 0.0, cos_vals,
                                       conflict_vals, conflict_mask) == 0,
          "OMNI-078 position conflict telemetry");
    CHECK_NEAR(cos_vals[0], 1.0, 1e-12, "OMNI-078 aligned position cosine");
    CHECK_NEAR(cos_vals[1], -1.0, 1e-12, "OMNI-078 opposed position cosine");
    CHECK_NEAR(conflict_vals[0], 0.0, 1e-12, "OMNI-078 aligned zero conflict");
    CHECK_NEAR(conflict_vals[1], 1.0, 1e-12, "OMNI-078 opposed unit conflict");
    CHECK(conflict_mask[0] == 0 && conflict_mask[1] == 1,
          "OMNI-078 conflict mask flags opposed positions");

    double grad[2] = {2.0, -4.0};
    double modulated[2];
    CHECK(wubu_world_adaln_modulate(grad, 2, conflict_vals[1], 0.5,
                                    modulated) == 0,
          "OMNI-078 conflict modulation");
    CHECK_NEAR(modulated[0], 1.0, 1e-12, "OMNI-078 conflict down-scales gradient");
    CHECK_NEAR(modulated[1], -2.0, 1e-12, "OMNI-078 conflict down-scales second dim");

    printf("[metric] OMNI-076 balanced=%.6f OMNI-077 w=(%.4f,%.4f) "
           "OMNI-078 adaln_fd_err=%.3g conflict=(%.2f,%.2f)\n",
           balanced, grad_weights_snapshot[0], grad_weights_snapshot[1], max_err,
           conflict_vals[0], conflict_vals[1]);
}

/* ═══════════════════════════════════════════════════════════════════════════
 * Deterministic synthetic world-model tasks, finite outputs, and closure
 * ═══════════════════════════════════════════════════════════════════════════ */

static void test_world_accuracy_and_closure(void)
{
    const size_t dim = 4u;
    const uint32_t n_protos = 4u;
    const uint32_t per_class = 24u;
    const uint32_t n_tokens = n_protos * per_class;
    const double c = 1.0;
    double max_bn2 = 0.0;

    WuBuWorldPrototypes proto;
    double anchors[4u * 4u];
    memset(anchors, 0, sizeof(anchors));
    for (uint32_t p = 0; p < n_protos; p++) {
        for (size_t d = 0; d < dim; d++) {
            anchors[p * dim + d] = (d == p) ? 0.50 : 0.02 * (double)(p + 1u);
        }
        double lit = ball_bn2(c, anchors + p * dim, dim);
        if (lit > max_bn2) max_bn2 = lit;
    }
    CHECK(wubu_world_prototype_init(&proto, n_protos, dim, c, anchors) == 0,
          "world audit prototype init");

    uint64_t rng = 0x123456789ABCDEF0ULL;
    uint32_t proto_correct = 0u;
    double *tokens = (double *)malloc((size_t)n_tokens * dim * sizeof(double));
    CHECK(tokens != NULL, "world audit token buffer allocated");
    if (tokens != NULL) {
        int finite_ok = 1;
        for (uint32_t t = 0; t < n_tokens; t++) {
            uint32_t label = t / per_class;
            double *tok = tokens + (size_t)t * dim;
            for (size_t d = 0; d < dim; d++) {
                double u = ((double)(wubu_world_rng_next(&rng) >> 11) /
                            (double)(1ULL << 53)) * 2.0 - 1.0;
                tok[d] = anchors[label * dim + d] + 0.08 * u;
            }
            wubu_world_project(c, 0.05, tok, dim);
            double lit = ball_bn2(c, tok, dim);
            if (lit > max_bn2) max_bn2 = lit;
            if (!all_finite(tok, dim)) finite_ok = 0;
            double logits[4u];
            uint32_t best = UINT32_MAX;
            if (wubu_world_prototype_assign(&proto, tok, 0.1, logits, &best) == 0 &&
                best == label) {
                proto_correct++;
            }
        }
        CHECK(finite_ok, "world audit prototype tokens finite");
        double proto_acc = (double)proto_correct / (double)n_tokens;
        CHECK(proto_acc >= 0.95,
              "world audit prototype classification accuracy >= 95%");

        const size_t cap = 64u;
        const uint32_t n_keys = 64u;
        WuBuWorldEpisodicBank bank;
        CHECK(wubu_world_episodic_init(&bank, dim, cap, c) == 0,
              "world audit episodic init");
        const double levels[4] = {-0.30, -0.10, 0.10, 0.30};
        uint32_t retr_correct = 0u;
        int retr_finite = 1;
        for (uint32_t i = 0; i < n_keys; i++) {
            double key[4];
            key[0] = levels[i & 3u];
            key[1] = levels[(i >> 2u) & 3u];
            key[2] = levels[(i >> 4u) & 3u];
            key[3] = 0.0;
            double lit = ball_bn2(c, key, dim);
            if (lit > max_bn2) max_bn2 = lit;
            if (!all_finite(key, dim)) retr_finite = 0;
            (void)wubu_world_episodic_push(&bank, key, (double)i);
        }
        for (uint32_t i = 0; i < n_keys; i++) {
            double query[4];
            query[0] = levels[i & 3u];
            query[1] = levels[(i >> 2u) & 3u];
            query[2] = levels[(i >> 4u) & 3u];
            query[3] = 0.0;
            for (size_t d = 0; d < dim; d++) {
                double u = ((double)(wubu_world_rng_next(&rng) >> 11) /
                            (double)(1ULL << 53)) * 2.0 - 1.0;
                query[d] += 0.015 * u;
            }
            double lit = ball_bn2(c, query, dim);
            if (lit > max_bn2) max_bn2 = lit;
            if (!all_finite(query, dim)) retr_finite = 0;
            size_t idx = SIZE_MAX;
            size_t found = wubu_world_episodic_retrieve(&bank, query, 1u, &idx);
            if (found == 1u && idx == (size_t)i) retr_correct++;
        }
        CHECK(retr_finite, "world audit episodic tensors finite");
        double retr_acc = (double)retr_correct / (double)n_keys;
        CHECK(retr_acc >= 0.95,
              "world audit episodic retrieval accuracy >= 95%");
        double combined_acc = (double)(proto_correct + retr_correct) /
                              (double)(n_tokens + n_keys);
        CHECK(combined_acc >= 0.95,
              "world audit combined synthetic accuracy >= 95%");
        CHECK(max_bn2 < 0.85,
              "world audit interior ball closure bn2 < 0.85");
        printf("[metric] world_audit proto_acc=%.4f retr_acc=%.4f "
               "accuracy=%.4f max_bn2=%.4f\n",
               proto_acc, retr_acc, combined_acc, max_bn2);
        wubu_world_episodic_free(&bank);
    }
    free(tokens);
    wubu_world_prototype_free(&proto);
}

/* ═══════════════════════════════════════════════════════════════════════════
 * Entry point
 * ═══════════════════════════════════════════════════════════════════════════ */

/* ═══════════════════════════════════════════════════════════════════════════
 * Safety regression tests (overflow, out-of-bounds, NaN config)
 * ═══════════════════════════════════════════════════════════════════════════ */

static void test_world_safety_regressions(void)
{
    WuBuWorldGradNorm gn;
    wubu_world_gradnorm_init(&gn, 2u, 0.5, 1.0, 0.9);
    gn.n_modalities = WUBU_WORLD_MAX_MODALITIES + 1u;
    double g[WUBU_WORLD_MAX_MODALITIES + 1u];
    double w[WUBU_WORLD_MAX_MODALITIES + 1u];
    for (uint32_t i = 0; i < WUBU_WORLD_MAX_MODALITIES + 1u; i++) g[i] = 1.0;
    CHECK(wubu_world_gradnorm_update(&gn, g, w) == -1,
          "gradnorm_update rejects n_modalities above MAX_MODALITIES");

    WuBuWorldEpisodicBank bank;
    CHECK(wubu_world_episodic_init(&bank, SIZE_MAX / 4u + 1u, 8u, 1.0) == -1,
          "episodic_init rejects dim*capacity overflow");
    WuBuWorldPrototypes proto;
    CHECK(wubu_world_prototype_init(&proto, WUBU_WORLD_MAX_PROTOTYPES,
                                    SIZE_MAX / 4u + 1u, 1.0, NULL) == -1,
          "prototype_init rejects n_prototypes*dim overflow");

    double x[4] = {1.0, 2.0, 3.0, 4.0};
    double out[4];
    CHECK(wubu_world_adaln(x, 4u, NULL, NULL, -1.0, out) == 0 &&
          isfinite(out[0]),
          "adaln clamps negative eps and stays finite");
    double grad_out[4] = {1.0, 1.0, 1.0, 1.0};
    double grad_x[4];
    CHECK(wubu_world_adaln_backward(x, grad_out, 4u, NULL, -1.0, grad_x,
                                    NULL, NULL) == 0 && isfinite(grad_x[0]),
          "adaln_backward clamps negative eps and stays finite");

    WuBuWorldModalityCfg mcfg;
    memset(&mcfg, 0, sizeof(mcfg));
    mcfg.curvature = 1.0;
    mcfg.shell_ratio = NAN;
    double shells[2] = {0.0, 0.0};
    CHECK(wubu_world_shell_schedule(&mcfg, 2u, shells) == -1,
          "shell_schedule rejects NaN shell_ratio");
}

int main(void)
{
    test_core_geometry();
    test_omni_059_temporal();
    test_omni_060_episodic();
    test_omni_061_to_063_tree();
    test_omni_064_to_066();
    test_omni_067_to_069_and_074();
    test_omni_070_to_072();
    test_omni_073_attention();
    test_omni_075_loops();
    test_omni_076_to_078();
    test_world_accuracy_and_closure();
    test_world_safety_regressions();

    printf("[test_omni_world] pass=%d fail=%d total=%d\n",
           g_pass, g_fail, g_pass + g_fail);
    return g_fail == 0 ? 0 : 1;
}