/*
 * test_ball_ttc.c -- Deterministic regression and numerical suite for the
 * hyperbolic test-time compute module (Poincare MCTS, verifier, consensus,
 * adaptive budget, pruning/backtracking, nested shells, refinement, bench).
 */
#include "wubu_ball_ttc.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(condition, fmt, ...) do { \
    if (condition) { \
        g_pass++; \
    } else { \
        g_fail++; \
        fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", \
                __FILE__, __LINE__, ##__VA_ARGS__); \
    } \
} while (0)

#define CHECK_CLOSE(actual, expected, tolerance, label) do { \
    double check_actual = (actual); \
    double check_expected = (expected); \
    double check_error = fabs(check_actual - check_expected); \
    CHECK(check_error <= (tolerance), \
          "%s actual=%.12g expected=%.12g err=%.3e tol=%.3e", \
          (label), check_actual, check_expected, check_error, \
          (double)(tolerance)); \
} while (0)

static double vector_norm(const double *values, uint32_t dim)
{
    double sum = 0.0;
    for (uint32_t index = 0; index < dim; index++) {
        sum += values[index] * values[index];
    }
    return sqrt(sum);
}

static double max_abs_difference(const double *left, const double *right,
                                 size_t count)
{
    double maximum = 0.0;
    for (size_t index = 0; index < count; index++) {
        double difference = fabs(left[index] - right[index]);
        if (difference > maximum) maximum = difference;
    }
    return maximum;
}

static int all_finite(const double *values, size_t count)
{
    for (size_t index = 0; index < count; index++) {
        if (!isfinite(values[index])) return 0;
    }
    return 1;
}

static WuBuBallTtcCfg make_cfg(uint32_t dim)
{
    WuBuBallTtcCfg cfg;
    wubu_ball_ttc_default_cfg(&cfg, dim);
    cfg.curvature = 1.0;
    cfg.curvature_min = 0.5;
    cfg.curvature_max = 1.5;
    cfg.max_norm_ratio = 0.85;
    cfg.eps = 1e-12;
    cfg.max_nodes = 256u;
    cfg.max_depth = 3u;
    cfg.max_children = 4u;
    cfg.branching_factor = 2u;
    cfg.ucb_exploration = 1.0;
    cfg.ucb_geometry_gain = 0.05;
    cfg.prior_weight = 0.1;
    cfg.horosphere_threshold = -2.0;
    cfg.verifier_beta = 1.0;
    cfg.verifier_bias = 0.0;
    cfg.verifier_gain = 1.0;
    cfg.verifier_fd_eps = 1e-6;
    cfg.consensus_step = 1.0;
    cfg.consensus_tolerance = 1e-12;
    cfg.consensus_max_iters = 64u;
    cfg.consensus_vote_weight = 0.5;
    cfg.consensus_geo_weight = 0.5;
    cfg.entropy_temperature = 1.0;
    cfg.budget_base = 3.0;
    cfg.budget_entropy_gain = 2.0;
    cfg.budget_curvature_gain = 2.0;
    cfg.budget_min = 1.0;
    cfg.budget_max = 16.0;
    cfg.refine_step = 0.5;
    cfg.refine_min_step = 1e-8;
    cfg.refine_backtrack = 0.5;
    cfg.refine_tolerance = 1e-10;
    cfg.refine_max_iters = 200u;
    cfg.rollout_depth = 2u;
    cfg.rollout_scale = 0.2;
    cfg.shell_count = 3u;
    cfg.seed = 7u;
    return cfg;
}

static void test_exp0_log0_roundtrip(void)
{
    printf("[Test 1] Poincare exp/log round-trip and geodesic tangent step\n");
    WuBuBallTtcCfg cfg = make_cfg(4u);
    double tangent[4] = {0.13, -0.21, 0.33, 0.07};
    double ball[4], recovered[4], stepped[4];
    CHECK(wubu_ball_ttc_exp0(&cfg, tangent, ball) == 0, "exp0 succeeds");
    CHECK(wubu_ball_ttc_log0(&cfg, ball, recovered) == 0, "log0 succeeds");
    double error = max_abs_difference(tangent, recovered, cfg.dim);
    CHECK(error < 1e-10, "exp0/log0 round-trip err=%.3e", error);
    double radius = sqrt(cfg.curvature) * vector_norm(ball, cfg.dim);
    CHECK(radius <= cfg.max_norm_ratio + 1e-12,
          "exp0 interior radius=%.9f", radius);
    CHECK(wubu_ball_ttc_geodesic_step(&cfg, ball, tangent, stepped) == 0,
          "geodesic step succeeds");
    CHECK(vector_norm(stepped, cfg.dim) > 0.0, "stepped point moved");
    double negative[4], shifted[4], chart[4];
    for (uint32_t index = 0; index < cfg.dim; index++) {
        negative[index] = -ball[index];
    }
    CHECK(wubu_ball_ttc_mobius_add(&cfg, negative, stepped, shifted) == 0,
          "inverse mobius translation succeeds");
    CHECK(wubu_ball_ttc_log0(&cfg, shifted, chart) == 0,
          "chart log0 succeeds");
    double chart_error = max_abs_difference(tangent, chart, cfg.dim);
    CHECK(chart_error < 1e-10,
          "tangent step is isometric chart error=%.3e", chart_error);
}

static void test_geodesic_distance(void)
{
    printf("[Test 2] Poincare geodesic distance metric\n");
    WuBuBallTtcCfg cfg = make_cfg(3u);
    double left[3] = {0.08, -0.05, 0.04};
    double right[3] = {-0.03, 0.09, -0.06};
    double forward = wubu_ball_ttc_geodesic_distance(&cfg, left, right);
    double reverse = wubu_ball_ttc_geodesic_distance(&cfg, right, left);
    double self = wubu_ball_ttc_geodesic_distance(&cfg, left, left);
    CHECK(forward > 0.0, "distance positive");
    CHECK_CLOSE(forward, reverse, 1e-12, "distance symmetry");
    CHECK_CLOSE(self, 0.0, 1e-12, "distance self zero");
    double origin[3] = {0.0, 0.0, 0.0};
    double origin_distance = wubu_ball_ttc_geodesic_distance(
        &cfg, origin, left);
    double radius = sqrt(cfg.curvature) * vector_norm(left, cfg.dim);
    double closed = (1.0 / sqrt(cfg.curvature)) * 2.0 * atanh(radius);
    CHECK_CLOSE(origin_distance, closed, 1e-10,
                "distance from origin matches closed form");
}

static void test_mobius_midpoint(void)
{
    printf("[Test 3] Mobius addition and exact geodesic midpoint\n");
    WuBuBallTtcCfg cfg = make_cfg(3u);
    double left[3] = {0.09, -0.04, 0.03};
    double right[3] = {-0.05, 0.07, 0.02};
    double negative[3];
    for (uint32_t index = 0; index < cfg.dim; index++) {
        negative[index] = -left[index];
    }
    double sum[3];
    CHECK(wubu_ball_ttc_mobius_add(&cfg, left, negative, sum) == 0,
          "mobius add succeeds");
    CHECK(vector_norm(sum, cfg.dim) < 1e-12, "x (+) (-x) = 0");
    double midpoint[3];
    CHECK(wubu_ball_ttc_geodesic_midpoint(&cfg, left, right, midpoint) == 0,
          "midpoint succeeds");
    double left_half = wubu_ball_ttc_geodesic_distance(&cfg, left, midpoint);
    double right_half = wubu_ball_ttc_geodesic_distance(&cfg, right, midpoint);
    CHECK_CLOSE(left_half, right_half, 1e-9, "midpoint equidistant");
    double full = wubu_ball_ttc_geodesic_distance(&cfg, left, right);
    CHECK_CLOSE(left_half + right_half, full, 1e-9,
                "midpoint lies on geodesic");
}

static void test_conformal_factor(void)
{
    printf("[Test 4] Poincare conformal factor\n");
    WuBuBallTtcCfg cfg = make_cfg(3u);
    double origin[3] = {0.0, 0.0, 0.0};
    CHECK_CLOSE(wubu_ball_ttc_conformal_factor(&cfg, origin), 2.0, 1e-12,
                "conformal factor at origin");
    double near[3] = {0.2, 0.1, 0.0};
    double far[3] = {0.5, 0.2, 0.1};
    double near_factor = wubu_ball_ttc_conformal_factor(&cfg, near);
    double far_factor = wubu_ball_ttc_conformal_factor(&cfg, far);
    CHECK(near_factor > 2.0, "conformal factor grows off origin");
    CHECK(far_factor > near_factor,
          "conformal factor increases with radius");
    double curvature = cfg.curvature;
    double expected = 2.0 / (1.0 - curvature *
        (near[0] * near[0] + near[1] * near[1] + near[2] * near[2]));
    CHECK_CLOSE(near_factor, expected, 1e-12, "conformal factor exact");
}

static void test_horosphere(void)
{
    printf("[Test 5] horosphere level functional\n");
    WuBuBallTtcCfg cfg = make_cfg(3u);
    double boundary[3] = {1.0, 0.0, 0.0};
    double origin[3] = {0.0, 0.0, 0.0};
    double toward[3] = {0.35, 0.0, 0.0};
    double away[3] = {-0.35, 0.0, 0.0};
    CHECK_CLOSE(wubu_ball_ttc_horosphere_level(&cfg, origin, boundary),
                0.0, 1e-12, "horosphere level at origin");
    double level_toward = wubu_ball_ttc_horosphere_level(
        &cfg, toward, boundary);
    double level_away = wubu_ball_ttc_horosphere_level(
        &cfg, away, boundary);
    CHECK(level_toward > 0.0, "level toward boundary positive=%.6f",
          level_toward);
    CHECK(level_away < 0.0, "level away from boundary negative=%.6f",
          level_away);
    CHECK(level_toward > level_away, "horosphere ordering");
}

static void test_cfg_validation(void)
{
    printf("[Test 6] configuration and tensor validation\n");
    WuBuBallTtcCfg cfg = make_cfg(3u);
    CHECK(wubu_ball_ttc_cfg_validate(&cfg) == 0, "valid config accepted");
    WuBuBallTtcCfg invalid = cfg;
    invalid.curvature = 0.0;
    CHECK(wubu_ball_ttc_cfg_validate(&invalid) == -1,
          "zero curvature rejected");
    invalid = cfg;
    invalid.max_norm_ratio = 1.0;
    CHECK(wubu_ball_ttc_cfg_validate(&invalid) == -1,
          "non-interior radius rejected");
    invalid = cfg;
    invalid.branching_factor = 0u;
    CHECK(wubu_ball_ttc_cfg_validate(&invalid) == -1,
          "zero branching rejected");
    invalid = cfg;
    invalid.budget_max = 0.5;
    CHECK(wubu_ball_ttc_cfg_validate(&invalid) == -1,
          "tiny budget max rejected");
    double tangent[3] = {0.1, NAN, 0.2};
    double ball[3];
    CHECK(wubu_ball_ttc_exp0(&cfg, tangent, ball) == -1,
          "NaN tangent rejected");
    double outside[3] = {1.5, 0.0, 0.0};
    CHECK(wubu_ball_ttc_log0(&cfg, outside, ball) == -1,
          "outside-ball log0 rejected");
    CHECK(wubu_ball_ttc_verifier_score(&cfg, tangent, tangent) == -1.0,
          "NaN verifier candidate rejected");
}

static void test_tree_lifecycle(void)
{
    printf("[Test 7] MCTS tree lifecycle\n");
    WuBuBallTtcCfg cfg = make_cfg(3u);
    WuBuBallTtcTree tree;
    double root[3] = {0.05, -0.02, 0.01};
    CHECK(wubu_ball_ttc_tree_init(&cfg, &tree, root) == 0,
          "tree init succeeds");
    CHECK(tree.count == 1u, "root created");
    CHECK(tree.nodes[0].parent == -1, "root has no parent");
    const double *point = wubu_ball_ttc_node_point(&tree, 0);
    CHECK(point != NULL, "root point accessible");
    CHECK(max_abs_difference(point, root, cfg.dim) < 1e-15,
          "root point stored");
    CHECK(wubu_ball_ttc_tree_reset(&tree, NULL) == 0, "tree reset succeeds");
    CHECK(tree.count == 1u, "reset restores root");
    CHECK(vector_norm(wubu_ball_ttc_node_point(&tree, 0), cfg.dim) < 1e-15,
          "reset root at origin");
    wubu_ball_ttc_tree_free(&tree);
    CHECK(tree.nodes == NULL && tree.points == NULL, "tree freed");
}

static void test_expand_priors(void)
{
    printf("[Test 8] ball-node expansion with priors\n");
    WuBuBallTtcCfg cfg = make_cfg(3u);
    WuBuBallTtcTree tree;
    CHECK(wubu_ball_ttc_tree_init(&cfg, &tree, NULL) == 0, "tree init");
    double tangents[9] = {0.10, 0.0, 0.0,
                          -0.10, 0.05, 0.0,
                          0.0, -0.08, 0.06};
    double priors[3] = {0.6, 0.3, 0.1};
    CHECK(wubu_ball_ttc_expand(&cfg, &tree, 0, tangents, priors, 3u) == 0,
          "expand succeeds");
    CHECK(tree.nodes[0].child_count == 3u, "three children created");
    CHECK(tree.count == 4u, "tree count advanced");
    double prior_sum = 0.0;
    int32_t child = tree.nodes[0].first_child;
    int seen = 0;
    while (child >= 0) {
        prior_sum += tree.nodes[child].prior;
        CHECK(tree.nodes[child].parent == 0, "child parent link");
        CHECK(tree.nodes[child].depth == 1u, "child depth one");
        const double *point = wubu_ball_ttc_node_point(&tree, child);
        double radius = sqrt(cfg.curvature) * vector_norm(point, cfg.dim);
        CHECK(radius <= cfg.max_norm_ratio + 1e-12,
              "child stays interior radius=%.9f", radius);
        seen++;
        child = tree.nodes[child].next_sibling;
    }
    CHECK(seen == 3, "child chain has three nodes");
    CHECK_CLOSE(prior_sum, 1.0, 1e-12, "priors normalized");
    CHECK(wubu_ball_ttc_expand(&cfg, &tree, 0, tangents, priors, 2u) == -1,
          "expansion beyond max_children rejected");
    wubu_ball_ttc_tree_free(&tree);
}

static void test_ucb1_score(void)
{
    printf("[Test 9] UCB1-on-Ball selection score\n");
    WuBuBallTtcCfg cfg = make_cfg(3u);
    WuBuBallTtcTree tree;
    CHECK(wubu_ball_ttc_tree_init(&cfg, &tree, NULL) == 0, "tree init");
    double tangents[6] = {0.10, 0.0, 0.0, -0.10, 0.05, 0.0};
    CHECK(wubu_ball_ttc_expand(&cfg, &tree, 0, tangents, NULL, 2u) == 0,
          "expand succeeds");
    int32_t first = tree.nodes[0].first_child;
    int32_t second = tree.nodes[first].next_sibling;
    CHECK(wubu_ball_ttc_backpropagate(&cfg, &tree, first, 0.8) == 0,
          "backprop child one");
    double expected = 0.8 +
        cfg.ucb_exploration *
            sqrt(log((double)tree.nodes[0].visits + 1.0) /
                 ((double)tree.nodes[first].visits + cfg.eps)) +
        cfg.ucb_geometry_gain *
            wubu_ball_ttc_geodesic_distance(
                &cfg, wubu_ball_ttc_node_point(&tree, 0),
                wubu_ball_ttc_node_point(&tree, first)) /
            (1.0 + (double)tree.nodes[first].depth) +
        cfg.prior_weight * tree.nodes[first].prior;
    double score = wubu_ball_ttc_ucb1_score(&cfg, &tree, 0, first);
    CHECK_CLOSE(score, expected, 1e-12, "UCB1-on-ball score exact");
    double unvisited = wubu_ball_ttc_ucb1_score(&cfg, &tree, 0, second);
    CHECK(unvisited > score,
          "unvisited child exploration dominates visited");
    wubu_ball_ttc_tree_free(&tree);
}

static void test_select_children(void)
{
    printf("[Test 10] UCB1 child selection with pruning filter\n");
    WuBuBallTtcCfg cfg = make_cfg(3u);
    WuBuBallTtcTree tree;
    CHECK(wubu_ball_ttc_tree_init(&cfg, &tree, NULL) == 0, "tree init");
    double tangents[6] = {0.10, 0.0, 0.0, -0.10, 0.05, 0.0};
    CHECK(wubu_ball_ttc_expand(&cfg, &tree, 0, tangents, NULL, 2u) == 0,
          "expand succeeds");
    int32_t selected = wubu_ball_ttc_select(&cfg, &tree, 0);
    CHECK(selected >= 1 && (uint32_t)selected < tree.count,
          "selected child index valid=%d", selected);
    CHECK(tree.nodes[selected].pruned == 0, "selected child unpruned");
    int32_t first = tree.nodes[0].first_child;
    int32_t second = tree.nodes[first].next_sibling;
    CHECK(wubu_ball_ttc_prune_branch(&cfg, &tree, first) > 0,
          "prune first child");
    CHECK(wubu_ball_ttc_prune_branch(&cfg, &tree, second) > 0,
          "prune second child");
    CHECK(wubu_ball_ttc_select(&cfg, &tree, 0) == -1,
          "select returns -1 when all children pruned");
    wubu_ball_ttc_tree_free(&tree);
}

static void test_backpropagate(void)
{
    printf("[Test 11] geodesic reward backpropagation\n");
    WuBuBallTtcCfg cfg = make_cfg(3u);
    WuBuBallTtcTree tree;
    CHECK(wubu_ball_ttc_tree_init(&cfg, &tree, NULL) == 0, "tree init");
    double tangents[6] = {0.10, 0.0, 0.0, -0.10, 0.05, 0.0};
    CHECK(wubu_ball_ttc_expand(&cfg, &tree, 0, tangents, NULL, 2u) == 0,
          "root expand");
    int32_t child = tree.nodes[0].first_child;
    double grand[3] = {0.05, 0.05, 0.0};
    CHECK(wubu_ball_ttc_expand(&cfg, &tree, child, grand, NULL, 1u) == 0,
          "child expand");
    int32_t grandchild = tree.nodes[child].first_child;
    CHECK(wubu_ball_ttc_backpropagate(&cfg, &tree, grandchild, 0.6) == 0,
          "backprop succeeds");
    CHECK(tree.nodes[0].visits == 1u, "root visit incremented");
    CHECK(tree.nodes[child].visits == 1u, "child visit incremented");
    CHECK(tree.nodes[grandchild].visits == 1u, "grandchild visit incremented");
    CHECK_CLOSE(tree.nodes[0].value_sum, 0.6, 1e-12, "root value propagated");
    CHECK_CLOSE(tree.nodes[child].value_sum, 0.6, 1e-12,
                "child value propagated");
    CHECK_CLOSE(tree.nodes[grandchild].reward, 0.6, 1e-12,
                "leaf reward stored");
    CHECK(wubu_ball_ttc_backpropagate(&cfg, &tree, grandchild, NAN) == -1,
          "NaN reward rejected");
    wubu_ball_ttc_tree_free(&tree);
}

static void test_search(void)
{
    printf("[Test 12] budgeted Poincare MCTS search\n");
    WuBuBallTtcCfg cfg = make_cfg(3u);
    cfg.branching_factor = 3u;
    cfg.max_children = 4u;
    double target[3] = {0.20, -0.12, 0.08};
    WuBuBallTtcTree tree;
    CHECK(wubu_ball_ttc_tree_init(&cfg, &tree, NULL) == 0, "tree init");
    WuBuBallTtcSearchReport report;
    CHECK(wubu_ball_ttc_search(&cfg, &tree, 24u, target, &report) == 0,
          "search succeeds");
    CHECK(report.simulations == 24u, "all simulations executed=%u",
          report.simulations);
    CHECK(report.expansions > 0u, "tree expanded=%u", report.expansions);
    CHECK(report.best_reward >= 0.0 && report.best_reward <=
          cfg.verifier_gain + cfg.verifier_bias + 1e-12,
          "best reward in range=%.6f", report.best_reward);
    const double *best = wubu_ball_ttc_node_point(&tree, report.best_node);
    CHECK(best != NULL, "best node point accessible");
    double radius = sqrt(cfg.curvature) * vector_norm(best, cfg.dim);
    CHECK(radius <= cfg.max_norm_ratio + 1e-12,
          "best point interior radius=%.9f", radius);
    CHECK(report.best_distance >= 0.0 && isfinite(report.best_distance),
          "best distance finite=%.6f", report.best_distance);
    printf("METRIC mcts_best_reward=%.12g\n", report.best_reward);
    printf("METRIC mcts_best_distance=%.12g\n", report.best_distance);
    wubu_ball_ttc_tree_free(&tree);
}

static void test_verifier_score(void)
{
    printf("[Test 13] hyperbolic process-reward verifier\n");
    WuBuBallTtcCfg cfg = make_cfg(3u);
    double target[3] = {0.2, -0.1, 0.05};
    double far[3] = {-0.4, 0.4, -0.3};
    double near[3] = {0.18, -0.08, 0.04};
    double at_target = wubu_ball_ttc_verifier_score(&cfg, target, target);
    CHECK_CLOSE(at_target, cfg.verifier_gain + cfg.verifier_bias, 1e-12,
                "verifier peaks at target");
    double near_score = wubu_ball_ttc_verifier_score(&cfg, near, target);
    double far_score = wubu_ball_ttc_verifier_score(&cfg, far, target);
    CHECK(near_score > far_score,
          "nearer candidate scores higher %.6f > %.6f", near_score, far_score);
    CHECK(near_score <= cfg.verifier_gain + cfg.verifier_bias + 1e-12,
          "verifier bounded above");
    CHECK(far_score >= 0.0, "verifier non-negative");
}

static void test_verifier_grad(void)
{
    printf("[Test 14] analytic verifier gradient\n");
    WuBuBallTtcCfg cfg = make_cfg(3u);
    double candidate[3] = {0.05, 0.02, -0.01};
    double target[3] = {0.25, -0.18, 0.12};
    double grad[3] = {0.0, 0.0, 0.0};
    CHECK(wubu_ball_ttc_verifier_grad(&cfg, candidate, target, grad) == 0,
          "analytic gradient succeeds");
    CHECK(all_finite(grad, cfg.dim), "gradient finite");
    double ascent = 0.0;
    double magnitude = 0.0;
    for (uint32_t index = 0; index < cfg.dim; index++) {
        ascent += grad[index] * (target[index] - candidate[index]);
        magnitude += grad[index] * grad[index];
    }
    CHECK(magnitude > 1e-8, "gradient non-trivial norm=%.9g", sqrt(magnitude));
    CHECK(ascent > 0.0, "gradient ascends toward target ascent=%.9g", ascent);
}

static void test_verifier_fd(void)
{
    printf("[Test 15] analytic versus central finite-difference verifier\n");
    WuBuBallTtcCfg cfg = make_cfg(3u);
    double candidate[3] = {0.05, 0.02, -0.01};
    double target[3] = {0.25, -0.18, 0.12};
    double analytic[3], numeric[3];
    CHECK(wubu_ball_ttc_verifier_grad(&cfg, candidate, target, analytic) == 0,
          "analytic gradient succeeds");
    CHECK(wubu_ball_ttc_verifier_fd_grad(
              &cfg, candidate, target, 1e-6, numeric) == 0,
          "central finite difference succeeds");
    double error = max_abs_difference(analytic, numeric, cfg.dim);
    CHECK(error < 1e-6, "analytic/FD gradient err=%.3e", error);
    printf("METRIC verifier_fd_max_abs=%.12g\n", error);
}

static void test_best_of_n(void)
{
    printf("[Test 16] best-of-N verifier ranking\n");
    WuBuBallTtcCfg cfg = make_cfg(3u);
    double target[3] = {0.22, -0.14, 0.06};
    double candidates[12] = {
        -0.30, 0.20, -0.10,
         0.18, -0.10, 0.05,
         0.55, -0.40, 0.30
    };
    uint32_t best_index = 99u;
    double best_reward = -1.0;
    CHECK(wubu_ball_ttc_best_of_n(&cfg, candidates, 3u, target,
                                  &best_index, &best_reward) == 0,
          "best-of-N succeeds");
    CHECK(best_index == 1u, "best-of-N selects closest index=%u", best_index);
    double check = wubu_ball_ttc_verifier_score(
        &cfg, candidates + 3u, target);
    CHECK_CLOSE(best_reward, check, 1e-12, "best reward matches");
    CHECK(wubu_ball_ttc_best_of_n(&cfg, candidates, 0u, target,
                                  &best_index, &best_reward) == -1,
          "empty best-of-N rejected");
}

static void test_majority_vote(void)
{
    printf("[Test 17] weighted majority voting\n");
    uint32_t labels[5] = {0u, 1u, 1u, 0u, 1u};
    double weights[5] = {0.5, 0.5, 0.5, 0.5, 0.5};
    uint32_t winner = 99u;
    double share = 0.0;
    CHECK(wubu_ball_ttc_majority_vote(labels, weights, 5u, 2u,
                                      &winner, &share) == 0,
          "majority vote succeeds");
    CHECK(winner == 1u, "majority winner=%u", winner);
    CHECK_CLOSE(share, 0.6, 1e-12, "majority share");
    uint32_t tie[2] = {1u, 0u};
    CHECK(wubu_ball_ttc_majority_vote(tie, NULL, 2u, 2u,
                                      &winner, &share) == 0,
          "tie vote succeeds");
    CHECK(winner == 0u, "tie breaks to lowest label=%u", winner);
    CHECK_CLOSE(share, 0.5, 1e-12, "tie share");
    CHECK(wubu_ball_ttc_majority_vote(labels, NULL, 5u, 1u,
                                      &winner, &share) == -1,
          "out-of-range label rejected");
}

static void test_geodesic_consensus(void)
{
    printf("[Test 18] geodesic Frechet consensus\n");
    WuBuBallTtcCfg cfg = make_cfg(3u);
    double points[6] = {0.10, -0.04, 0.02,
                        -0.06, 0.08, -0.03};
    double consensus[3], midpoint[3];
    CHECK(wubu_ball_ttc_geodesic_consensus(&cfg, points, NULL, 2u,
                                           consensus) == 0,
          "consensus succeeds");
    CHECK(wubu_ball_ttc_geodesic_midpoint(&cfg, points, points + 3u,
                                          midpoint) == 0,
          "midpoint succeeds");
    double error = max_abs_difference(consensus, midpoint, cfg.dim);
    CHECK(error < 1e-6, "two-point consensus matches midpoint err=%.3e",
          error);
    double weights[2] = {0.9, 0.1};
    double weighted[3];
    CHECK(wubu_ball_ttc_geodesic_consensus(&cfg, points, weights, 2u,
                                           weighted) == 0,
          "weighted consensus succeeds");
    double distance_left = wubu_ball_ttc_geodesic_distance(
        &cfg, weighted, points);
    double distance_right = wubu_ball_ttc_geodesic_distance(
        &cfg, weighted, points + 3u);
    CHECK(distance_left < distance_right,
          "weighted consensus favors heavier point %.6f < %.6f",
          distance_left, distance_right);
    CHECK(wubu_ball_ttc_geodesic_consensus(&cfg, points, NULL, 0u,
                                           consensus) == -1,
          "empty consensus rejected");
}

static void test_entropy(void)
{
    printf("[Test 19] softmax entropy\n");
    WuBuBallTtcCfg cfg = make_cfg(3u);
    double uniform[4] = {0.0, 0.0, 0.0, 0.0};
    double peaked[4] = {8.0, 0.0, 0.0, 0.0};
    double uniform_entropy = wubu_ball_ttc_entropy(&cfg, uniform, 4u);
    double peaked_entropy = wubu_ball_ttc_entropy(&cfg, peaked, 4u);
    CHECK_CLOSE(uniform_entropy, log(4.0), 1e-12, "uniform entropy = log n");
    CHECK(peaked_entropy < 0.01, "peaked entropy near zero=%.6f",
          peaked_entropy);
    cfg.entropy_temperature = 4.0;
    double hotter = wubu_ball_ttc_entropy(&cfg, peaked, 4u);
    CHECK(hotter > peaked_entropy, "higher temperature raises entropy");
    CHECK(wubu_ball_ttc_entropy(&cfg, uniform, 0u) == -1.0,
          "empty entropy rejected");
}

static void test_curvature_slack(void)
{
    printf("[Test 20] curvature interior slack\n");
    WuBuBallTtcCfg cfg = make_cfg(3u);
    double origin[3] = {0.0, 0.0, 0.0};
    double mid[3] = {0.25, 0.0, 0.0};
    double edge[3] = {0.83, 0.0, 0.0};
    CHECK_CLOSE(wubu_ball_ttc_curvature_slack(&cfg, origin), 1.0, 1e-12,
                "slack full at origin");
    double mid_slack = wubu_ball_ttc_curvature_slack(&cfg, mid);
    double edge_slack = wubu_ball_ttc_curvature_slack(&cfg, edge);
    CHECK(mid_slack > 0.0 && mid_slack < 1.0,
          "interior slack in range=%.6f", mid_slack);
    CHECK(mid_slack > edge_slack,
          "slack decreases toward boundary %.6f > %.6f", mid_slack, edge_slack);
    CHECK(edge_slack >= 0.0 && edge_slack <= 1.0,
          "edge slack clamped=%.6f", edge_slack);
}

static void test_compute_budget(void)
{
    printf("[Test 21] adaptive compute budgeting\n");
    WuBuBallTtcCfg cfg = make_cfg(3u);
    double low = wubu_ball_ttc_compute_budget(&cfg, 0.0, 0.0);
    double mid = wubu_ball_ttc_compute_budget(&cfg, 1.0, 0.5);
    double high = wubu_ball_ttc_compute_budget(&cfg, 5.0, 1.0);
    CHECK_CLOSE(low, cfg.budget_base, 1e-12, "budget base at zero entropy");
    CHECK(mid > low, "budget grows with entropy/slack %.6f > %.6f", mid, low);
    CHECK(high > mid, "budget keeps growing %.6f > %.6f", high, mid);
    CHECK(high <= cfg.budget_max + 1e-12, "budget respects max ceiling");
    double clamped = wubu_ball_ttc_compute_budget(&cfg, 100.0, 100.0);
    CHECK_CLOSE(clamped, cfg.budget_max, 1e-12, "budget clamps at max");
    CHECK(wubu_ball_ttc_compute_budget(&cfg, -1.0, 0.0) == -1.0,
          "negative entropy rejected");
}

static void test_budget_plan(void)
{
    printf("[Test 22] per-shell adaptive budget plan\n");
    WuBuBallTtcCfg cfg = make_cfg(3u);
    double entropy[3] = {0.0, 1.0, 2.0};
    double slack[3] = {1.0, 0.5, 0.0};
    uint32_t budgets[3] = {0u, 0u, 0u};
    CHECK(wubu_ball_ttc_budget_plan(&cfg, entropy, slack, 3u, budgets) == 0,
          "budget plan succeeds");
    CHECK(budgets[0] >= 1u && budgets[1] >= 1u && budgets[2] >= 1u,
          "all budgets positive");
    CHECK(budgets[0] == (uint32_t)floor(
              wubu_ball_ttc_compute_budget(&cfg, entropy[0], slack[0]) + 0.5),
          "budget rounded as expected");
    CHECK(wubu_ball_ttc_budget_plan(&cfg, entropy, slack, 0u, budgets) == -1,
          "empty plan rejected");
}

static void test_should_prune(void)
{
    printf("[Test 23] horosphere prune decision\n");
    WuBuBallTtcCfg cfg = make_cfg(3u);
    cfg.horosphere_threshold = 0.0;
    double boundary[3] = {1.0, 0.0, 0.0};
    double toward[3] = {0.35, 0.0, 0.0};
    double away[3] = {-0.35, 0.0, 0.0};
    CHECK(wubu_ball_ttc_should_prune(&cfg, toward, boundary) == 0,
          "toward-boundary child retained");
    CHECK(wubu_ball_ttc_should_prune(&cfg, away, boundary) == 1,
          "away-from-boundary child pruned");
    cfg.horosphere_threshold = 100.0;
    CHECK(wubu_ball_ttc_should_prune(&cfg, toward, boundary) == 1,
          "high threshold prunes all");
    cfg.horosphere_threshold = -100.0;
    CHECK(wubu_ball_ttc_should_prune(&cfg, away, boundary) == 0,
          "low threshold prunes none");
}

static void test_prune_branch(void)
{
    printf("[Test 24] branch pruning with visit refund\n");
    WuBuBallTtcCfg cfg = make_cfg(3u);
    WuBuBallTtcTree tree;
    CHECK(wubu_ball_ttc_tree_init(&cfg, &tree, NULL) == 0, "tree init");
    double tangents[6] = {0.10, 0.0, 0.0, -0.10, 0.05, 0.0};
    CHECK(wubu_ball_ttc_expand(&cfg, &tree, 0, tangents, NULL, 2u) == 0,
          "expand succeeds");
    int32_t first = tree.nodes[0].first_child;
    int32_t second = tree.nodes[first].next_sibling;
    CHECK(wubu_ball_ttc_backpropagate(&cfg, &tree, first, 0.5) == 0,
          "backprop one");
    CHECK(wubu_ball_ttc_backpropagate(&cfg, &tree, first, 0.7) == 0,
          "backprop two");
    CHECK(wubu_ball_ttc_backpropagate(&cfg, &tree, second, 0.4) == 0,
          "backprop sibling");
    CHECK(tree.nodes[0].visits == 3u, "root visits three");
    int pruned = wubu_ball_ttc_prune_branch(&cfg, &tree, first);
    CHECK(pruned == 1, "one node newly pruned=%d", pruned);
    CHECK(tree.nodes[first].pruned == 1, "branch marked pruned");
    CHECK(tree.nodes[first].visits == 0u, "pruned visits cleared");
    CHECK(tree.nodes[0].visits == 1u,
          "ancestor visits refunded=%u", tree.nodes[0].visits);
    CHECK(wubu_ball_ttc_prune_branch(&cfg, &tree, first) == 0,
          "re-pruning reports zero new");
    wubu_ball_ttc_tree_free(&tree);
}

static void test_backtrack(void)
{
    printf("[Test 25] backtracking to nearest viable ancestor\n");
    WuBuBallTtcCfg cfg = make_cfg(3u);
    WuBuBallTtcTree tree;
    CHECK(wubu_ball_ttc_tree_init(&cfg, &tree, NULL) == 0, "tree init");
    double tangents[6] = {0.10, 0.0, 0.0, -0.10, 0.05, 0.0};
    CHECK(wubu_ball_ttc_expand(&cfg, &tree, 0, tangents, NULL, 2u) == 0,
          "root expand");
    int32_t first = tree.nodes[0].first_child;
    int32_t second = tree.nodes[first].next_sibling;
    double grandchildren[6] = {0.04, 0.03, 0.0, 0.02, -0.05, 0.01};
    CHECK(wubu_ball_ttc_expand(&cfg, &tree, second, grandchildren,
                               NULL, 2u) == 0,
          "child expand");
    int32_t gc0 = tree.nodes[second].first_child;
    int32_t gc1 = tree.nodes[gc0].next_sibling;
    CHECK(wubu_ball_ttc_prune_branch(&cfg, &tree, gc0) == 1,
          "prune one grandchild");
    CHECK(wubu_ball_ttc_backtrack(&cfg, &tree, gc0) == second,
          "backtrack returns parent with viable sibling");
    int32_t viable = wubu_ball_ttc_backtrack(&cfg, &tree, second);
    CHECK(viable == 0u, "backtrack climbs to root when sibling viable=%d",
          viable);
    CHECK(wubu_ball_ttc_backtrack(&cfg, &tree, gc1) == second,
          "backtrack from viable child returns parent");
    wubu_ball_ttc_tree_free(&tree);
}

static void test_shell_curvature(void)
{
    printf("[Test 26] nested shell curvature annealing\n");
    WuBuBallTtcCfg cfg = make_cfg(3u);
    double first = wubu_ball_ttc_shell_curvature(&cfg, 0u, 4u);
    double middle = wubu_ball_ttc_shell_curvature(&cfg, 2u, 4u);
    double last = wubu_ball_ttc_shell_curvature(&cfg, 3u, 4u);
    CHECK_CLOSE(first, cfg.curvature_min, 1e-12, "shell curvature starts min");
    CHECK_CLOSE(last, cfg.curvature_max, 1e-12, "shell curvature ends max");
    CHECK(middle > first && middle < last,
          "shell curvature monotone %.9f", middle);
    CHECK(wubu_ball_ttc_shell_curvature(&cfg, 4u, 4u) == -1.0,
          "out-of-range shell rejected");
}

static void test_shell_update(void)
{
    printf("[Test 27] nested shell state update\n");
    WuBuBallTtcCfg cfg = make_cfg(3u);
    WuBuBallTtcShells shells;
    CHECK(wubu_ball_ttc_shells_init(&cfg, 3u, &shells) == 0,
          "shells init succeeds");
    CHECK(shells.count == 3u, "shell count set");
    double point[3] = {0.12, -0.07, 0.05};
    CHECK(wubu_ball_ttc_shell_update(&cfg, &shells, 1u, point,
                                     0.75, 2u, 0.8) == 0,
          "shell update succeeds");
    CHECK_CLOSE(shells.entropies[1], 0.75, 1e-12, "entropy stored");
    CHECK(shells.budgets[1] >= cfg.budget_min &&
          shells.budgets[1] <= cfg.budget_max,
          "budget within bounds=%.6f", shells.budgets[1]);
    double expected_radius = sqrt(shells.curvatures[1]) *
                             vector_norm(point, cfg.dim);
    CHECK_CLOSE(shells.radii[1], expected_radius, 1e-12,
                "radius stored");
    CHECK(shells.labels[1] == 2u, "label stored");
    CHECK_CLOSE(shells.confidences[1], 0.8, 1e-12, "confidence stored");
    CHECK(wubu_ball_ttc_shell_update(&cfg, &shells, 3u, point,
                                     0.2, 0u, 0.5) == -1,
          "out-of-range shell update rejected");
    wubu_ball_ttc_shells_free(&shells);
}

static void test_self_consistency(void)
{
    printf("[Test 28] self-consistency across nested shells\n");
    WuBuBallTtcCfg cfg = make_cfg(3u);
    WuBuBallTtcShells shells;
    CHECK(wubu_ball_ttc_shells_init(&cfg, 3u, &shells) == 0,
          "shells init succeeds");
    double points[9] = {0.10, 0.0, 0.0,
                        0.11, 0.01, 0.0,
                        0.09, -0.01, 0.0};
    for (uint32_t index = 0; index < 3u; index++) {
        CHECK(wubu_ball_ttc_shell_update(
                  &cfg, &shells, index, points + index * 3u,
                  0.2, 1u, 0.9) == 0,
              "aligned shell update");
    }
    double consensus[3], agreement = 0.0;
    CHECK(wubu_ball_ttc_self_consistency(&cfg, &shells, consensus,
                                         &agreement) == 0,
          "self-consistency succeeds");
    CHECK(agreement > 0.8, "aligned shells yield high agreement=%.6f",
          agreement);
    CHECK(all_finite(consensus, cfg.dim), "consensus finite");
    for (uint32_t index = 0; index < 3u; index++) {
        CHECK(wubu_ball_ttc_shell_update(
                  &cfg, &shells, index, points + index * 3u,
                  0.9, index, 0.9) == 0,
              "disagreement shell update");
    }
    double split_agreement = 0.0;
    CHECK(wubu_ball_ttc_self_consistency(&cfg, &shells, consensus,
                                         &split_agreement) == 0,
          "disagreement consistency succeeds");
    CHECK(split_agreement < agreement,
          "split labels lower agreement %.6f < %.6f",
          split_agreement, agreement);
    CHECK(split_agreement >= 0.0 && split_agreement <= 1.0,
          "agreement bounded=%.6f", split_agreement);
    wubu_ball_ttc_shells_free(&shells);
}

static void test_refine(void)
{
    printf("[Test 29] iterative refinement toward target\n");
    WuBuBallTtcCfg cfg = make_cfg(3u);
    double start[3] = {0.05, 0.10, -0.05};
    double target[3] = {0.32, -0.22, 0.16};
    double point[3];
    memcpy(point, start, sizeof(point));
    double initial_distance = wubu_ball_ttc_geodesic_distance(
        &cfg, start, target);
    WuBuBallTtcRefineReport report;
    CHECK(wubu_ball_ttc_refine(&cfg, start, target, point, &report) == 0,
          "refinement succeeds");
    CHECK(report.initial_score >= 0.0 && report.final_score > report.initial_score,
          "refinement improves score %.6f -> %.6f",
          report.initial_score, report.final_score);
    CHECK(report.final_distance < initial_distance,
          "refinement reduces distance %.6f < %.6f",
          report.final_distance, initial_distance);
    CHECK(report.iterations >= 1u, "iterations counted=%u", report.iterations);
    double radius = sqrt(cfg.curvature) * vector_norm(point, cfg.dim);
    CHECK(radius <= cfg.max_norm_ratio + 1e-12,
          "refined point interior radius=%.9f", radius);
    printf("METRIC refine_final_score=%.12g\n", report.final_score);
    printf("METRIC refine_iterations=%u\n", report.iterations);
}

static void test_refine_stopping(void)
{
    printf("[Test 30] refinement stopping criterion\n");
    WuBuBallTtcCfg cfg = make_cfg(3u);
    cfg.refine_tolerance = 1e-6;
    double target[3] = {0.20, 0.0, 0.0};
    double start[3] = {0.2005, 0.0, 0.0};
    double point[3];
    memcpy(point, start, sizeof(point));
    WuBuBallTtcRefineReport report;
    CHECK(wubu_ball_ttc_refine(&cfg, start, target, point, &report) == 0,
          "near-target refinement succeeds");
    CHECK(report.converged == 1, "converged flag set");
    CHECK(report.iterations <= cfg.refine_max_iters,
          "within iteration budget=%u", report.iterations);
    CHECK(report.final_distance <= 0.01,
          "final distance small=%.6f", report.final_distance);
    double at_target[3];
    memcpy(at_target, target, sizeof(at_target));
    WuBuBallTtcRefineReport again;
    CHECK(wubu_ball_ttc_refine(&cfg, target, target, at_target, &again) == 0,
          "at-target refinement succeeds");
    CHECK_CLOSE(again.initial_score, cfg.verifier_gain + cfg.verifier_bias,
                1e-12, "at-target initial score max");
}

static void test_consensus_choice(void)
{
    printf("[Test 31] combined geodesic consensus and majority choice\n");
    WuBuBallTtcCfg cfg = make_cfg(3u);
    double points[9] = {0.10, 0.0, 0.0,
                        0.12, 0.02, 0.0,
                        -0.20, 0.10, -0.05};
    uint32_t labels[3] = {2u, 2u, 1u};
    double confidences[3] = {0.9, 0.8, 0.4};
    double consensus[3], agreement = 0.0;
    uint32_t label = 99u;
    CHECK(wubu_ball_ttc_consensus_choice(&cfg, points, labels, confidences,
                                         3u, consensus, &label,
                                         &agreement) == 0,
          "consensus choice succeeds");
    CHECK(label == 2u, "majority label chosen=%u", label);
    CHECK(agreement > 0.0 && agreement <= 1.0,
          "agreement bounded=%.6f", agreement);
    CHECK(all_finite(consensus, cfg.dim), "consensus finite");
    double radius = sqrt(cfg.curvature) * vector_norm(consensus, cfg.dim);
    CHECK(radius <= cfg.max_norm_ratio + 1e-12,
          "consensus interior radius=%.9f", radius);
    CHECK(wubu_ball_ttc_consensus_choice(&cfg, points, labels, confidences,
                                         0u, consensus, &label,
                                         &agreement) == -1,
          "empty consensus choice rejected");
}

static void test_seed_child(void)
{
    printf("[Test 32] deterministic seeded rollout policy\n");
    WuBuBallTtcCfg cfg = make_cfg(3u);
    double first[3], second[3], other[3];
    wubu_ball_ttc_seed_child(&cfg, 123u, 1u, 2u, first);
    wubu_ball_ttc_seed_child(&cfg, 123u, 1u, 2u, second);
    wubu_ball_ttc_seed_child(&cfg, 124u, 1u, 2u, other);
    CHECK(max_abs_difference(first, second, cfg.dim) < 1e-15,
          "same seed reproduces tangent");
    CHECK(max_abs_difference(first, other, cfg.dim) > 1e-6,
          "different seed changes tangent");
    double norm = vector_norm(first, cfg.dim);
    CHECK(norm > 0.0 && norm <= cfg.rollout_scale * sqrt((double)cfg.dim) + 1e-12,
          "seed tangent bounded norm=%.6f", norm);
}

static void test_rollout_batch(void)
{
    printf("[Test 33] deterministic rollout batch\n");
    WuBuBallTtcCfg cfg = make_cfg(3u);
    const uint32_t rollouts = 5u;
    double points[15], rewards[5];
    double start[3] = {0.02, -0.01, 0.03};
    double target[3] = {0.22, -0.14, 0.08};
    CHECK(wubu_ball_ttc_rollout_batch(&cfg, start, 11u, rollouts, target,
                                      points, rewards) == 0,
          "rollout batch succeeds");
    CHECK(all_finite(points, rollouts * cfg.dim), "rollout points finite");
    for (uint32_t index = 0; index < rollouts; index++) {
        double radius = sqrt(cfg.curvature) *
            vector_norm(points + index * cfg.dim, cfg.dim);
        CHECK(radius <= cfg.max_norm_ratio + 1e-12,
              "rollout interior radius=%.9f", radius);
        CHECK(rewards[index] >= 0.0 &&
              rewards[index] <= cfg.verifier_gain + cfg.verifier_bias + 1e-12,
              "rollout reward bounded=%.6f", rewards[index]);
    }
    double repeat_points[15], repeat_rewards[5];
    CHECK(wubu_ball_ttc_rollout_batch(&cfg, start, 11u, rollouts, target,
                                      repeat_points, repeat_rewards) == 0,
          "repeat rollout batch succeeds");
    CHECK(max_abs_difference(points, repeat_points,
                             rollouts * cfg.dim) < 1e-15,
          "rollout batch deterministic");
    uint32_t best_index = 99u;
    double best_reward = -1.0;
    CHECK(wubu_ball_ttc_best_of_n(&cfg, points, rollouts, target,
                                  &best_index, &best_reward) == 0,
          "best-of-N over rollouts succeeds");
    CHECK(best_index < rollouts, "best rollout index valid=%u", best_index);
    CHECK(best_reward >= rewards[best_index] - 1e-12,
          "best reward consistent");
}

static void test_nested_search(void)
{
    printf("[Test 34] nested reasoning shell search pipeline\n");
    WuBuBallTtcCfg cfg = make_cfg(3u);
    cfg.shell_count = 3u;
    cfg.budget_base = 3.0;
    cfg.budget_entropy_gain = 2.0;
    cfg.budget_curvature_gain = 2.0;
    cfg.budget_max = 8.0;
    cfg.branching_factor = 2u;
    cfg.max_depth = 2u;
    WuBuBallTtcShells shells;
    CHECK(wubu_ball_ttc_shells_init(&cfg, cfg.shell_count, &shells) == 0,
          "shells init succeeds");
    double target[3] = {0.24, -0.16, 0.09};
    WuBuBallTtcNestedReport report;
    CHECK(wubu_ball_ttc_nested_search(&cfg, target, &shells, &report) == 0,
          "nested search succeeds");
    CHECK(report.shells == 3u, "three shells executed=%u", report.shells);
    CHECK(report.total_simulations > 0u,
          "simulations executed=%u", report.total_simulations);
    CHECK(report.best_shell < 3u, "best shell valid=%u", report.best_shell);
    CHECK(report.best_score >= 0.0 && report.best_score <=
          cfg.verifier_gain + cfg.verifier_bias + 1e-12,
          "best shell score bounded=%.6f", report.best_score);
    CHECK(report.agreement >= 0.0 && report.agreement <= 1.0,
          "shell agreement bounded=%.6f", report.agreement);
    for (uint32_t index = 0; index < 3u; index++) {
        CHECK(shells.budgets[index] >= cfg.budget_min,
              "shell budget allocated=%.6f", shells.budgets[index]);
        CHECK(shells.curvatures[index] >= cfg.curvature_min &&
              shells.curvatures[index] <= cfg.curvature_max,
              "shell curvature annealed=%.6f", shells.curvatures[index]);
        double radius = sqrt(shells.curvatures[index]) *
            vector_norm(shells.points + index * cfg.dim, cfg.dim);
        CHECK(radius <= cfg.max_norm_ratio + 1e-12,
              "shell point interior radius=%.9f", radius);
    }
    printf("METRIC nested_shells_agreement=%.12g\n", report.agreement);
    printf("METRIC nested_total_simulations=%u\n", report.total_simulations);
    wubu_ball_ttc_shells_free(&shells);
}

static void test_benchmark(void)
{
    printf("[Test 35] hyperbolic TTC throughput benchmark\n");
    WuBuBallTtcCfg cfg = make_cfg(4u);
    cfg.branching_factor = 3u;
    cfg.max_children = 4u;
    cfg.max_depth = 3u;
    double target[4] = {0.20, -0.12, 0.08, -0.04};
    const uint32_t budget = 16u;
    const uint32_t repeats = 4u;
    WuBuBallTtcBenchReport report;
    memset(&report, 0, sizeof(report));
    CHECK(wubu_ball_ttc_benchmark(&cfg, target, budget, repeats,
                                  &report) == 0,
          "benchmark succeeds");
    CHECK(report.simulations == (size_t)budget * repeats,
          "benchmark simulation count=%zu", report.simulations);
    CHECK(report.elapsed_seconds > 0.0, "benchmark elapsed positive");
    CHECK(report.simulations_per_second > 0.0 &&
          isfinite(report.simulations_per_second),
          "benchmark throughput positive=%.3f",
          report.simulations_per_second);
    CHECK(report.mean_geodesic_distance >= 0.0 &&
          isfinite(report.mean_geodesic_distance),
          "benchmark mean distance finite=%.6f",
          report.mean_geodesic_distance);
    CHECK(report.best_visits > 0u, "best node visits=%u", report.best_visits);
    printf("METRIC ttc_simulations_per_sec=%.3f\n",
           report.simulations_per_second);
    printf("METRIC ttc_mean_geodesic_distance=%.12g\n",
           report.mean_geodesic_distance);
}

static void test_boundary_shapes(void)
{
    printf("[Test 36] boundary shapes: empty, singleton, unaligned, capacity\n");
    const uint32_t dims[4] = {1u, 3u, 5u, 7u};
    for (size_t d = 0; d < 4u; d++) {
        uint32_t dim = dims[d];
        WuBuBallTtcCfg cfg = make_cfg(dim);
        cfg.max_nodes = 6u;
        cfg.max_depth = 2u;
        cfg.max_children = 2u;
        cfg.branching_factor = 2u;
        cfg.rollout_depth = 2u;

        double target[8] = {0.0};
        double candidate[8] = {0.0};
        double grad[8] = {0.0};
        target[0] = 0.05;
        candidate[0] = 0.02;
        if (dim > 1u) {
            target[1] = -0.03;
            candidate[1] = 0.01;
        }

        /* GAP-0441/0442: verifier and best-of-N edge shapes. */
        CHECK(wubu_ball_ttc_verifier_score(&cfg, candidate, target) >= 0.0,
              "boundary verifier score non-multiple-width dim=%u", dim);
        CHECK(wubu_ball_ttc_verifier_score(&cfg, NULL, target) == -1.0,
              "boundary empty verifier input rejected");
        CHECK(wubu_ball_ttc_verifier_grad(&cfg, candidate, target, grad) == 0,
              "boundary verifier grad unaligned dim=%u", dim);
        CHECK(wubu_ball_ttc_verifier_grad(&cfg, candidate, target, NULL) == -1,
              "boundary empty grad output rejected");
        double candidates[8u * 4u] = {0.0};
        for (uint32_t index = 0u; index < 4u; index++) {
            candidates[index * 8u] = 0.01 * (double)(index + 1u);
        }
        uint32_t best_index = 99u;
        double best_reward = -1.0;
        CHECK(wubu_ball_ttc_best_of_n(&cfg, candidates, 0u, target,
                                      &best_index, &best_reward) == -1,
              "boundary empty best-of-N rejected");
        CHECK(wubu_ball_ttc_best_of_n(&cfg, candidates, 1u, target,
                                      &best_index, &best_reward) == 0 &&
              best_index == 0u,
              "boundary singleton best-of-N accepted");
        CHECK(wubu_ball_ttc_best_of_n(&cfg, candidates, 4u, target,
                                      &best_index, &best_reward) == 0,
              "boundary capacity best-of-N accepted");

        /* GAP-0451/0452: consensus empty/singleton/tie cases. */
        uint32_t labels[4] = {0u, 1u, 1u, 0u};
        double weights[4] = {1.0, 1.0, 1.0, 1.0};
        double confidences[4] = {0.9, 0.5, 0.7, 0.2};
        uint32_t winner = 99u;
        double share = 0.0;
        CHECK(wubu_ball_ttc_majority_vote(labels, weights, 0u, 2u,
                                          &winner, &share) == -1,
              "boundary empty majority vote rejected");
        CHECK(wubu_ball_ttc_majority_vote(labels, weights, 1u, 2u,
                                          &winner, &share) == 0 &&
              winner == 0u,
              "boundary singleton majority vote accepted");
        CHECK(wubu_ball_ttc_majority_vote(labels, NULL, 4u, 2u,
                                          &winner, &share) == 0,
              "boundary tie majority vote accepted");
        double consensus[8] = {0.0};
        CHECK(wubu_ball_ttc_geodesic_consensus(&cfg, candidates, NULL, 0u,
                                               consensus) == -1,
              "boundary empty geodesic consensus rejected");
        CHECK(wubu_ball_ttc_geodesic_consensus(&cfg, candidates, NULL, 1u,
                                               consensus) == 0,
              "boundary singleton geodesic consensus accepted");
        CHECK(wubu_ball_ttc_consensus_choice(&cfg, candidates, labels,
                                             confidences, 4u, consensus,
                                             &winner, &share) == 0,
              "boundary multi-width consensus choice accepted");

        /* GAP-0561/0562: MCTS empty/singleton/capacity/non-finite shapes. */
        WuBuBallTtcTree tree;
        memset(&tree, 0, sizeof(tree));
        CHECK(wubu_ball_ttc_tree_init(&cfg, &tree, candidate) == 0,
              "boundary tree init non-multiple-width dim=%u", dim);
        double tangents[8] = {0.0};
        tangents[0] = 0.02;
        CHECK(wubu_ball_ttc_expand(&cfg, &tree, 0, tangents, NULL, 0u) == -1,
              "boundary empty expand rejected");
        CHECK(wubu_ball_ttc_expand(&cfg, &tree, 0, tangents, NULL, 1u) == 0,
              "boundary singleton expand accepted");
        CHECK(wubu_ball_ttc_ucb1_score(&cfg, &tree, 0, -1) == -1.0,
              "boundary invalid ucb1 child rejected");
        CHECK(isfinite(wubu_ball_ttc_ucb1_score(&cfg, &tree, 0, 1)),
              "boundary ucb1 score finite");
        double tangents_pair[16] = {0.0};
        tangents_pair[0] = 0.02;
        tangents_pair[8] = -0.02;
        CHECK(wubu_ball_ttc_expand(&cfg, &tree, 0, tangents_pair + 8u,
                                   NULL, 1u) == 0,
              "boundary capacity fill expand accepted");
        CHECK(wubu_ball_ttc_expand(&cfg, &tree, 0, tangents, NULL, 1u) == -1,
              "boundary capacity-limit expand rejected");
        WuBuBallTtcSearchReport report;
        CHECK(wubu_ball_ttc_search(&cfg, &tree, 0u, target, &report) == -1,
              "boundary empty search budget rejected");
        CHECK(wubu_ball_ttc_search(&cfg, &tree, 1u, target, &report) == 0,
              "boundary singleton search budget accepted");
        wubu_ball_ttc_tree_free(&tree);

        /* GAP-0571/0572: rollout, prune, and refine edge shapes. */
        double roll_points[4u * 8u] = {0.0};
        double roll_rewards[4] = {0.0};
        CHECK(wubu_ball_ttc_rollout_batch(&cfg, candidate, 42u, 0u, target,
                                          roll_points, roll_rewards) == -1,
              "boundary empty rollout batch rejected");
        CHECK(wubu_ball_ttc_rollout_batch(&cfg, candidate, 42u, 1u, target,
                                          roll_points, roll_rewards) == 0,
              "boundary singleton rollout batch accepted");
        WuBuBallTtcTree prune_tree;
        memset(&prune_tree, 0, sizeof(prune_tree));
        CHECK(wubu_ball_ttc_tree_init(&cfg, &prune_tree, candidate) == 0,
              "boundary prune tree init");
        CHECK(wubu_ball_ttc_expand(&cfg, &prune_tree, 0, tangents, NULL,
                                   1u) == 0,
              "boundary prune child expand");
        CHECK(wubu_ball_ttc_prune_branch(&cfg, &prune_tree, 99) == -1,
              "boundary out-of-capacity prune rejected");
        CHECK(wubu_ball_ttc_prune_branch(&cfg, &prune_tree, 1) == 1,
              "boundary singleton prune accepted");
        CHECK(wubu_ball_ttc_prune_branch(&cfg, &prune_tree, 1) == 0,
              "boundary already-pruned branch no-op");
        wubu_ball_ttc_tree_free(&prune_tree);
        double refine_point[8] = {0.0};
        refine_point[0] = 0.02;
        WuBuBallTtcRefineReport refine_report;
        CHECK(wubu_ball_ttc_refine(&cfg, refine_point, target, refine_point,
                                   &refine_report) == 0,
              "boundary singleton refinement dim=%u", dim);
    }
}

int main(void)
{
    test_exp0_log0_roundtrip();
    test_geodesic_distance();
    test_mobius_midpoint();
    test_conformal_factor();
    test_horosphere();
    test_cfg_validation();
    test_tree_lifecycle();
    test_expand_priors();
    test_ucb1_score();
    test_select_children();
    test_backpropagate();
    test_search();
    test_verifier_score();
    test_verifier_grad();
    test_verifier_fd();
    test_best_of_n();
    test_majority_vote();
    test_geodesic_consensus();
    test_entropy();
    test_curvature_slack();
    test_compute_budget();
    test_budget_plan();
    test_should_prune();
    test_prune_branch();
    test_backtrack();
    test_shell_curvature();
    test_shell_update();
    test_self_consistency();
    test_refine();
    test_refine_stopping();
    test_consensus_choice();
    test_seed_child();
    test_rollout_batch();
    test_nested_search();
    test_benchmark();
    test_boundary_shapes();
    printf("RESULT pass=%d fail=%d total=%d\n",
           g_pass, g_fail, g_pass + g_fail);
    return g_fail == 0 ? 0 : 1;
}
