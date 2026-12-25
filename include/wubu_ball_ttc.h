/*
 * wubu_ball_ttc.h -- Self-contained hyperbolic test-time compute primitives
 * for WuBu: Poincare MCTS with UCB1-on-Ball, hyperbolic process-reward
 * verification, best-of-N geodesic consensus, adaptive compute budgeting,
 * horosphere pruning/backtracking, nested reasoning shells,
 * self-consistency, and iterative refinement.
 *
 * Every tunable value (geometry, search, pruning, verifier, consensus,
 * budget, refinement, rollout, and shell parameters) is supplied by
 * WuBuBallTtcCfg or by caller-owned tensors. No global hyperparameters,
 * no mutable module state, and no versioned identifiers are introduced.
 */
#ifndef WUBU_BALL_TTC_H
#define WUBU_BALL_TTC_H

#include <stddef.h>
#include <stdint.h>

typedef struct {
    uint32_t dim;
    double curvature;
    double curvature_min;
    double curvature_max;
    double max_norm_ratio;
    double eps;

    uint32_t max_nodes;
    uint32_t max_depth;
    uint32_t max_children;
    uint32_t branching_factor;
    double ucb_exploration;
    double ucb_geometry_gain;
    double prior_weight;

    double horosphere_threshold;

    double verifier_beta;
    double verifier_bias;
    double verifier_gain;
    double verifier_fd_eps;

    double consensus_step;
    double consensus_tolerance;
    uint32_t consensus_max_iters;
    double consensus_vote_weight;
    double consensus_geo_weight;

    double entropy_temperature;
    double budget_base;
    double budget_entropy_gain;
    double budget_curvature_gain;
    double budget_min;
    double budget_max;

    double refine_step;
    double refine_min_step;
    double refine_backtrack;
    double refine_tolerance;
    uint32_t refine_max_iters;

    uint32_t rollout_depth;
    double rollout_scale;
    uint32_t shell_count;
    uint64_t seed;
} WuBuBallTtcCfg;

typedef struct {
    int32_t parent;
    int32_t first_child;
    int32_t next_sibling;
    uint32_t depth;
    uint32_t visits;
    uint32_t child_count;
    double value_sum;
    double reward;
    double prior;
    int pruned;
} WuBuBallTtcNode;

typedef struct {
    WuBuBallTtcCfg cfg;
    WuBuBallTtcNode *nodes;
    double *points;
    uint32_t capacity;
    uint32_t count;
} WuBuBallTtcTree;

typedef struct {
    int32_t best_node;
    uint32_t simulations;
    uint32_t expansions;
    uint32_t prunes;
    uint32_t backtracks;
    double best_reward;
    double best_distance;
} WuBuBallTtcSearchReport;

typedef struct {
    uint32_t iterations;
    int converged;
    double initial_score;
    double final_score;
    double final_distance;
} WuBuBallTtcRefineReport;

typedef struct {
    uint32_t dim;
    uint32_t count;
    double *points;
    double *curvatures;
    double *entropies;
    double *slacks;
    double *budgets;
    double *radii;
    double *confidences;
    uint32_t *labels;
} WuBuBallTtcShells;

typedef struct {
    uint32_t shells;
    uint32_t best_shell;
    double best_score;
    double agreement;
    uint32_t total_simulations;
    uint32_t total_prunes;
} WuBuBallTtcNestedReport;

typedef struct {
    double elapsed_seconds;
    size_t simulations;
    double simulations_per_second;
    double mean_geodesic_distance;
    uint32_t best_visits;
} WuBuBallTtcBenchReport;

void wubu_ball_ttc_default_cfg(WuBuBallTtcCfg *cfg, uint32_t dim);
int  wubu_ball_ttc_cfg_validate(const WuBuBallTtcCfg *cfg);

int  wubu_ball_ttc_exp0(const WuBuBallTtcCfg *cfg,
                        const double *tangent, double *ball);
int  wubu_ball_ttc_log0(const WuBuBallTtcCfg *cfg,
                        const double *ball, double *tangent);
int  wubu_ball_ttc_geodesic_step(const WuBuBallTtcCfg *cfg,
                                 const double *point, const double *tangent,
                                 double *out);
int  wubu_ball_ttc_mobius_add(const WuBuBallTtcCfg *cfg,
                              const double *left, const double *right,
                              double *out);
double wubu_ball_ttc_geodesic_distance(const WuBuBallTtcCfg *cfg,
                                       const double *left,
                                       const double *right);
int  wubu_ball_ttc_geodesic_midpoint(const WuBuBallTtcCfg *cfg,
                                     const double *left, const double *right,
                                     double *out);
double wubu_ball_ttc_conformal_factor(const WuBuBallTtcCfg *cfg,
                                      const double *point);
double wubu_ball_ttc_curvature_slack(const WuBuBallTtcCfg *cfg,
                                     const double *point);
double wubu_ball_ttc_horosphere_level(const WuBuBallTtcCfg *cfg,
                                      const double *point,
                                      const double *boundary_dir);

double wubu_ball_ttc_entropy(const WuBuBallTtcCfg *cfg,
                             const double *logits, uint32_t count);
double wubu_ball_ttc_compute_budget(const WuBuBallTtcCfg *cfg,
                                    double entropy, double slack);
int  wubu_ball_ttc_budget_plan(const WuBuBallTtcCfg *cfg,
                               const double *entropy, const double *slack,
                               uint32_t count, uint32_t *budgets);

double wubu_ball_ttc_verifier_score(const WuBuBallTtcCfg *cfg,
                                    const double *candidate,
                                    const double *target);
int  wubu_ball_ttc_verifier_grad(const WuBuBallTtcCfg *cfg,
                                 const double *candidate,
                                 const double *target, double *grad);
int  wubu_ball_ttc_verifier_fd_grad(const WuBuBallTtcCfg *cfg,
                                    const double *candidate,
                                    const double *target, double fd_eps,
                                    double *grad);
int  wubu_ball_ttc_best_of_n(const WuBuBallTtcCfg *cfg,
                             const double *candidates, uint32_t count,
                             const double *target, uint32_t *best_index,
                             double *best_reward);

int  wubu_ball_ttc_majority_vote(const uint32_t *labels,
                                 const double *weights, uint32_t count,
                                 uint32_t num_labels, uint32_t *label_out,
                                 double *share_out);
int  wubu_ball_ttc_geodesic_consensus(const WuBuBallTtcCfg *cfg,
                                      const double *points,
                                      const double *weights, uint32_t count,
                                      double *out);
int  wubu_ball_ttc_consensus_choice(const WuBuBallTtcCfg *cfg,
                                    const double *points,
                                    const uint32_t *labels,
                                    const double *confidences,
                                    uint32_t count, double *consensus_out,
                                    uint32_t *label_out,
                                    double *agreement_out);

int  wubu_ball_ttc_tree_init(const WuBuBallTtcCfg *cfg,
                             WuBuBallTtcTree *tree,
                             const double *root_point);
void wubu_ball_ttc_tree_free(WuBuBallTtcTree *tree);
int  wubu_ball_ttc_tree_reset(WuBuBallTtcTree *tree,
                              const double *root_point);
const double *wubu_ball_ttc_node_point(const WuBuBallTtcTree *tree,
                                       int32_t node);
int  wubu_ball_ttc_expand(const WuBuBallTtcCfg *cfg, WuBuBallTtcTree *tree,
                          int32_t node, const double *child_tangents,
                          const double *priors, uint32_t count);
double wubu_ball_ttc_ucb1_score(const WuBuBallTtcCfg *cfg,
                                const WuBuBallTtcTree *tree,
                                int32_t parent, int32_t child);
int32_t wubu_ball_ttc_select(const WuBuBallTtcCfg *cfg,
                             const WuBuBallTtcTree *tree, int32_t parent);
int  wubu_ball_ttc_backpropagate(const WuBuBallTtcCfg *cfg,
                                 WuBuBallTtcTree *tree, int32_t node,
                                 double reward);
int  wubu_ball_ttc_search(const WuBuBallTtcCfg *cfg, WuBuBallTtcTree *tree,
                          uint32_t budget, const double *target,
                          WuBuBallTtcSearchReport *report);

int  wubu_ball_ttc_should_prune(const WuBuBallTtcCfg *cfg,
                                const double *point,
                                const double *boundary_dir);
int  wubu_ball_ttc_prune_branch(const WuBuBallTtcCfg *cfg,
                                WuBuBallTtcTree *tree, int32_t node);
int32_t wubu_ball_ttc_backtrack(const WuBuBallTtcCfg *cfg,
                                const WuBuBallTtcTree *tree, int32_t node);

void wubu_ball_ttc_seed_child(const WuBuBallTtcCfg *cfg, uint64_t seed,
                              uint32_t depth, uint32_t branch,
                              double *tangent);
int  wubu_ball_ttc_rollout_batch(const WuBuBallTtcCfg *cfg,
                                 const double *start_point, uint64_t seed,
                                 uint32_t rollouts, const double *target,
                                 double *points_out, double *rewards_out);

int  wubu_ball_ttc_refine(const WuBuBallTtcCfg *cfg,
                          const double *start_point, const double *target,
                          double *point_inout,
                          WuBuBallTtcRefineReport *report);

int  wubu_ball_ttc_shells_init(const WuBuBallTtcCfg *cfg, uint32_t count,
                               WuBuBallTtcShells *shells);
void wubu_ball_ttc_shells_free(WuBuBallTtcShells *shells);
double wubu_ball_ttc_shell_curvature(const WuBuBallTtcCfg *cfg,
                                     uint32_t index, uint32_t count);
int  wubu_ball_ttc_shell_update(const WuBuBallTtcCfg *cfg,
                                WuBuBallTtcShells *shells, uint32_t index,
                                const double *point, double entropy,
                                uint32_t label, double confidence);
int  wubu_ball_ttc_self_consistency(const WuBuBallTtcCfg *cfg,
                                    const WuBuBallTtcShells *shells,
                                    double *consensus_out,
                                    double *agreement_out);
int  wubu_ball_ttc_nested_search(const WuBuBallTtcCfg *cfg,
                                 const double *target,
                                 WuBuBallTtcShells *shells,
                                 WuBuBallTtcNestedReport *report);

int  wubu_ball_ttc_benchmark(const WuBuBallTtcCfg *cfg, const double *target,
                             uint32_t budget, uint32_t repeats,
                             WuBuBallTtcBenchReport *report);

#endif /* WUBU_BALL_TTC_H */
