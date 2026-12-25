# Wave 10A Hyperbolic Test-Time Compute (Poincaré MCTS & Reasoning)

Self-contained hyperbolic test-time compute engine for WuBu. The delivery adds
only new files and leaves the shared build graph, existing sources, and API
surface untouched.

New files:

- `include/wubu_ball_ttc.h` — public C11 configuration, search, verifier,
  consensus, budget, shell, refinement, and benchmark APIs
- `src/wubu_ball_ttc.c` — implementation using libc and libm only
- `tests/test_ball_ttc.c` — deterministic 35-case regression suite (243
  assertions)
- `docs/WAVE10A_BALL_TTC.md` — this measurement and upgrade record

Every tunable value (curvature, interior radius bound, MCTS exploration and
geometry gain, branching factor, depth, node capacity, horosphere threshold,
verifier beta/gain/bias, consensus step/tolerance/weights, entropy temperature,
budget base/gains/bounds, refinement step/backtracking/tolerance, rollout depth
and scale, shell count, and seed) is supplied by `WuBuBallTtcCfg` or a
caller-owned tensor. No versioned filenames or symbols and no global manifold
constants are introduced.

## Exact 35 W2500 upgrades

| W2500 ID | Upgrade | Public API | Regression test |
|---|---|---|---|
| W2500-2635 | Poincaré exp/log round-trip and geodesic tangent step | `wubu_ball_ttc_exp0`, `wubu_ball_ttc_log0`, `wubu_ball_ttc_geodesic_step` | `test_exp0_log0_roundtrip` |
| W2500-2636 | Poincaré geodesic distance metric | `wubu_ball_ttc_geodesic_distance` | `test_geodesic_distance` |
| W2500-2637 | Möbius gyro-addition and exact geodesic midpoint | `wubu_ball_ttc_mobius_add`, `wubu_ball_ttc_geodesic_midpoint` | `test_mobius_midpoint` |
| W2500-2638 | Conformal factor of the Poincaré metric | `wubu_ball_ttc_conformal_factor` | `test_conformal_factor` |
| W2500-2639 | Horosphere level functional | `wubu_ball_ttc_horosphere_level` | `test_horosphere` |
| W2500-2640 | Config, NaN, and outside-ball validation | `wubu_ball_ttc_cfg_validate` and all entry points | `test_cfg_validation` |
| W2500-2641 | MCTS tree lifecycle and reset | `wubu_ball_ttc_tree_init`, `wubu_ball_ttc_tree_reset`, `wubu_ball_ttc_tree_free` | `test_tree_lifecycle` |
| W2500-2642 | Ball-node expansion with normalized priors | `wubu_ball_ttc_expand` | `test_expand_priors` |
| W2500-2643 | UCB1-on-Ball exploration score | `wubu_ball_ttc_ucb1_score` | `test_ucb1_score` |
| W2500-2644 | UCB1 child selection with pruning filter | `wubu_ball_ttc_select` | `test_select_children` |
| W2500-2645 | Geodesic reward backpropagation | `wubu_ball_ttc_backpropagate` | `test_backpropagate` |
| W2500-2646 | Budgeted Poincaré MCTS search | `wubu_ball_ttc_search` | `test_search` |
| W2500-2647 | Hyperbolic process-reward verifier scoring | `wubu_ball_ttc_verifier_score` | `test_verifier_score` |
| W2500-2648 | Analytic verifier gradient | `wubu_ball_ttc_verifier_grad` | `test_verifier_grad` |
| W2500-2649 | Central finite-difference verifier check | `wubu_ball_ttc_verifier_fd_grad` | `test_verifier_fd` |
| W2500-2650 | Best-of-N verifier ranking | `wubu_ball_ttc_best_of_n` | `test_best_of_n` |
| W2500-2651 | Confidence-weighted majority voting | `wubu_ball_ttc_majority_vote` | `test_majority_vote` |
| W2500-2652 | Geodesic Fréchet consensus | `wubu_ball_ttc_geodesic_consensus` | `test_geodesic_consensus` |
| W2500-2653 | Softmax entropy estimator | `wubu_ball_ttc_entropy` | `test_entropy` |
| W2500-2654 | Curvature interior-slack estimator | `wubu_ball_ttc_curvature_slack` | `test_curvature_slack` |
| W2500-2655 | Entropy/curvature adaptive compute budget | `wubu_ball_ttc_compute_budget` | `test_compute_budget` |
| W2500-2656 | Per-shell adaptive budget plan | `wubu_ball_ttc_budget_plan` | `test_budget_plan` |
| W2500-2657 | Horosphere prune decision | `wubu_ball_ttc_should_prune` | `test_should_prune` |
| W2500-2658 | Branch pruning with visit refund | `wubu_ball_ttc_prune_branch` | `test_prune_branch` |
| W2500-2659 | Backtracking to nearest viable ancestor | `wubu_ball_ttc_backtrack` | `test_backtrack` |
| W2500-2660 | Nested shell curvature annealing | `wubu_ball_ttc_shell_curvature` | `test_shell_curvature` |
| W2500-2661 | Nested reasoning shell state update | `wubu_ball_ttc_shell_update` | `test_shell_update` |
| W2500-2662 | Self-consistency across nested shells | `wubu_ball_ttc_self_consistency` | `test_self_consistency` |
| W2500-2663 | Iterative refinement loop | `wubu_ball_ttc_refine` | `test_refine` |
| W2500-2664 | Refinement backtracking stopping criterion | `WuBuBallTtcRefineReport`, `wubu_ball_ttc_refine` | `test_refine_stopping` |
| W2500-2665 | Combined geodesic consensus and majority choice | `wubu_ball_ttc_consensus_choice` | `test_consensus_choice` |
| W2500-2666 | Deterministic seeded rollout policy | `wubu_ball_ttc_seed_child` | `test_seed_child` |
| W2500-2667 | Deterministic rollout batch | `wubu_ball_ttc_rollout_batch` | `test_rollout_batch` |
| W2500-2668 | Nested reasoning shell search pipeline | `wubu_ball_ttc_nested_search` | `test_nested_search` |
| W2500-2669 | Hyperbolic TTC throughput benchmark | `wubu_ball_ttc_benchmark` | `test_benchmark` |

All 35 upgrades are implemented and covered: **35/35**.

## Algorithmic structure

The geometry uses the curvature-`c` Poincaré ball with radius bound
`max_norm_ratio / sqrt(c)`:

```text
exp_0(v)         = tanh(sqrt(c)||v|| / 2) / (sqrt(c)||v||) * v
log_0(x)         = 2 atanh(sqrt(c)||x||) / (sqrt(c)||x||) * x
d_c(x, y)        = acosh(1 + 2c||x-y||^2 / ((1-c||x||^2)(1-c||y||^2))) / sqrt(c)
x (+) y          = ((1 + 2c<x,y> + c||y||^2) x + (1 - c||x||^2) y)
                   / (1 + 2c<x,y> + c^2||x||^2||y||^2)
geodesic step    = x (+) exp_0(v)
midpoint(x, y)   = x (+) exp_0(0.5 * log_0((-x) (+) y))
```

A node's UCB1-on-Ball score adds a geodesic exploration term to the classic
UCB1 statistic:

```text
score(parent, child) = Q(child) + c_ucb * sqrt(ln(N_parent + 1) / (n_child + eps))
                     + g_geo * d(parent, child) / (1 + depth_child)
                     + w_prior * prior(child)
```

The hyperbolic process-reward verifier is `R(x) = gain * exp(-beta * d(x, t)) +
bias`. Its analytic gradient in the chart is

```text
dR/dx_i = -beta * gain * exp(-beta d) * (1/sqrt(c)) * acosh'(u) * du/dx_i
du/dx_i = 4c/(A B) * ( (x_i - y_i) + c D x_i / A )
A = 1 - c||x||^2, B = 1 - c||y||^2, D = ||x - y||^2, u = 1 + 2cD/(AB)
```

Iterative refinement performs Riemannian gradient ascent with a monotone
backtracking line search: the chart gradient is scaled by the inverse metric
`(1 - c||x||^2)^2 / 4`, moved via the geodesic step, and the step is shrunk by
`refine_backtrack` until the verifier improves by more than
`refine_tolerance`.

Horosphere pruning uses the level `h(x) = log((1 - c||x||^2) /
(c||x - p||^2))` toward the target boundary point `p`; branches below
`horosphere_threshold` are pruned with a visit/value refund, and backtracking
climbs to the nearest ancestor that still owns an unpruned child.

## Measured numbers

Deterministic metric lines from the optimized test binary:

```text
METRIC mcts_best_reward=0.86010331929
METRIC mcts_best_distance=0.150702758242
METRIC verifier_fd_max_abs=9.21882570282e-11
METRIC refine_final_score=1
METRIC refine_iterations=18
METRIC nested_shells_agreement=0.803531792986
METRIC nested_total_simulations=17
METRIC ttc_simulations_per_sec=955223.881
METRIC ttc_mean_geodesic_distance=0.230273879015
```

- Analytic verifier gradient matches the central finite-difference gradient to
  `9.22e-11` on the `dim=3` check (`< 1e-6` assertion).
- Iterative refinement reaches the verifier maximum (`1.0`) in `18` inner
  iterations on the `dim=3` case (`< 1e-10` score convergence).
- Budgeted Poincaré MCTS reaches reward `0.8601` at geodesic distance `0.1507`
  from the target for a 24-simulation budget with branching factor 3.
- Nested reasoning shells reach agreement `0.8035` over 3 shells and
  `17` total simulations with the configured budget bounds.
- Throughput is ~`9.5e5` MCTS simulations/s for the `dim=4`, 16-simulation,
  4-repeat benchmark on this container; sanitizer throughput is lower.

## Build, test, and sanitizer results

Optimized command:

```bash
gcc -std=c11 -O2 -Wall -Wextra -Werror -Iinclude \
  src/wubu_ball_ttc.c tests/test_ball_ttc.c -lm -o /tmp/test_ball_ttc
/tmp/test_ball_ttc
```

Result: `RESULT pass=243 fail=0 total=243`, zero warnings.

Sanitizer command:

```bash
gcc -std=c11 -fsanitize=address,undefined,leak -g -Wall -Wextra -Werror \
  -Iinclude src/wubu_ball_ttc.c tests/test_ball_ttc.c -lm \
  -o /tmp/test_ball_ttc_san
ASAN_OPTIONS=detect_leaks=1:abort_on_error=1 \
UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 \
  /tmp/test_ball_ttc_san
```

Result: `RESULT pass=243 fail=0 total=243`, 0 ASan findings, 0 UBSan findings,
0 leaks.

## Before / after

- Before: no hyperbolic test-time compute module, no Poincaré MCTS, no
  hyperbolic process-reward verifier, no geodesic consensus, no horosphere
  pruning/backtracking, no nested-shell self-consistency, and no refinement
  loop existed; 0 dedicated assertions covered these behaviors.
- After: all 35 upgrades are implemented in new self-contained files and
  covered by 243 passing assertions under optimized and sanitizer builds.
