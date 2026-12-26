# WuBu Swarm Wave Lane wave_06_lane_2

Wave: `wave_06`  |  Lane: 2  |  Priority mix: {"P0": 6, "P1": 4, "P2": 0}

## File locks (exclusive, conflict-free)

You may ONLY modify these paths:

- `src/wubu_ball_ttc.c`

Do NOT edit `Makefile`, `src/wubu_main.c`, `include/wubu_model.h`, or
`scripts/wubu_regression_eval.sh` unless that exact path is listed above.
Shared integration files are reserved for the lane that owns them in this wave;
cross-lane edits are the #1 cause of merge conflicts and are forbidden here.

## Gaps assigned to this lane

### GAP-0453 (P0, original wave 2)

- **File:** `src/wubu_ball_ttc.c`
- **Weakness:** Self-play consensus aggregates labels without confidence weighting or diversity preservation, collapsing to the most frequent rollout. There is no independent differential or brute-force oracle for wubu_ball_ttc_majority_vote, wubu_ball_ttc_geodesic_consensus, wubu_ball_ttc_consensus_choice, so silent drift from the reference math is undetected.
- **Fix:** Add conformal confidence weights, a geodesic diversity bonus, and deterministic tie-breaking. Add finite-difference or brute-force reference tests for wubu_ball_ttc_majority_vote, wubu_ball_ttc_geodesic_consensus, wubu_ball_ttc_consensus_choice over multiple seeds with tolerance assertions.
- **Metric target:** consensus accuracy >= 60% on held-out probes and rollout entropy >= 1.5 nats; max relative error <= 1e-4 for numeric paths and exact match 100% for discrete paths

### GAP-0454 (P0, original wave 2)

- **File:** `src/wubu_ball_ttc.c`
- **Weakness:** Self-play consensus aggregates labels without confidence weighting or diversity preservation, collapsing to the most frequent rollout. No deterministic malformed-input fuzz or regression fixture is wired into the gate for wubu_ball_ttc_majority_vote, wubu_ball_ttc_geodesic_consensus, wubu_ball_ttc_consensus_choice.
- **Fix:** Add conformal confidence weights, a geodesic diversity bonus, and deterministic tie-breaking. Add a deterministic fuzz corpus and fast regression fixture for wubu_ball_ttc_majority_vote, wubu_ball_ttc_geodesic_consensus, wubu_ball_ttc_consensus_choice to scripts/wubu_regression_eval.sh.
- **Metric target:** consensus accuracy >= 60% on held-out probes and rollout entropy >= 1.5 nats; fuzz and regression gate 100% pass in <= 2 s per suite with 0 leaks or sanitizer findings

### GAP-0563 (P0, original wave 2)

- **File:** `src/wubu_ball_ttc.c`
- **Weakness:** Hyperbolic MCTS uses a fixed exploration constant and no transposition table, so identical latent states are re-expanded. There is no independent differential or brute-force oracle for wubu_ball_ttc_search, wubu_ball_ttc_expand, wubu_ball_ttc_ucb1_score, so silent drift from the reference math is undetected.
- **Fix:** Add transposition detection by quantized latent hash and adaptive exploration from visit statistics. Add finite-difference or brute-force reference tests for wubu_ball_ttc_search, wubu_ball_ttc_expand, wubu_ball_ttc_ucb1_score over multiple seeds with tolerance assertions.
- **Metric target:** >= 25% fewer expansions at equal reward and 0 duplicate leaf states; max relative error <= 1e-4 for numeric paths and exact match 100% for discrete paths

### GAP-0564 (P0, original wave 2)

- **File:** `src/wubu_ball_ttc.c`
- **Weakness:** Hyperbolic MCTS uses a fixed exploration constant and no transposition table, so identical latent states are re-expanded. No deterministic malformed-input fuzz or regression fixture is wired into the gate for wubu_ball_ttc_search, wubu_ball_ttc_expand, wubu_ball_ttc_ucb1_score.
- **Fix:** Add transposition detection by quantized latent hash and adaptive exploration from visit statistics. Add a deterministic fuzz corpus and fast regression fixture for wubu_ball_ttc_search, wubu_ball_ttc_expand, wubu_ball_ttc_ucb1_score to scripts/wubu_regression_eval.sh.
- **Metric target:** >= 25% fewer expansions at equal reward and 0 duplicate leaf states; fuzz and regression gate 100% pass in <= 2 s per suite with 0 leaks or sanitizer findings

### GAP-0573 (P0, original wave 2)

- **File:** `src/wubu_ball_ttc.c`
- **Weakness:** Rollout batching and pruning are synchronous and lack parallel worker isolation or early-prune statistics. There is no independent differential or brute-force oracle for wubu_ball_ttc_prune_branch, wubu_ball_ttc_rollout_batch, wubu_ball_ttc_refine, so silent drift from the reference math is undetected.
- **Fix:** Add thread-safe rollout workers, deterministic prune thresholds, and prefix-cache reuse for batch rollouts. Add finite-difference or brute-force reference tests for wubu_ball_ttc_prune_branch, wubu_ball_ttc_rollout_batch, wubu_ball_ttc_refine over multiple seeds with tolerance assertions.
- **Metric target:** >= 2x rollouts/s and identical best-action selection across worker counts; max relative error <= 1e-4 for numeric paths and exact match 100% for discrete paths

### GAP-0574 (P0, original wave 2)

- **File:** `src/wubu_ball_ttc.c`
- **Weakness:** Rollout batching and pruning are synchronous and lack parallel worker isolation or early-prune statistics. No deterministic malformed-input fuzz or regression fixture is wired into the gate for wubu_ball_ttc_prune_branch, wubu_ball_ttc_rollout_batch, wubu_ball_ttc_refine.
- **Fix:** Add thread-safe rollout workers, deterministic prune thresholds, and prefix-cache reuse for batch rollouts. Add a deterministic fuzz corpus and fast regression fixture for wubu_ball_ttc_prune_branch, wubu_ball_ttc_rollout_batch, wubu_ball_ttc_refine to scripts/wubu_regression_eval.sh.
- **Metric target:** >= 2x rollouts/s and identical best-action selection across worker counts; fuzz and regression gate 100% pass in <= 2 s per suite with 0 leaks or sanitizer findings

### GAP-0445 (P1, original wave 3)

- **File:** `src/wubu_ball_ttc.c`
- **Weakness:** TTC verifier search uses one scalar verifier and no calibrated reward normalization, so Best-of-N selection is biased toward score scale. The wubu_ball_ttc_verifier_score, wubu_ball_ttc_verifier_grad, wubu_ball_ttc_best_of_n rollout and update path runs synchronously and single-process with no batched or parallel execution or measured scaling.
- **Fix:** Add verifier calibration, group-relative scoring, and tie-aware Best-of-N selection. Add batched rollout workers and parallel gradient accumulation with deterministic reduction order.
- **Metric target:** Best-of-N gain >= 5% over greedy on the reasoning probe and 0 score-scale drift; >= 2x rollout throughput on 4 workers with identical updates

### GAP-0446 (P1, original wave 3)

- **File:** `src/wubu_ball_ttc.c`
- **Weakness:** TTC verifier search uses one scalar verifier and no calibrated reward normalization, so Best-of-N selection is biased toward score scale. The wubu_ball_ttc_verifier_score, wubu_ball_ttc_verifier_grad, wubu_ball_ttc_best_of_n path allocates per-rollout buffers and copies full prompt histories for every group member.
- **Fix:** Add verifier calibration, group-relative scoring, and tie-aware Best-of-N selection. Share prompt state across group rollouts, reuse bounded buffers, and stage responses one at a time.
- **Metric target:** Best-of-N gain >= 5% over greedy on the reasoning probe and 0 score-scale drift; >= 30% lower peak RSS at group size 8

### GAP-0455 (P1, original wave 3)

- **File:** `src/wubu_ball_ttc.c`
- **Weakness:** Self-play consensus aggregates labels without confidence weighting or diversity preservation, collapsing to the most frequent rollout. The wubu_ball_ttc_majority_vote, wubu_ball_ttc_geodesic_consensus, wubu_ball_ttc_consensus_choice rollout and update path runs synchronously and single-process with no batched or parallel execution or measured scaling.
- **Fix:** Add conformal confidence weights, a geodesic diversity bonus, and deterministic tie-breaking. Add batched rollout workers and parallel gradient accumulation with deterministic reduction order.
- **Metric target:** consensus accuracy >= 60% on held-out probes and rollout entropy >= 1.5 nats; >= 2x rollout throughput on 4 workers with identical updates

### GAP-0456 (P1, original wave 3)

- **File:** `src/wubu_ball_ttc.c`
- **Weakness:** Self-play consensus aggregates labels without confidence weighting or diversity preservation, collapsing to the most frequent rollout. The wubu_ball_ttc_majority_vote, wubu_ball_ttc_geodesic_consensus, wubu_ball_ttc_consensus_choice path allocates per-rollout buffers and copies full prompt histories for every group member.
- **Fix:** Add conformal confidence weights, a geodesic diversity bonus, and deterministic tie-breaking. Share prompt state across group rollouts, reuse bounded buffers, and stage responses one at a time.
- **Metric target:** consensus accuracy >= 60% on held-out probes and rollout entropy >= 1.5 nats; >= 30% lower peak RSS at group size 8

## Required gates (run inside this worktree)

- `make clean && make -j4 all && make -j4 fast` (0 warnings, `-Werror`)
- `make -j4 test` (100% pass)
- `make -j4 san` (ASan + UBSan + LSan, 0 leaks, 0 UB)
- `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` (100% pass)
- `python3 scripts/wubu_gap_orchestrator.py --self-test`

Commit cleanly on your branch. Do not push. Do not rewrite history.
