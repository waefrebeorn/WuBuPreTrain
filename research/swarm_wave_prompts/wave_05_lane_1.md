# WuBu Swarm Wave Lane wave_05_lane_1

Wave: `wave_05`  |  Lane: 1  |  Priority mix: {"P0": 10, "P1": 0, "P2": 0}

## File locks (exclusive, conflict-free)

You may ONLY modify these paths:

- `src/wubu_ball_ttc.c`

Do NOT edit `Makefile`, `src/wubu_main.c`, `include/wubu_model.h`, or
`scripts/wubu_regression_eval.sh` unless that exact path is listed above.
Shared integration files are reserved for the lane that owns them in this wave;
cross-lane edits are the #1 cause of merge conflicts and are forbidden here.

## Gaps assigned to this lane

### GAP-0441 (P0, original wave 1)

- **File:** `src/wubu_ball_ttc.c`
- **Weakness:** TTC verifier search uses one scalar verifier and no calibrated reward normalization, so Best-of-N selection is biased toward score scale. Boundary coverage for wubu_ball_ttc_verifier_score, wubu_ball_ttc_verifier_grad, wubu_ball_ttc_best_of_n is missing for empty, singleton, unaligned, non-multiple-width, and capacity-limit inputs.
- **Fix:** Add verifier calibration, group-relative scoring, and tie-aware Best-of-N selection. Add explicit boundary cases and scalar fallbacks for each edge shape, returning deterministic error codes.
- **Metric target:** Best-of-N gain >= 5% over greedy on the reasoning probe and 0 score-scale drift; all 1,000 boundary and fuzz lengths handled with 0 memory faults and 100% pass

### GAP-0442 (P0, original wave 1)

- **File:** `src/wubu_ball_ttc.c`
- **Weakness:** TTC verifier search uses one scalar verifier and no calibrated reward normalization, so Best-of-N selection is biased toward score scale. The wubu_ball_ttc_verifier_score, wubu_ball_ttc_verifier_grad, wubu_ball_ttc_best_of_n path has no guard for non-finite rewards, zero-variance groups, or overflowing KL terms.
- **Fix:** Add verifier calibration, group-relative scoring, and tie-aware Best-of-N selection. Add finite reward clamps, epsilon floors for group mean/std, and KL clamping.
- **Metric target:** Best-of-N gain >= 5% over greedy on the reasoning probe and 0 score-scale drift; 0 NaN/Inf over 10,000 randomized reward distributions

### GAP-0451 (P0, original wave 1)

- **File:** `src/wubu_ball_ttc.c`
- **Weakness:** Self-play consensus aggregates labels without confidence weighting or diversity preservation, collapsing to the most frequent rollout. Boundary coverage for wubu_ball_ttc_majority_vote, wubu_ball_ttc_geodesic_consensus, wubu_ball_ttc_consensus_choice is missing for empty, singleton, unaligned, non-multiple-width, and capacity-limit inputs.
- **Fix:** Add conformal confidence weights, a geodesic diversity bonus, and deterministic tie-breaking. Add explicit boundary cases and scalar fallbacks for each edge shape, returning deterministic error codes.
- **Metric target:** consensus accuracy >= 60% on held-out probes and rollout entropy >= 1.5 nats; all 1,000 boundary and fuzz lengths handled with 0 memory faults and 100% pass

### GAP-0452 (P0, original wave 1)

- **File:** `src/wubu_ball_ttc.c`
- **Weakness:** Self-play consensus aggregates labels without confidence weighting or diversity preservation, collapsing to the most frequent rollout. The wubu_ball_ttc_majority_vote, wubu_ball_ttc_geodesic_consensus, wubu_ball_ttc_consensus_choice path has no guard for non-finite rewards, zero-variance groups, or overflowing KL terms.
- **Fix:** Add conformal confidence weights, a geodesic diversity bonus, and deterministic tie-breaking. Add finite reward clamps, epsilon floors for group mean/std, and KL clamping.
- **Metric target:** consensus accuracy >= 60% on held-out probes and rollout entropy >= 1.5 nats; 0 NaN/Inf over 10,000 randomized reward distributions

### GAP-0561 (P0, original wave 1)

- **File:** `src/wubu_ball_ttc.c`
- **Weakness:** Hyperbolic MCTS uses a fixed exploration constant and no transposition table, so identical latent states are re-expanded. Boundary coverage for wubu_ball_ttc_search, wubu_ball_ttc_expand, wubu_ball_ttc_ucb1_score is missing for empty, singleton, unaligned, non-multiple-width, and capacity-limit inputs.
- **Fix:** Add transposition detection by quantized latent hash and adaptive exploration from visit statistics. Add explicit boundary cases and scalar fallbacks for each edge shape, returning deterministic error codes.
- **Metric target:** >= 25% fewer expansions at equal reward and 0 duplicate leaf states; all 1,000 boundary and fuzz lengths handled with 0 memory faults and 100% pass

### GAP-0562 (P0, original wave 1)

- **File:** `src/wubu_ball_ttc.c`
- **Weakness:** Hyperbolic MCTS uses a fixed exploration constant and no transposition table, so identical latent states are re-expanded. The wubu_ball_ttc_search, wubu_ball_ttc_expand, wubu_ball_ttc_ucb1_score path has no guard for all-masked logits, NaN logits, zero temperature, or zero-probability tails.
- **Fix:** Add transposition detection by quantized latent hash and adaptive exploration from visit statistics. Add finite logit checks, temperature floors, mask-aware fallbacks, and explicit error codes.
- **Metric target:** >= 25% fewer expansions at equal reward and 0 duplicate leaf states; 0 NaN/Inf samples over 10,000 adversarial logit vectors

### GAP-0571 (P0, original wave 1)

- **File:** `src/wubu_ball_ttc.c`
- **Weakness:** Rollout batching and pruning are synchronous and lack parallel worker isolation or early-prune statistics. Boundary coverage for wubu_ball_ttc_prune_branch, wubu_ball_ttc_rollout_batch, wubu_ball_ttc_refine is missing for empty, singleton, unaligned, non-multiple-width, and capacity-limit inputs.
- **Fix:** Add thread-safe rollout workers, deterministic prune thresholds, and prefix-cache reuse for batch rollouts. Add explicit boundary cases and scalar fallbacks for each edge shape, returning deterministic error codes.
- **Metric target:** >= 2x rollouts/s and identical best-action selection across worker counts; all 1,000 boundary and fuzz lengths handled with 0 memory faults and 100% pass

### GAP-0572 (P0, original wave 1)

- **File:** `src/wubu_ball_ttc.c`
- **Weakness:** Rollout batching and pruning are synchronous and lack parallel worker isolation or early-prune statistics. The wubu_ball_ttc_prune_branch, wubu_ball_ttc_rollout_batch, wubu_ball_ttc_refine path has no guard for all-masked logits, NaN logits, zero temperature, or zero-probability tails.
- **Fix:** Add thread-safe rollout workers, deterministic prune thresholds, and prefix-cache reuse for batch rollouts. Add finite logit checks, temperature floors, mask-aware fallbacks, and explicit error codes.
- **Metric target:** >= 2x rollouts/s and identical best-action selection across worker counts; 0 NaN/Inf samples over 10,000 adversarial logit vectors

### GAP-0443 (P0, original wave 2)

- **File:** `src/wubu_ball_ttc.c`
- **Weakness:** TTC verifier search uses one scalar verifier and no calibrated reward normalization, so Best-of-N selection is biased toward score scale. There is no independent differential or brute-force oracle for wubu_ball_ttc_verifier_score, wubu_ball_ttc_verifier_grad, wubu_ball_ttc_best_of_n, so silent drift from the reference math is undetected.
- **Fix:** Add verifier calibration, group-relative scoring, and tie-aware Best-of-N selection. Add finite-difference or brute-force reference tests for wubu_ball_ttc_verifier_score, wubu_ball_ttc_verifier_grad, wubu_ball_ttc_best_of_n over multiple seeds with tolerance assertions.
- **Metric target:** Best-of-N gain >= 5% over greedy on the reasoning probe and 0 score-scale drift; max relative error <= 1e-4 for numeric paths and exact match 100% for discrete paths

### GAP-0444 (P0, original wave 2)

- **File:** `src/wubu_ball_ttc.c`
- **Weakness:** TTC verifier search uses one scalar verifier and no calibrated reward normalization, so Best-of-N selection is biased toward score scale. No deterministic malformed-input fuzz or regression fixture is wired into the gate for wubu_ball_ttc_verifier_score, wubu_ball_ttc_verifier_grad, wubu_ball_ttc_best_of_n.
- **Fix:** Add verifier calibration, group-relative scoring, and tie-aware Best-of-N selection. Add a deterministic fuzz corpus and fast regression fixture for wubu_ball_ttc_verifier_score, wubu_ball_ttc_verifier_grad, wubu_ball_ttc_best_of_n to scripts/wubu_regression_eval.sh.
- **Metric target:** Best-of-N gain >= 5% over greedy on the reasoning probe and 0 score-scale drift; fuzz and regression gate 100% pass in <= 2 s per suite with 0 leaks or sanitizer findings

## Required gates (run inside this worktree)

- `make clean && make -j4 all && make -j4 fast` (0 warnings, `-Werror`)
- `make -j4 test` (100% pass)
- `make -j4 san` (ASan + UBSan + LSan, 0 leaks, 0 UB)
- `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` (100% pass)
- `python3 scripts/wubu_gap_orchestrator.py --self-test`

Commit cleanly on your branch. Do not push. Do not rewrite history.
