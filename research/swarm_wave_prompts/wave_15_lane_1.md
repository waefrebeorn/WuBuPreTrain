# WuBu Swarm Wave Lane wave_15_lane_1

Wave: `wave_15`  |  Lane: 1  |  Priority mix: {"P0": 0, "P1": 10, "P2": 0}

## File locks (exclusive, conflict-free)

You may ONLY modify these paths:

- `src/wubu_ball_ttc.c`

Do NOT edit `Makefile`, `src/wubu_main.c`, `include/wubu_model.h`, or
`scripts/wubu_regression_eval.sh` unless that exact path is listed above.
Shared integration files are reserved for the lane that owns them in this wave;
cross-lane edits are the #1 cause of merge conflicts and are forbidden here.

## Gaps assigned to this lane

### GAP-0565 (P1, original wave 3)

- **File:** `src/wubu_ball_ttc.c`
- **Weakness:** Hyperbolic MCTS uses a fixed exploration constant and no transposition table, so identical latent states are re-expanded. The wubu_ball_ttc_search, wubu_ball_ttc_expand, wubu_ball_ttc_ucb1_score sampling and verification hot path is scalar with no SIMD probability scan, batched request loop, or measured scaling.
- **Fix:** Add transposition detection by quantized latent hash and adaptive exploration from visit statistics. Add SIMD logit scan, batched sampling, and measured multi-request scaling.
- **Metric target:** >= 25% fewer expansions at equal reward and 0 duplicate leaf states; >= 2x tokens/s at batch 8 with identical samples for fixed seeds

### GAP-0566 (P1, original wave 3)

- **File:** `src/wubu_ball_ttc.c`
- **Weakness:** Hyperbolic MCTS uses a fixed exploration constant and no transposition table, so identical latent states are re-expanded. The wubu_ball_ttc_search, wubu_ball_ttc_expand, wubu_ball_ttc_ucb1_score search and decoding path allocates per-token workspaces and duplicates logit buffers instead of reusing a bounded arena.
- **Fix:** Add transposition detection by quantized latent hash and adaptive exploration from visit statistics. Use a caller-provided decoding arena, reuse logit scratch, and bound queue depth.
- **Metric target:** >= 25% fewer expansions at equal reward and 0 duplicate leaf states; >= 30% lower peak RSS at 8 concurrent requests

### GAP-0575 (P1, original wave 3)

- **File:** `src/wubu_ball_ttc.c`
- **Weakness:** Rollout batching and pruning are synchronous and lack parallel worker isolation or early-prune statistics. The wubu_ball_ttc_prune_branch, wubu_ball_ttc_rollout_batch, wubu_ball_ttc_refine sampling and verification hot path is scalar with no SIMD probability scan, batched request loop, or measured scaling.
- **Fix:** Add thread-safe rollout workers, deterministic prune thresholds, and prefix-cache reuse for batch rollouts. Add SIMD logit scan, batched sampling, and measured multi-request scaling.
- **Metric target:** >= 2x rollouts/s and identical best-action selection across worker counts; >= 2x tokens/s at batch 8 with identical samples for fixed seeds

### GAP-0576 (P1, original wave 3)

- **File:** `src/wubu_ball_ttc.c`
- **Weakness:** Rollout batching and pruning are synchronous and lack parallel worker isolation or early-prune statistics. The wubu_ball_ttc_prune_branch, wubu_ball_ttc_rollout_batch, wubu_ball_ttc_refine search and decoding path allocates per-token workspaces and duplicates logit buffers instead of reusing a bounded arena.
- **Fix:** Add thread-safe rollout workers, deterministic prune thresholds, and prefix-cache reuse for batch rollouts. Use a caller-provided decoding arena, reuse logit scratch, and bound queue depth.
- **Metric target:** >= 2x rollouts/s and identical best-action selection across worker counts; >= 30% lower peak RSS at 8 concurrent requests

### GAP-0447 (P1, original wave 4)

- **File:** `src/wubu_ball_ttc.c`
- **Weakness:** TTC verifier search uses one scalar verifier and no calibrated reward normalization, so Best-of-N selection is biased toward score scale. The wubu_ball_ttc_verifier_score, wubu_ball_ttc_verifier_grad, wubu_ball_ttc_best_of_n post-training path caches full f32 logits and oversized token masks with no fp16 reference cache or compact mask representation.
- **Fix:** Add verifier calibration, group-relative scoring, and tie-aware Best-of-N selection. Add fp16 reference logits, packed uint8 masks, and measured reward drift bounds.
- **Metric target:** Best-of-N gain >= 5% over greedy on the reasoning probe and 0 score-scale drift; >= 2x memory reduction with <= 0.5% reward drift

### GAP-0448 (P1, original wave 4)

- **File:** `src/wubu_ball_ttc.c`
- **Weakness:** TTC verifier search uses one scalar verifier and no calibrated reward normalization, so Best-of-N selection is biased toward score scale. Thresholds in wubu_ball_ttc_verifier_score, wubu_ball_ttc_verifier_grad, wubu_ball_ttc_best_of_n are literal constants with no WuBuConfig field, CLI parsing, or range validation.
- **Fix:** Add verifier calibration, group-relative scoring, and tie-aware Best-of-N selection. Move every threshold into WuBuConfig, parse a CLI override, validate ranges, and include it in the config fingerprint.
- **Metric target:** Best-of-N gain >= 5% over greedy on the reasoning probe and 0 score-scale drift; 0 hardcoded thresholds in the audited path and 100% config/CLI roundtrip pass

### GAP-0457 (P1, original wave 4)

- **File:** `src/wubu_ball_ttc.c`
- **Weakness:** Self-play consensus aggregates labels without confidence weighting or diversity preservation, collapsing to the most frequent rollout. The wubu_ball_ttc_majority_vote, wubu_ball_ttc_geodesic_consensus, wubu_ball_ttc_consensus_choice post-training path caches full f32 logits and oversized token masks with no fp16 reference cache or compact mask representation.
- **Fix:** Add conformal confidence weights, a geodesic diversity bonus, and deterministic tie-breaking. Add fp16 reference logits, packed uint8 masks, and measured reward drift bounds.
- **Metric target:** consensus accuracy >= 60% on held-out probes and rollout entropy >= 1.5 nats; >= 2x memory reduction with <= 0.5% reward drift

### GAP-0458 (P1, original wave 4)

- **File:** `src/wubu_ball_ttc.c`
- **Weakness:** Self-play consensus aggregates labels without confidence weighting or diversity preservation, collapsing to the most frequent rollout. Thresholds in wubu_ball_ttc_majority_vote, wubu_ball_ttc_geodesic_consensus, wubu_ball_ttc_consensus_choice are literal constants with no WuBuConfig field, CLI parsing, or range validation.
- **Fix:** Add conformal confidence weights, a geodesic diversity bonus, and deterministic tie-breaking. Move every threshold into WuBuConfig, parse a CLI override, validate ranges, and include it in the config fingerprint.
- **Metric target:** consensus accuracy >= 60% on held-out probes and rollout entropy >= 1.5 nats; 0 hardcoded thresholds in the audited path and 100% config/CLI roundtrip pass

### GAP-0567 (P1, original wave 4)

- **File:** `src/wubu_ball_ttc.c`
- **Weakness:** Hyperbolic MCTS uses a fixed exploration constant and no transposition table, so identical latent states are re-expanded. The wubu_ball_ttc_search, wubu_ball_ttc_expand, wubu_ball_ttc_ucb1_score decoding path keeps f32 logits and KV caches only, with no fp16 or quantized low-memory variant for edge decoding.
- **Fix:** Add transposition detection by quantized latent hash and adaptive exploration from visit statistics. Add fp16 logits and KV paths with max error bounds and a fallback to f32.
- **Metric target:** >= 25% fewer expansions at equal reward and 0 duplicate leaf states; >= 2x KV memory reduction with <= 0.5% top-1 divergence

### GAP-0568 (P1, original wave 4)

- **File:** `src/wubu_ball_ttc.c`
- **Weakness:** Hyperbolic MCTS uses a fixed exploration constant and no transposition table, so identical latent states are re-expanded. Thresholds in wubu_ball_ttc_search, wubu_ball_ttc_expand, wubu_ball_ttc_ucb1_score are literal constants with no WuBuConfig field, CLI parsing, or range validation.
- **Fix:** Add transposition detection by quantized latent hash and adaptive exploration from visit statistics. Move every threshold into WuBuConfig, parse a CLI override, validate ranges, and include it in the config fingerprint.
- **Metric target:** >= 25% fewer expansions at equal reward and 0 duplicate leaf states; 0 hardcoded thresholds in the audited path and 100% config/CLI roundtrip pass

## Required gates (run inside this worktree)

- `make clean && make -j4 all && make -j4 fast` (0 warnings, `-Werror`)
- `make -j4 test` (100% pass)
- `make -j4 san` (ASan + UBSan + LSan, 0 leaks, 0 UB)
- `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` (100% pass)
- `python3 scripts/wubu_gap_orchestrator.py --self-test`

Commit cleanly on your branch. Do not push. Do not rewrite history.
