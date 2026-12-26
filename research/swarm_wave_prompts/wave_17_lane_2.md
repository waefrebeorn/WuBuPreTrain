# WuBu Swarm Wave Lane wave_17_lane_2

Wave: `wave_17`  |  Lane: 2  |  Priority mix: {"P0": 0, "P1": 2, "P2": 8}

## File locks (exclusive, conflict-free)

You may ONLY modify these paths:

- `src/wubu_ball_ttc.c`

Do NOT edit `Makefile`, `src/wubu_main.c`, `include/wubu_model.h`, or
`scripts/wubu_regression_eval.sh` unless that exact path is listed above.
Shared integration files are reserved for the lane that owns them in this wave;
cross-lane edits are the #1 cause of merge conflicts and are forbidden here.

## Gaps assigned to this lane

### GAP-0577 (P1, original wave 4)

- **File:** `src/wubu_ball_ttc.c`
- **Weakness:** Rollout batching and pruning are synchronous and lack parallel worker isolation or early-prune statistics. The wubu_ball_ttc_prune_branch, wubu_ball_ttc_rollout_batch, wubu_ball_ttc_refine decoding path keeps f32 logits and KV caches only, with no fp16 or quantized low-memory variant for edge decoding.
- **Fix:** Add thread-safe rollout workers, deterministic prune thresholds, and prefix-cache reuse for batch rollouts. Add fp16 logits and KV paths with max error bounds and a fallback to f32.
- **Metric target:** >= 2x rollouts/s and identical best-action selection across worker counts; >= 2x KV memory reduction with <= 0.5% top-1 divergence

### GAP-0578 (P1, original wave 4)

- **File:** `src/wubu_ball_ttc.c`
- **Weakness:** Rollout batching and pruning are synchronous and lack parallel worker isolation or early-prune statistics. Thresholds in wubu_ball_ttc_prune_branch, wubu_ball_ttc_rollout_batch, wubu_ball_ttc_refine are literal constants with no WuBuConfig field, CLI parsing, or range validation.
- **Fix:** Add thread-safe rollout workers, deterministic prune thresholds, and prefix-cache reuse for batch rollouts. Move every threshold into WuBuConfig, parse a CLI override, validate ranges, and include it in the config fingerprint.
- **Metric target:** >= 2x rollouts/s and identical best-action selection across worker counts; 0 hardcoded thresholds in the audited path and 100% config/CLI roundtrip pass

### GAP-0449 (P2, original wave 5)

- **File:** `src/wubu_ball_ttc.c`
- **Weakness:** TTC verifier search uses one scalar verifier and no calibrated reward normalization, so Best-of-N selection is biased toward score scale. The wubu_ball_ttc_verifier_score, wubu_ball_ttc_verifier_grad, wubu_ball_ttc_best_of_n path emits no structured counters, so regressions in errors, cycles, or memory are invisible to scorecards.
- **Fix:** Add verifier calibration, group-relative scoring, and tie-aware Best-of-N selection. Emit per-call counters, timing, and error totals into the scorecard/history JSONL with bounded cardinality.
- **Metric target:** Best-of-N gain >= 5% over greedy on the reasoning probe and 0 score-scale drift; 100% required JSON fields populated with <= 1% runtime overhead

### GAP-0450 (P2, original wave 5)

- **File:** `src/wubu_ball_ttc.c`
- **Weakness:** TTC verifier search uses one scalar verifier and no calibrated reward normalization, so Best-of-N selection is biased toward score scale. The wubu_ball_ttc_verifier_score, wubu_ball_ttc_verifier_grad, wubu_ball_ttc_best_of_n policy and preference caches are not serialized with CRC, so resumed RL runs cannot reproduce advantages or KL terms.
- **Fix:** Add verifier calibration, group-relative scoring, and tie-aware Best-of-N selection. Serialize policy, reference-logit cache, and RNG state with CRC and replay parity.
- **Metric target:** Best-of-N gain >= 5% over greedy on the reasoning probe and 0 score-scale drift; 100% resume parity and 0 stale-reference drift

### GAP-0459 (P2, original wave 5)

- **File:** `src/wubu_ball_ttc.c`
- **Weakness:** Self-play consensus aggregates labels without confidence weighting or diversity preservation, collapsing to the most frequent rollout. The wubu_ball_ttc_majority_vote, wubu_ball_ttc_geodesic_consensus, wubu_ball_ttc_consensus_choice path emits no structured counters, so regressions in errors, cycles, or memory are invisible to scorecards.
- **Fix:** Add conformal confidence weights, a geodesic diversity bonus, and deterministic tie-breaking. Emit per-call counters, timing, and error totals into the scorecard/history JSONL with bounded cardinality.
- **Metric target:** consensus accuracy >= 60% on held-out probes and rollout entropy >= 1.5 nats; 100% required JSON fields populated with <= 1% runtime overhead

### GAP-0460 (P2, original wave 5)

- **File:** `src/wubu_ball_ttc.c`
- **Weakness:** Self-play consensus aggregates labels without confidence weighting or diversity preservation, collapsing to the most frequent rollout. The wubu_ball_ttc_majority_vote, wubu_ball_ttc_geodesic_consensus, wubu_ball_ttc_consensus_choice policy and preference caches are not serialized with CRC, so resumed RL runs cannot reproduce advantages or KL terms.
- **Fix:** Add conformal confidence weights, a geodesic diversity bonus, and deterministic tie-breaking. Serialize policy, reference-logit cache, and RNG state with CRC and replay parity.
- **Metric target:** consensus accuracy >= 60% on held-out probes and rollout entropy >= 1.5 nats; 100% resume parity and 0 stale-reference drift

### GAP-0569 (P2, original wave 5)

- **File:** `src/wubu_ball_ttc.c`
- **Weakness:** Hyperbolic MCTS uses a fixed exploration constant and no transposition table, so identical latent states are re-expanded. The wubu_ball_ttc_search, wubu_ball_ttc_expand, wubu_ball_ttc_ucb1_score path emits no structured counters, so regressions in errors, cycles, or memory are invisible to scorecards.
- **Fix:** Add transposition detection by quantized latent hash and adaptive exploration from visit statistics. Emit per-call counters, timing, and error totals into the scorecard/history JSONL with bounded cardinality.
- **Metric target:** >= 25% fewer expansions at equal reward and 0 duplicate leaf states; 100% required JSON fields populated with <= 1% runtime overhead

### GAP-0570 (P2, original wave 5)

- **File:** `src/wubu_ball_ttc.c`
- **Weakness:** Hyperbolic MCTS uses a fixed exploration constant and no transposition table, so identical latent states are re-expanded. State or configuration for wubu_ball_ttc_search, wubu_ball_ttc_expand, wubu_ball_ttc_ucb1_score is not serialized and replay-verified, preventing reproducible resume.
- **Fix:** Add transposition detection by quantized latent hash and adaptive exploration from visit statistics. Add a CRC-protected self-describing checkpoint section and replay identical inputs after reload.
- **Metric target:** >= 25% fewer expansions at equal reward and 0 duplicate leaf states; 100% bit-exact state roundtrip and 100% corrupt-CRC rejection

### GAP-0579 (P2, original wave 5)

- **File:** `src/wubu_ball_ttc.c`
- **Weakness:** Rollout batching and pruning are synchronous and lack parallel worker isolation or early-prune statistics. The wubu_ball_ttc_prune_branch, wubu_ball_ttc_rollout_batch, wubu_ball_ttc_refine path emits no structured counters, so regressions in errors, cycles, or memory are invisible to scorecards.
- **Fix:** Add thread-safe rollout workers, deterministic prune thresholds, and prefix-cache reuse for batch rollouts. Emit per-call counters, timing, and error totals into the scorecard/history JSONL with bounded cardinality.
- **Metric target:** >= 2x rollouts/s and identical best-action selection across worker counts; 100% required JSON fields populated with <= 1% runtime overhead

### GAP-0580 (P2, original wave 5)

- **File:** `src/wubu_ball_ttc.c`
- **Weakness:** Rollout batching and pruning are synchronous and lack parallel worker isolation or early-prune statistics. State or configuration for wubu_ball_ttc_prune_branch, wubu_ball_ttc_rollout_batch, wubu_ball_ttc_refine is not serialized and replay-verified, preventing reproducible resume.
- **Fix:** Add thread-safe rollout workers, deterministic prune thresholds, and prefix-cache reuse for batch rollouts. Add a CRC-protected self-describing checkpoint section and replay identical inputs after reload.
- **Metric target:** >= 2x rollouts/s and identical best-action selection across worker counts; 100% bit-exact state roundtrip and 100% corrupt-CRC rejection

## Required gates (run inside this worktree)

- `make clean && make -j4 all && make -j4 fast` (0 warnings, `-Werror`)
- `make -j4 test` (100% pass)
- `make -j4 san` (ASan + UBSan + LSan, 0 leaks, 0 UB)
- `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` (100% pass)
- `python3 scripts/wubu_gap_orchestrator.py --self-test`

Commit cleanly on your branch. Do not push. Do not rewrite history.
