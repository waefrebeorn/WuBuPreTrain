# WuBu Swarm Wave Lane wave_08_lane_2

Wave: `wave_08`  |  Lane: 2  |  Priority mix: {"P0": 8, "P1": 2, "P2": 0}

## File locks (exclusive, conflict-free)

You may ONLY modify these paths:

- `src/wubu_hive_mesh.c`

Do NOT edit `Makefile`, `src/wubu_main.c`, `include/wubu_model.h`, or
`scripts/wubu_regression_eval.sh` unless that exact path is listed above.
Shared integration files are reserved for the lane that owns them in this wave;
cross-lane edits are the #1 cause of merge conflicts and are forbidden here.

## Gaps assigned to this lane

### GAP-0491 (P0, original wave 1)

- **File:** `src/wubu_hive_mesh.c`
- **Weakness:** Distributed rollout and self-play lack asynchronous sample queues, staleness-aware policy weighting, and deterministic worker rejoin. Boundary coverage for wubu_mesh_elastic_aggregate, wubu_mesh_staleness_weight, wubu_mesh_byzantine_aggregate, wubu_mesh_spsc_push is missing for empty, singleton, unaligned, non-multiple-width, and capacity-limit inputs.
- **Fix:** Add asynchronous rollout queues with staleness-weighted aggregation and epoch-tagged worker state. Add explicit boundary cases and scalar fallbacks for each edge shape, returning deterministic error codes.
- **Metric target:** >= 1.8x rollout throughput with 0 stale-gradient divergence and 100% worker rejoin parity; all 1,000 boundary and fuzz lengths handled with 0 memory faults and 100% pass

### GAP-0492 (P0, original wave 1)

- **File:** `src/wubu_hive_mesh.c`
- **Weakness:** Distributed rollout and self-play lack asynchronous sample queues, staleness-aware policy weighting, and deterministic worker rejoin. The wubu_mesh_elastic_aggregate, wubu_mesh_staleness_weight, wubu_mesh_byzantine_aggregate, wubu_mesh_spsc_push path has no guard for non-finite rewards, zero-variance groups, or overflowing KL terms.
- **Fix:** Add asynchronous rollout queues with staleness-weighted aggregation and epoch-tagged worker state. Add finite reward clamps, epsilon floors for group mean/std, and KL clamping.
- **Metric target:** >= 1.8x rollout throughput with 0 stale-gradient divergence and 100% worker rejoin parity; 0 NaN/Inf over 10,000 randomized reward distributions

### GAP-0591 (P0, original wave 1)

- **File:** `src/wubu_hive_mesh.c`
- **Weakness:** Distributed speculative tree verification validates only a single root path and has no multi-root batch or stale-version rejection. Boundary coverage for wubu_mesh_spec_tree_init, wubu_mesh_spec_tree_add_node, wubu_mesh_spec_verify_tree, wubu_mesh_spec_accept_prob is missing for empty, singleton, unaligned, non-multiple-width, and capacity-limit inputs.
- **Fix:** Verify all active roots in one pass, attach causal masks, and reject stale tree snapshots by epoch. Add explicit boundary cases and scalar fallbacks for each edge shape, returning deterministic error codes.
- **Metric target:** 100% acceptance-rule parity with single-node speculative decode and >= 1.5x batch throughput; all 1,000 boundary and fuzz lengths handled with 0 memory faults and 100% pass

### GAP-0592 (P0, original wave 1)

- **File:** `src/wubu_hive_mesh.c`
- **Weakness:** Distributed speculative tree verification validates only a single root path and has no multi-root batch or stale-version rejection. The wubu_mesh_spec_tree_init, wubu_mesh_spec_tree_add_node, wubu_mesh_spec_verify_tree, wubu_mesh_spec_accept_prob path has no guard for all-masked logits, NaN logits, zero temperature, or zero-probability tails.
- **Fix:** Verify all active roots in one pass, attach causal masks, and reject stale tree snapshots by epoch. Add finite logit checks, temperature floors, mask-aware fallbacks, and explicit error codes.
- **Metric target:** 100% acceptance-rule parity with single-node speculative decode and >= 1.5x batch throughput; 0 NaN/Inf samples over 10,000 adversarial logit vectors

### GAP-0493 (P0, original wave 2)

- **File:** `src/wubu_hive_mesh.c`
- **Weakness:** Distributed rollout and self-play lack asynchronous sample queues, staleness-aware policy weighting, and deterministic worker rejoin. There is no independent differential or brute-force oracle for wubu_mesh_elastic_aggregate, wubu_mesh_staleness_weight, wubu_mesh_byzantine_aggregate, wubu_mesh_spsc_push, so silent drift from the reference math is undetected.
- **Fix:** Add asynchronous rollout queues with staleness-weighted aggregation and epoch-tagged worker state. Add finite-difference or brute-force reference tests for wubu_mesh_elastic_aggregate, wubu_mesh_staleness_weight, wubu_mesh_byzantine_aggregate, wubu_mesh_spsc_push over multiple seeds with tolerance assertions.
- **Metric target:** >= 1.8x rollout throughput with 0 stale-gradient divergence and 100% worker rejoin parity; max relative error <= 1e-4 for numeric paths and exact match 100% for discrete paths

### GAP-0494 (P0, original wave 2)

- **File:** `src/wubu_hive_mesh.c`
- **Weakness:** Distributed rollout and self-play lack asynchronous sample queues, staleness-aware policy weighting, and deterministic worker rejoin. No deterministic malformed-input fuzz or regression fixture is wired into the gate for wubu_mesh_elastic_aggregate, wubu_mesh_staleness_weight, wubu_mesh_byzantine_aggregate, wubu_mesh_spsc_push.
- **Fix:** Add asynchronous rollout queues with staleness-weighted aggregation and epoch-tagged worker state. Add a deterministic fuzz corpus and fast regression fixture for wubu_mesh_elastic_aggregate, wubu_mesh_staleness_weight, wubu_mesh_byzantine_aggregate, wubu_mesh_spsc_push to scripts/wubu_regression_eval.sh.
- **Metric target:** >= 1.8x rollout throughput with 0 stale-gradient divergence and 100% worker rejoin parity; fuzz and regression gate 100% pass in <= 2 s per suite with 0 leaks or sanitizer findings

### GAP-0593 (P0, original wave 2)

- **File:** `src/wubu_hive_mesh.c`
- **Weakness:** Distributed speculative tree verification validates only a single root path and has no multi-root batch or stale-version rejection. There is no independent differential or brute-force oracle for wubu_mesh_spec_tree_init, wubu_mesh_spec_tree_add_node, wubu_mesh_spec_verify_tree, wubu_mesh_spec_accept_prob, so silent drift from the reference math is undetected.
- **Fix:** Verify all active roots in one pass, attach causal masks, and reject stale tree snapshots by epoch. Add finite-difference or brute-force reference tests for wubu_mesh_spec_tree_init, wubu_mesh_spec_tree_add_node, wubu_mesh_spec_verify_tree, wubu_mesh_spec_accept_prob over multiple seeds with tolerance assertions.
- **Metric target:** 100% acceptance-rule parity with single-node speculative decode and >= 1.5x batch throughput; max relative error <= 1e-4 for numeric paths and exact match 100% for discrete paths

### GAP-0594 (P0, original wave 2)

- **File:** `src/wubu_hive_mesh.c`
- **Weakness:** Distributed speculative tree verification validates only a single root path and has no multi-root batch or stale-version rejection. No deterministic malformed-input fuzz or regression fixture is wired into the gate for wubu_mesh_spec_tree_init, wubu_mesh_spec_tree_add_node, wubu_mesh_spec_verify_tree, wubu_mesh_spec_accept_prob.
- **Fix:** Verify all active roots in one pass, attach causal masks, and reject stale tree snapshots by epoch. Add a deterministic fuzz corpus and fast regression fixture for wubu_mesh_spec_tree_init, wubu_mesh_spec_tree_add_node, wubu_mesh_spec_verify_tree, wubu_mesh_spec_accept_prob to scripts/wubu_regression_eval.sh.
- **Metric target:** 100% acceptance-rule parity with single-node speculative decode and >= 1.5x batch throughput; fuzz and regression gate 100% pass in <= 2 s per suite with 0 leaks or sanitizer findings

### GAP-0495 (P1, original wave 3)

- **File:** `src/wubu_hive_mesh.c`
- **Weakness:** Distributed rollout and self-play lack asynchronous sample queues, staleness-aware policy weighting, and deterministic worker rejoin. The wubu_mesh_elastic_aggregate, wubu_mesh_staleness_weight, wubu_mesh_byzantine_aggregate, wubu_mesh_spsc_push rollout and update path runs synchronously and single-process with no batched or parallel execution or measured scaling.
- **Fix:** Add asynchronous rollout queues with staleness-weighted aggregation and epoch-tagged worker state. Add batched rollout workers and parallel gradient accumulation with deterministic reduction order.
- **Metric target:** >= 1.8x rollout throughput with 0 stale-gradient divergence and 100% worker rejoin parity; >= 2x rollout throughput on 4 workers with identical updates

### GAP-0496 (P1, original wave 3)

- **File:** `src/wubu_hive_mesh.c`
- **Weakness:** Distributed rollout and self-play lack asynchronous sample queues, staleness-aware policy weighting, and deterministic worker rejoin. The wubu_mesh_elastic_aggregate, wubu_mesh_staleness_weight, wubu_mesh_byzantine_aggregate, wubu_mesh_spsc_push path allocates per-rollout buffers and copies full prompt histories for every group member.
- **Fix:** Add asynchronous rollout queues with staleness-weighted aggregation and epoch-tagged worker state. Share prompt state across group rollouts, reuse bounded buffers, and stage responses one at a time.
- **Metric target:** >= 1.8x rollout throughput with 0 stale-gradient divergence and 100% worker rejoin parity; >= 30% lower peak RSS at group size 8

## Required gates (run inside this worktree)

- `make clean && make -j4 all && make -j4 fast` (0 warnings, `-Werror`)
- `make -j4 test` (100% pass)
- `make -j4 san` (ASan + UBSan + LSan, 0 leaks, 0 UB)
- `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` (100% pass)
- `python3 scripts/wubu_gap_orchestrator.py --self-test`

Commit cleanly on your branch. Do not push. Do not rewrite history.
