# WuBu Swarm Wave Lane wave_17_lane_5

Wave: `wave_17`  |  Lane: 5  |  Priority mix: {"P0": 0, "P1": 6, "P2": 4}

## File locks (exclusive, conflict-free)

You may ONLY modify these paths:

- `src/wubu_hive_mesh.c`

Do NOT edit `Makefile`, `src/wubu_main.c`, `include/wubu_model.h`, or
`scripts/wubu_regression_eval.sh` unless that exact path is listed above.
Shared integration files are reserved for the lane that owns them in this wave;
cross-lane edits are the #1 cause of merge conflicts and are forbidden here.

## Gaps assigned to this lane

### GAP-0595 (P1, original wave 3)

- **File:** `src/wubu_hive_mesh.c`
- **Weakness:** Distributed speculative tree verification validates only a single root path and has no multi-root batch or stale-version rejection. The wubu_mesh_spec_tree_init, wubu_mesh_spec_tree_add_node, wubu_mesh_spec_verify_tree, wubu_mesh_spec_accept_prob sampling and verification hot path is scalar with no SIMD probability scan, batched request loop, or measured scaling.
- **Fix:** Verify all active roots in one pass, attach causal masks, and reject stale tree snapshots by epoch. Add SIMD logit scan, batched sampling, and measured multi-request scaling.
- **Metric target:** 100% acceptance-rule parity with single-node speculative decode and >= 1.5x batch throughput; >= 2x tokens/s at batch 8 with identical samples for fixed seeds

### GAP-0596 (P1, original wave 3)

- **File:** `src/wubu_hive_mesh.c`
- **Weakness:** Distributed speculative tree verification validates only a single root path and has no multi-root batch or stale-version rejection. The wubu_mesh_spec_tree_init, wubu_mesh_spec_tree_add_node, wubu_mesh_spec_verify_tree, wubu_mesh_spec_accept_prob search and decoding path allocates per-token workspaces and duplicates logit buffers instead of reusing a bounded arena.
- **Fix:** Verify all active roots in one pass, attach causal masks, and reject stale tree snapshots by epoch. Use a caller-provided decoding arena, reuse logit scratch, and bound queue depth.
- **Metric target:** 100% acceptance-rule parity with single-node speculative decode and >= 1.5x batch throughput; >= 30% lower peak RSS at 8 concurrent requests

### GAP-0497 (P1, original wave 4)

- **File:** `src/wubu_hive_mesh.c`
- **Weakness:** Distributed rollout and self-play lack asynchronous sample queues, staleness-aware policy weighting, and deterministic worker rejoin. The wubu_mesh_elastic_aggregate, wubu_mesh_staleness_weight, wubu_mesh_byzantine_aggregate, wubu_mesh_spsc_push post-training path caches full f32 logits and oversized token masks with no fp16 reference cache or compact mask representation.
- **Fix:** Add asynchronous rollout queues with staleness-weighted aggregation and epoch-tagged worker state. Add fp16 reference logits, packed uint8 masks, and measured reward drift bounds.
- **Metric target:** >= 1.8x rollout throughput with 0 stale-gradient divergence and 100% worker rejoin parity; >= 2x memory reduction with <= 0.5% reward drift

### GAP-0498 (P1, original wave 4)

- **File:** `src/wubu_hive_mesh.c`
- **Weakness:** Distributed rollout and self-play lack asynchronous sample queues, staleness-aware policy weighting, and deterministic worker rejoin. Thresholds in wubu_mesh_elastic_aggregate, wubu_mesh_staleness_weight, wubu_mesh_byzantine_aggregate, wubu_mesh_spsc_push are literal constants with no WuBuConfig field, CLI parsing, or range validation.
- **Fix:** Add asynchronous rollout queues with staleness-weighted aggregation and epoch-tagged worker state. Move every threshold into WuBuConfig, parse a CLI override, validate ranges, and include it in the config fingerprint.
- **Metric target:** >= 1.8x rollout throughput with 0 stale-gradient divergence and 100% worker rejoin parity; 0 hardcoded thresholds in the audited path and 100% config/CLI roundtrip pass

### GAP-0597 (P1, original wave 4)

- **File:** `src/wubu_hive_mesh.c`
- **Weakness:** Distributed speculative tree verification validates only a single root path and has no multi-root batch or stale-version rejection. The wubu_mesh_spec_tree_init, wubu_mesh_spec_tree_add_node, wubu_mesh_spec_verify_tree, wubu_mesh_spec_accept_prob decoding path keeps f32 logits and KV caches only, with no fp16 or quantized low-memory variant for edge decoding.
- **Fix:** Verify all active roots in one pass, attach causal masks, and reject stale tree snapshots by epoch. Add fp16 logits and KV paths with max error bounds and a fallback to f32.
- **Metric target:** 100% acceptance-rule parity with single-node speculative decode and >= 1.5x batch throughput; >= 2x KV memory reduction with <= 0.5% top-1 divergence

### GAP-0598 (P1, original wave 4)

- **File:** `src/wubu_hive_mesh.c`
- **Weakness:** Distributed speculative tree verification validates only a single root path and has no multi-root batch or stale-version rejection. Thresholds in wubu_mesh_spec_tree_init, wubu_mesh_spec_tree_add_node, wubu_mesh_spec_verify_tree, wubu_mesh_spec_accept_prob are literal constants with no WuBuConfig field, CLI parsing, or range validation.
- **Fix:** Verify all active roots in one pass, attach causal masks, and reject stale tree snapshots by epoch. Move every threshold into WuBuConfig, parse a CLI override, validate ranges, and include it in the config fingerprint.
- **Metric target:** 100% acceptance-rule parity with single-node speculative decode and >= 1.5x batch throughput; 0 hardcoded thresholds in the audited path and 100% config/CLI roundtrip pass

### GAP-0499 (P2, original wave 5)

- **File:** `src/wubu_hive_mesh.c`
- **Weakness:** Distributed rollout and self-play lack asynchronous sample queues, staleness-aware policy weighting, and deterministic worker rejoin. The wubu_mesh_elastic_aggregate, wubu_mesh_staleness_weight, wubu_mesh_byzantine_aggregate, wubu_mesh_spsc_push path emits no structured counters, so regressions in errors, cycles, or memory are invisible to scorecards.
- **Fix:** Add asynchronous rollout queues with staleness-weighted aggregation and epoch-tagged worker state. Emit per-call counters, timing, and error totals into the scorecard/history JSONL with bounded cardinality.
- **Metric target:** >= 1.8x rollout throughput with 0 stale-gradient divergence and 100% worker rejoin parity; 100% required JSON fields populated with <= 1% runtime overhead

### GAP-0500 (P2, original wave 5)

- **File:** `src/wubu_hive_mesh.c`
- **Weakness:** Distributed rollout and self-play lack asynchronous sample queues, staleness-aware policy weighting, and deterministic worker rejoin. The wubu_mesh_elastic_aggregate, wubu_mesh_staleness_weight, wubu_mesh_byzantine_aggregate, wubu_mesh_spsc_push policy and preference caches are not serialized with CRC, so resumed RL runs cannot reproduce advantages or KL terms.
- **Fix:** Add asynchronous rollout queues with staleness-weighted aggregation and epoch-tagged worker state. Serialize policy, reference-logit cache, and RNG state with CRC and replay parity.
- **Metric target:** >= 1.8x rollout throughput with 0 stale-gradient divergence and 100% worker rejoin parity; 100% resume parity and 0 stale-reference drift

### GAP-0599 (P2, original wave 5)

- **File:** `src/wubu_hive_mesh.c`
- **Weakness:** Distributed speculative tree verification validates only a single root path and has no multi-root batch or stale-version rejection. The wubu_mesh_spec_tree_init, wubu_mesh_spec_tree_add_node, wubu_mesh_spec_verify_tree, wubu_mesh_spec_accept_prob path emits no structured counters, so regressions in errors, cycles, or memory are invisible to scorecards.
- **Fix:** Verify all active roots in one pass, attach causal masks, and reject stale tree snapshots by epoch. Emit per-call counters, timing, and error totals into the scorecard/history JSONL with bounded cardinality.
- **Metric target:** 100% acceptance-rule parity with single-node speculative decode and >= 1.5x batch throughput; 100% required JSON fields populated with <= 1% runtime overhead

### GAP-0600 (P2, original wave 5)

- **File:** `src/wubu_hive_mesh.c`
- **Weakness:** Distributed speculative tree verification validates only a single root path and has no multi-root batch or stale-version rejection. State or configuration for wubu_mesh_spec_tree_init, wubu_mesh_spec_tree_add_node, wubu_mesh_spec_verify_tree, wubu_mesh_spec_accept_prob is not serialized and replay-verified, preventing reproducible resume.
- **Fix:** Verify all active roots in one pass, attach causal masks, and reject stale tree snapshots by epoch. Add a CRC-protected self-describing checkpoint section and replay identical inputs after reload.
- **Metric target:** 100% acceptance-rule parity with single-node speculative decode and >= 1.5x batch throughput; 100% bit-exact state roundtrip and 100% corrupt-CRC rejection

## Required gates (run inside this worktree)

- `make clean && make -j4 all && make -j4 fast` (0 warnings, `-Werror`)
- `make -j4 test` (100% pass)
- `make -j4 san` (ASan + UBSan + LSan, 0 leaks, 0 UB)
- `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` (100% pass)
- `python3 scripts/wubu_gap_orchestrator.py --self-test`

Commit cleanly on your branch. Do not push. Do not rewrite history.
