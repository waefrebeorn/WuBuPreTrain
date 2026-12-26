# WuBu Swarm Wave Lane wave_18_lane_1

Wave: `wave_18`  |  Lane: 1  |  Priority mix: {"P0": 0, "P1": 4, "P2": 6}

## File locks (exclusive, conflict-free)

You may ONLY modify these paths:

- `src/wubu_kvfs.c`

Do NOT edit `Makefile`, `src/wubu_main.c`, `include/wubu_model.h`, or
`scripts/wubu_regression_eval.sh` unless that exact path is listed above.
Shared integration files are reserved for the lane that owns them in this wave;
cross-lane edits are the #1 cause of merge conflicts and are forbidden here.

## Gaps assigned to this lane

### GAP-0617 (P1, original wave 4)

- **File:** `src/wubu_kvfs.c`
- **Weakness:** Top-k page retrieval scans every page with a scalar Poincare distance and has no ANN index or asynchronous layer I/O. Only an f32 path exists for wubu_kvfs_retrieve_topk_pages, wubu_kvfs_poincare_dist, wubu_kvfs_stats; there is no error-bounded fp16/int8/ternary or compact-encoding variant for edge deployment.
- **Fix:** Add a hierarchical ball index, vectorized distance, and asynchronous prefetch of candidate pages. Add quantized or compact variants with per-row scales and measure error against the f32 or canonical oracle.
- **Metric target:** >= 5x retrieval speed at 100k pages with recall@16 >= 0.95; <= 2% relative error, 100% bit-exact roundtrip, and >= 1.5x throughput at reduced bytes

### GAP-0618 (P1, original wave 4)

- **File:** `src/wubu_kvfs.c`
- **Weakness:** Top-k page retrieval scans every page with a scalar Poincare distance and has no ANN index or asynchronous layer I/O. Thresholds in wubu_kvfs_retrieve_topk_pages, wubu_kvfs_poincare_dist, wubu_kvfs_stats are literal constants with no WuBuConfig field, CLI parsing, or range validation.
- **Fix:** Add a hierarchical ball index, vectorized distance, and asynchronous prefetch of candidate pages. Move every threshold into WuBuConfig, parse a CLI override, validate ranges, and include it in the config fingerprint.
- **Metric target:** >= 5x retrieval speed at 100k pages with recall@16 >= 0.95; 0 hardcoded thresholds in the audited path and 100% config/CLI roundtrip pass

### GAP-0687 (P1, original wave 4)

- **File:** `src/wubu_kvfs.c`
- **Weakness:** Episodic state update helpers are exposed separately with no unified episodic memory policy, decay schedule, or consolidation trigger. Only an f32 path exists for wubu_three_timescale_state_update, wubu_hyp_state_renorm, wubu_delta_error_correct_head, wubu_adaptive_curv_floor_from_state; there is no error-bounded fp16/int8/ternary or compact-encoding variant for edge deployment.
- **Fix:** Add an episodic memory controller with three-timescale consolidation, norm renormalization, and recall telemetry. Add quantized or compact variants with per-row scales and measure error against the f32 or canonical oracle.
- **Metric target:** NIAH accuracy >= 90% at 128k and 0 state-norm overflow over 10M tokens; <= 2% relative error, 100% bit-exact roundtrip, and >= 1.5x throughput at reduced bytes

### GAP-0688 (P1, original wave 4)

- **File:** `src/wubu_kvfs.c`
- **Weakness:** Episodic state update helpers are exposed separately with no unified episodic memory policy, decay schedule, or consolidation trigger. Thresholds in wubu_three_timescale_state_update, wubu_hyp_state_renorm, wubu_delta_error_correct_head, wubu_adaptive_curv_floor_from_state are literal constants with no WuBuConfig field, CLI parsing, or range validation.
- **Fix:** Add an episodic memory controller with three-timescale consolidation, norm renormalization, and recall telemetry. Move every threshold into WuBuConfig, parse a CLI override, validate ranges, and include it in the config fingerprint.
- **Metric target:** NIAH accuracy >= 90% at 128k and 0 state-norm overflow over 10M tokens; 0 hardcoded thresholds in the audited path and 100% config/CLI roundtrip pass

### GAP-0609 (P2, original wave 5)

- **File:** `src/wubu_kvfs.c`
- **Weakness:** KVFS page flushes are not crash-consistent across process kill, and token append does not batch fsync or record commit boundaries. The wubu_kvfs_open, wubu_kvfs_append_token, wubu_kvfs_read_page, wubu_kvfs_flush path emits no structured counters, so regressions in errors, cycles, or memory are invisible to scorecards.
- **Fix:** Add write-ahead journaling, commit markers, per-page CRC, and batched fsync. Emit per-call counters, timing, and error totals into the scorecard/history JSONL with bounded cardinality.
- **Metric target:** 0 lost committed tokens across 100 forced crashes and <= 10 ms flush latency; 100% required JSON fields populated with <= 1% runtime overhead

### GAP-0610 (P2, original wave 5)

- **File:** `src/wubu_kvfs.c`
- **Weakness:** KVFS page flushes are not crash-consistent across process kill, and token append does not batch fsync or record commit boundaries. State or configuration for wubu_kvfs_open, wubu_kvfs_append_token, wubu_kvfs_read_page, wubu_kvfs_flush is not serialized and replay-verified, preventing reproducible resume.
- **Fix:** Add write-ahead journaling, commit markers, per-page CRC, and batched fsync. Add a CRC-protected self-describing checkpoint section and replay identical inputs after reload.
- **Metric target:** 0 lost committed tokens across 100 forced crashes and <= 10 ms flush latency; 100% bit-exact state roundtrip and 100% corrupt-CRC rejection

### GAP-0619 (P2, original wave 5)

- **File:** `src/wubu_kvfs.c`
- **Weakness:** Top-k page retrieval scans every page with a scalar Poincare distance and has no ANN index or asynchronous layer I/O. The wubu_kvfs_retrieve_topk_pages, wubu_kvfs_poincare_dist, wubu_kvfs_stats path emits no structured counters, so regressions in errors, cycles, or memory are invisible to scorecards.
- **Fix:** Add a hierarchical ball index, vectorized distance, and asynchronous prefetch of candidate pages. Emit per-call counters, timing, and error totals into the scorecard/history JSONL with bounded cardinality.
- **Metric target:** >= 5x retrieval speed at 100k pages with recall@16 >= 0.95; 100% required JSON fields populated with <= 1% runtime overhead

### GAP-0620 (P2, original wave 5)

- **File:** `src/wubu_kvfs.c`
- **Weakness:** Top-k page retrieval scans every page with a scalar Poincare distance and has no ANN index or asynchronous layer I/O. State or configuration for wubu_kvfs_retrieve_topk_pages, wubu_kvfs_poincare_dist, wubu_kvfs_stats is not serialized and replay-verified, preventing reproducible resume.
- **Fix:** Add a hierarchical ball index, vectorized distance, and asynchronous prefetch of candidate pages. Add a CRC-protected self-describing checkpoint section and replay identical inputs after reload.
- **Metric target:** >= 5x retrieval speed at 100k pages with recall@16 >= 0.95; 100% bit-exact state roundtrip and 100% corrupt-CRC rejection

### GAP-0689 (P2, original wave 5)

- **File:** `src/wubu_kvfs.c`
- **Weakness:** Episodic state update helpers are exposed separately with no unified episodic memory policy, decay schedule, or consolidation trigger. The wubu_three_timescale_state_update, wubu_hyp_state_renorm, wubu_delta_error_correct_head, wubu_adaptive_curv_floor_from_state path emits no structured counters, so regressions in errors, cycles, or memory are invisible to scorecards.
- **Fix:** Add an episodic memory controller with three-timescale consolidation, norm renormalization, and recall telemetry. Emit per-call counters, timing, and error totals into the scorecard/history JSONL with bounded cardinality.
- **Metric target:** NIAH accuracy >= 90% at 128k and 0 state-norm overflow over 10M tokens; 100% required JSON fields populated with <= 1% runtime overhead

### GAP-0690 (P2, original wave 5)

- **File:** `src/wubu_kvfs.c`
- **Weakness:** Episodic state update helpers are exposed separately with no unified episodic memory policy, decay schedule, or consolidation trigger. State or configuration for wubu_three_timescale_state_update, wubu_hyp_state_renorm, wubu_delta_error_correct_head, wubu_adaptive_curv_floor_from_state is not serialized and replay-verified, preventing reproducible resume.
- **Fix:** Add an episodic memory controller with three-timescale consolidation, norm renormalization, and recall telemetry. Add a CRC-protected self-describing checkpoint section and replay identical inputs after reload.
- **Metric target:** NIAH accuracy >= 90% at 128k and 0 state-norm overflow over 10M tokens; 100% bit-exact state roundtrip and 100% corrupt-CRC rejection

## Required gates (run inside this worktree)

- `make clean && make -j4 all && make -j4 fast` (0 warnings, `-Werror`)
- `make -j4 test` (100% pass)
- `make -j4 san` (ASan + UBSan + LSan, 0 leaks, 0 UB)
- `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` (100% pass)
- `python3 scripts/wubu_gap_orchestrator.py --self-test`

Commit cleanly on your branch. Do not push. Do not rewrite history.
