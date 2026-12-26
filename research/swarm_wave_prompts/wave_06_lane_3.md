# WuBu Swarm Wave Lane wave_06_lane_3

Wave: `wave_06`  |  Lane: 3  |  Priority mix: {"P0": 10, "P1": 0, "P2": 0}

## File locks (exclusive, conflict-free)

You may ONLY modify these paths:

- `src/wubu_kvfs.c`

Do NOT edit `Makefile`, `src/wubu_main.c`, `include/wubu_model.h`, or
`scripts/wubu_regression_eval.sh` unless that exact path is listed above.
Shared integration files are reserved for the lane that owns them in this wave;
cross-lane edits are the #1 cause of merge conflicts and are forbidden here.

## Gaps assigned to this lane

### GAP-0601 (P0, original wave 1)

- **File:** `src/wubu_kvfs.c`
- **Weakness:** KVFS page flushes are not crash-consistent across process kill, and token append does not batch fsync or record commit boundaries. Boundary coverage for wubu_kvfs_open, wubu_kvfs_append_token, wubu_kvfs_read_page, wubu_kvfs_flush is missing for empty, singleton, unaligned, non-multiple-width, and capacity-limit inputs.
- **Fix:** Add write-ahead journaling, commit markers, per-page CRC, and batched fsync. Add explicit boundary cases and scalar fallbacks for each edge shape, returning deterministic error codes.
- **Metric target:** 0 lost committed tokens across 100 forced crashes and <= 10 ms flush latency; all 1,000 boundary and fuzz lengths handled with 0 memory faults and 100% pass

### GAP-0602 (P0, original wave 1)

- **File:** `src/wubu_kvfs.c`
- **Weakness:** KVFS page flushes are not crash-consistent across process kill, and token append does not batch fsync or record commit boundaries. No finite-value, norm, or epsilon guard exists around wubu_kvfs_open, wubu_kvfs_append_token, wubu_kvfs_read_page, wubu_kvfs_flush at curvature and scale extremes, so NaN/Inf can propagate silently.
- **Fix:** Add write-ahead journaling, commit markers, per-page CRC, and batched fsync. Add finite checks, config-derived norm clamps, epsilon floors, and early structured errors.
- **Metric target:** 0 lost committed tokens across 100 forced crashes and <= 10 ms flush latency; 0 NaN/Inf over 10,000 randomized extreme-scale inputs and max_bn2 <= 0.999

### GAP-0611 (P0, original wave 1)

- **File:** `src/wubu_kvfs.c`
- **Weakness:** Top-k page retrieval scans every page with a scalar Poincare distance and has no ANN index or asynchronous layer I/O. Boundary coverage for wubu_kvfs_retrieve_topk_pages, wubu_kvfs_poincare_dist, wubu_kvfs_stats is missing for empty, singleton, unaligned, non-multiple-width, and capacity-limit inputs.
- **Fix:** Add a hierarchical ball index, vectorized distance, and asynchronous prefetch of candidate pages. Add explicit boundary cases and scalar fallbacks for each edge shape, returning deterministic error codes.
- **Metric target:** >= 5x retrieval speed at 100k pages with recall@16 >= 0.95; all 1,000 boundary and fuzz lengths handled with 0 memory faults and 100% pass

### GAP-0612 (P0, original wave 1)

- **File:** `src/wubu_kvfs.c`
- **Weakness:** Top-k page retrieval scans every page with a scalar Poincare distance and has no ANN index or asynchronous layer I/O. No finite-value, norm, or epsilon guard exists around wubu_kvfs_retrieve_topk_pages, wubu_kvfs_poincare_dist, wubu_kvfs_stats at curvature and scale extremes, so NaN/Inf can propagate silently.
- **Fix:** Add a hierarchical ball index, vectorized distance, and asynchronous prefetch of candidate pages. Add finite checks, config-derived norm clamps, epsilon floors, and early structured errors.
- **Metric target:** >= 5x retrieval speed at 100k pages with recall@16 >= 0.95; 0 NaN/Inf over 10,000 randomized extreme-scale inputs and max_bn2 <= 0.999

### GAP-0681 (P0, original wave 1)

- **File:** `src/wubu_kvfs.c`
- **Weakness:** Episodic state update helpers are exposed separately with no unified episodic memory policy, decay schedule, or consolidation trigger. Boundary coverage for wubu_three_timescale_state_update, wubu_hyp_state_renorm, wubu_delta_error_correct_head, wubu_adaptive_curv_floor_from_state is missing for empty, singleton, unaligned, non-multiple-width, and capacity-limit inputs.
- **Fix:** Add an episodic memory controller with three-timescale consolidation, norm renormalization, and recall telemetry. Add explicit boundary cases and scalar fallbacks for each edge shape, returning deterministic error codes.
- **Metric target:** NIAH accuracy >= 90% at 128k and 0 state-norm overflow over 10M tokens; all 1,000 boundary and fuzz lengths handled with 0 memory faults and 100% pass

### GAP-0682 (P0, original wave 1)

- **File:** `src/wubu_kvfs.c`
- **Weakness:** Episodic state update helpers are exposed separately with no unified episodic memory policy, decay schedule, or consolidation trigger. No finite-value, norm, or epsilon guard exists around wubu_three_timescale_state_update, wubu_hyp_state_renorm, wubu_delta_error_correct_head, wubu_adaptive_curv_floor_from_state at curvature and scale extremes, so NaN/Inf can propagate silently.
- **Fix:** Add an episodic memory controller with three-timescale consolidation, norm renormalization, and recall telemetry. Add finite checks, config-derived norm clamps, epsilon floors, and early structured errors.
- **Metric target:** NIAH accuracy >= 90% at 128k and 0 state-norm overflow over 10M tokens; 0 NaN/Inf over 10,000 randomized extreme-scale inputs and max_bn2 <= 0.999

### GAP-0603 (P0, original wave 2)

- **File:** `src/wubu_kvfs.c`
- **Weakness:** KVFS page flushes are not crash-consistent across process kill, and token append does not batch fsync or record commit boundaries. There is no independent differential or brute-force oracle for wubu_kvfs_open, wubu_kvfs_append_token, wubu_kvfs_read_page, wubu_kvfs_flush, so silent drift from the reference math is undetected.
- **Fix:** Add write-ahead journaling, commit markers, per-page CRC, and batched fsync. Add finite-difference or brute-force reference tests for wubu_kvfs_open, wubu_kvfs_append_token, wubu_kvfs_read_page, wubu_kvfs_flush over multiple seeds with tolerance assertions.
- **Metric target:** 0 lost committed tokens across 100 forced crashes and <= 10 ms flush latency; max relative error <= 1e-4 for numeric paths and exact match 100% for discrete paths

### GAP-0604 (P0, original wave 2)

- **File:** `src/wubu_kvfs.c`
- **Weakness:** KVFS page flushes are not crash-consistent across process kill, and token append does not batch fsync or record commit boundaries. No deterministic malformed-input fuzz or regression fixture is wired into the gate for wubu_kvfs_open, wubu_kvfs_append_token, wubu_kvfs_read_page, wubu_kvfs_flush.
- **Fix:** Add write-ahead journaling, commit markers, per-page CRC, and batched fsync. Add a deterministic fuzz corpus and fast regression fixture for wubu_kvfs_open, wubu_kvfs_append_token, wubu_kvfs_read_page, wubu_kvfs_flush to scripts/wubu_regression_eval.sh.
- **Metric target:** 0 lost committed tokens across 100 forced crashes and <= 10 ms flush latency; fuzz and regression gate 100% pass in <= 2 s per suite with 0 leaks or sanitizer findings

### GAP-0613 (P0, original wave 2)

- **File:** `src/wubu_kvfs.c`
- **Weakness:** Top-k page retrieval scans every page with a scalar Poincare distance and has no ANN index or asynchronous layer I/O. There is no independent differential or brute-force oracle for wubu_kvfs_retrieve_topk_pages, wubu_kvfs_poincare_dist, wubu_kvfs_stats, so silent drift from the reference math is undetected.
- **Fix:** Add a hierarchical ball index, vectorized distance, and asynchronous prefetch of candidate pages. Add finite-difference or brute-force reference tests for wubu_kvfs_retrieve_topk_pages, wubu_kvfs_poincare_dist, wubu_kvfs_stats over multiple seeds with tolerance assertions.
- **Metric target:** >= 5x retrieval speed at 100k pages with recall@16 >= 0.95; max relative error <= 1e-4 for numeric paths and exact match 100% for discrete paths

### GAP-0614 (P0, original wave 2)

- **File:** `src/wubu_kvfs.c`
- **Weakness:** Top-k page retrieval scans every page with a scalar Poincare distance and has no ANN index or asynchronous layer I/O. No deterministic malformed-input fuzz or regression fixture is wired into the gate for wubu_kvfs_retrieve_topk_pages, wubu_kvfs_poincare_dist, wubu_kvfs_stats.
- **Fix:** Add a hierarchical ball index, vectorized distance, and asynchronous prefetch of candidate pages. Add a deterministic fuzz corpus and fast regression fixture for wubu_kvfs_retrieve_topk_pages, wubu_kvfs_poincare_dist, wubu_kvfs_stats to scripts/wubu_regression_eval.sh.
- **Metric target:** >= 5x retrieval speed at 100k pages with recall@16 >= 0.95; fuzz and regression gate 100% pass in <= 2 s per suite with 0 leaks or sanitizer findings

## Required gates (run inside this worktree)

- `make clean && make -j4 all && make -j4 fast` (0 warnings, `-Werror`)
- `make -j4 test` (100% pass)
- `make -j4 san` (ASan + UBSan + LSan, 0 leaks, 0 UB)
- `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` (100% pass)
- `python3 scripts/wubu_gap_orchestrator.py --self-test`

Commit cleanly on your branch. Do not push. Do not rewrite history.
