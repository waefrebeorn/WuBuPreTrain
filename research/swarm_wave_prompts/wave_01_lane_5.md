# WuBu Swarm Wave Lane wave_01_lane_5

Wave: `wave_01`  |  Lane: 5  |  Priority mix: {"P0": 10, "P1": 0, "P2": 0}

## File locks (exclusive, conflict-free)

You may ONLY modify these paths:

- `src/wubu_kvfs_pager.c`

Do NOT edit `Makefile`, `src/wubu_main.c`, `include/wubu_model.h`, or
`scripts/wubu_regression_eval.sh` unless that exact path is listed above.
Shared integration files are reserved for the lane that owns them in this wave;
cross-lane edits are the #1 cause of merge conflicts and are forbidden here.

## Gaps assigned to this lane

### GAP-0621 (P0, original wave 1)

- **File:** `src/wubu_kvfs_pager.c`
- **Weakness:** Pager recovery replays whole journal records without parallel layer recovery or partial-write checksum verification. Boundary coverage for wubu_kvfs_pager_open, wubu_kvfs_pager_scan, wubu_kvfs_pager_recover is missing for empty, singleton, unaligned, non-multiple-width, and capacity-limit inputs.
- **Fix:** Add per-record CRC verification, parallel layer recovery, and explicit corrupt-record quarantine. Add explicit boundary cases and scalar fallbacks for each edge shape, returning deterministic error codes.
- **Metric target:** 100% recovery of committed pages and <= 2 s p99 recovery for 1M tokens; all 1,000 boundary and fuzz lengths handled with 0 memory faults and 100% pass

### GAP-0622 (P0, original wave 1)

- **File:** `src/wubu_kvfs_pager.c`
- **Weakness:** Pager recovery replays whole journal records without parallel layer recovery or partial-write checksum verification. No finite-value, norm, or epsilon guard exists around wubu_kvfs_pager_open, wubu_kvfs_pager_scan, wubu_kvfs_pager_recover at curvature and scale extremes, so NaN/Inf can propagate silently.
- **Fix:** Add per-record CRC verification, parallel layer recovery, and explicit corrupt-record quarantine. Add finite checks, config-derived norm clamps, epsilon floors, and early structured errors.
- **Metric target:** 100% recovery of committed pages and <= 2 s p99 recovery for 1M tokens; 0 NaN/Inf over 10,000 randomized extreme-scale inputs and max_bn2 <= 0.999

### GAP-0631 (P0, original wave 1)

- **File:** `src/wubu_kvfs_pager.c`
- **Weakness:** Pager writes pages synchronously and leaves a checksum placeholder in the record path, so commit verification is incomplete. Boundary coverage for wubu_kvfs_pager_append_tokens, pager_write_page, journal path is missing for empty, singleton, unaligned, non-multiple-width, and capacity-limit inputs.
- **Fix:** Fill the CRC before commit, batch page writes, and double-buffer page slots. Add explicit boundary cases and scalar fallbacks for each edge shape, returning deterministic error codes.
- **Metric target:** 0 CRC placeholder records and >= 2x append throughput; all 1,000 boundary and fuzz lengths handled with 0 memory faults and 100% pass

### GAP-0632 (P0, original wave 1)

- **File:** `src/wubu_kvfs_pager.c`
- **Weakness:** Pager writes pages synchronously and leaves a checksum placeholder in the record path, so commit verification is incomplete. No finite-value, norm, or epsilon guard exists around wubu_kvfs_pager_append_tokens, pager_write_page, journal path at curvature and scale extremes, so NaN/Inf can propagate silently.
- **Fix:** Fill the CRC before commit, batch page writes, and double-buffer page slots. Add finite checks, config-derived norm clamps, epsilon floors, and early structured errors.
- **Metric target:** 0 CRC placeholder records and >= 2x append throughput; 0 NaN/Inf over 10,000 randomized extreme-scale inputs and max_bn2 <= 0.999

### GAP-0641 (P0, original wave 1)

- **File:** `src/wubu_kvfs_pager.c`
- **Weakness:** Ball-tree index build uses stack recursion and scans full leaf blocks, with no quantized key cache or layer-parallel build. Boundary coverage for wubu_kvfs_pager_index_build, wubu_kvfs_pager_retrieve, pager_leaf_distance is missing for empty, singleton, unaligned, non-multiple-width, and capacity-limit inputs.
- **Fix:** Add iterative build, SIMD leaf distance, a quantized landmark cache, and parallel per-layer construction. Add explicit boundary cases and scalar fallbacks for each edge shape, returning deterministic error codes.
- **Metric target:** >= 4x build speed at 1M tokens and recall@32 >= 0.95; all 1,000 boundary and fuzz lengths handled with 0 memory faults and 100% pass

### GAP-0642 (P0, original wave 1)

- **File:** `src/wubu_kvfs_pager.c`
- **Weakness:** Ball-tree index build uses stack recursion and scans full leaf blocks, with no quantized key cache or layer-parallel build. No finite-value, norm, or epsilon guard exists around wubu_kvfs_pager_index_build, wubu_kvfs_pager_retrieve, pager_leaf_distance at curvature and scale extremes, so NaN/Inf can propagate silently.
- **Fix:** Add iterative build, SIMD leaf distance, a quantized landmark cache, and parallel per-layer construction. Add finite checks, config-derived norm clamps, epsilon floors, and early structured errors.
- **Metric target:** >= 4x build speed at 1M tokens and recall@32 >= 0.95; 0 NaN/Inf over 10,000 randomized extreme-scale inputs and max_bn2 <= 0.999

### GAP-0651 (P0, original wave 1)

- **File:** `src/wubu_kvfs_pager.c`
- **Weakness:** Cache eviction and compaction are independent passes that can race with prefetching and leave stale residency flags. Boundary coverage for wubu_kvfs_pager_prefetch, wubu_kvfs_pager_compact, wubu_kvfs_pager_cache_contains is missing for empty, singleton, unaligned, non-multiple-width, and capacity-limit inputs.
- **Fix:** Add a single residency state machine with generation counters and atomic compaction. Add explicit boundary cases and scalar fallbacks for each edge shape, returning deterministic error codes.
- **Metric target:** 0 stale-cache hits in 10k randomized operations and >= 20% fewer page faults; all 1,000 boundary and fuzz lengths handled with 0 memory faults and 100% pass

### GAP-0652 (P0, original wave 1)

- **File:** `src/wubu_kvfs_pager.c`
- **Weakness:** Cache eviction and compaction are independent passes that can race with prefetching and leave stale residency flags. No finite-value, norm, or epsilon guard exists around wubu_kvfs_pager_prefetch, wubu_kvfs_pager_compact, wubu_kvfs_pager_cache_contains at curvature and scale extremes, so NaN/Inf can propagate silently.
- **Fix:** Add a single residency state machine with generation counters and atomic compaction. Add finite checks, config-derived norm clamps, epsilon floors, and early structured errors.
- **Metric target:** 0 stale-cache hits in 10k randomized operations and >= 20% fewer page faults; 0 NaN/Inf over 10,000 randomized extreme-scale inputs and max_bn2 <= 0.999

### GAP-0661 (P0, original wave 1)

- **File:** `src/wubu_kvfs_pager.c`
- **Weakness:** Tensor page quantization uses fixed levels without per-page scale metadata validation or error-budget selection. Boundary coverage for pager_encode_tensor, pager_decode_tensor, pager_quant_levels is missing for empty, singleton, unaligned, non-multiple-width, and capacity-limit inputs.
- **Fix:** Add explicit per-page scales, error-budget-driven mode choice, and decode validation. Add explicit boundary cases and scalar fallbacks for each edge shape, returning deterministic error codes.
- **Metric target:** <= 1% reconstruction error at q8 and >= 3x storage reduction vs f32; all 1,000 boundary and fuzz lengths handled with 0 memory faults and 100% pass

### GAP-0662 (P0, original wave 1)

- **File:** `src/wubu_kvfs_pager.c`
- **Weakness:** Tensor page quantization uses fixed levels without per-page scale metadata validation or error-budget selection. No finite-value, norm, or epsilon guard exists around pager_encode_tensor, pager_decode_tensor, pager_quant_levels at curvature and scale extremes, so NaN/Inf can propagate silently.
- **Fix:** Add explicit per-page scales, error-budget-driven mode choice, and decode validation. Add finite checks, config-derived norm clamps, epsilon floors, and early structured errors.
- **Metric target:** <= 1% reconstruction error at q8 and >= 3x storage reduction vs f32; 0 NaN/Inf over 10,000 randomized extreme-scale inputs and max_bn2 <= 0.999

## Required gates (run inside this worktree)

- `make clean && make -j4 all && make -j4 fast` (0 warnings, `-Werror`)
- `make -j4 test` (100% pass)
- `make -j4 san` (ASan + UBSan + LSan, 0 leaks, 0 UB)
- `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` (100% pass)
- `python3 scripts/wubu_gap_orchestrator.py --self-test`

Commit cleanly on your branch. Do not push. Do not rewrite history.
