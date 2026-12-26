# WuBu Swarm Wave Lane wave_03_lane_2

Wave: `wave_03`  |  Lane: 2  |  Priority mix: {"P0": 10, "P1": 0, "P2": 0}

## File locks (exclusive, conflict-free)

You may ONLY modify these paths:

- `src/wubu_kvfs_pager.c`

Do NOT edit `Makefile`, `src/wubu_main.c`, `include/wubu_model.h`, or
`scripts/wubu_regression_eval.sh` unless that exact path is listed above.
Shared integration files are reserved for the lane that owns them in this wave;
cross-lane edits are the #1 cause of merge conflicts and are forbidden here.

## Gaps assigned to this lane

### GAP-0691 (P0, original wave 1)

- **File:** `src/wubu_kvfs_pager.c`
- **Weakness:** The needle benchmark writes and queries real filesystem pages but does not report IO amplification, cache hit rate, or tail latency. Boundary coverage for wubu_kvfs_pager_bench_needle is missing for empty, singleton, unaligned, non-multiple-width, and capacity-limit inputs.
- **Fix:** Extend benchmark output with p50/p99 latency, IO bytes, hit rate, and retrieval recall. Add explicit boundary cases and scalar fallbacks for each edge shape, returning deterministic error codes.
- **Metric target:** complete benchmark JSON with p99 <= 50 ms and hit rate >= 90%; all 1,000 boundary and fuzz lengths handled with 0 memory faults and 100% pass

### GAP-0692 (P0, original wave 1)

- **File:** `src/wubu_kvfs_pager.c`
- **Weakness:** The needle benchmark writes and queries real filesystem pages but does not report IO amplification, cache hit rate, or tail latency. No finite-value, norm, or epsilon guard exists around wubu_kvfs_pager_bench_needle at curvature and scale extremes, so NaN/Inf can propagate silently.
- **Fix:** Extend benchmark output with p50/p99 latency, IO bytes, hit rate, and retrieval recall. Add finite checks, config-derived norm clamps, epsilon floors, and early structured errors.
- **Metric target:** complete benchmark JSON with p99 <= 50 ms and hit rate >= 90%; 0 NaN/Inf over 10,000 randomized extreme-scale inputs and max_bn2 <= 0.999

### GAP-0881 (P0, original wave 1)

- **File:** `src/wubu_kvfs_pager.c`
- **Weakness:** Stored KV pages use one global quantization mode, so high-magnitude layers dominate the error budget. Boundary coverage for pager_encode_tensor, page quantization path is missing for empty, singleton, unaligned, non-multiple-width, and capacity-limit inputs.
- **Fix:** Add per-layer and per-page mode selection and error-aware page packing. Add explicit boundary cases and scalar fallbacks for each edge shape, returning deterministic error codes.
- **Metric target:** >= 30% storage reduction at equal retrieval recall@16; all 1,000 boundary and fuzz lengths handled with 0 memory faults and 100% pass

### GAP-0882 (P0, original wave 1)

- **File:** `src/wubu_kvfs_pager.c`
- **Weakness:** Stored KV pages use one global quantization mode, so high-magnitude layers dominate the error budget. No finite-value, norm, or epsilon guard exists around pager_encode_tensor, page quantization path at curvature and scale extremes, so NaN/Inf can propagate silently.
- **Fix:** Add per-layer and per-page mode selection and error-aware page packing. Add finite checks, config-derived norm clamps, epsilon floors, and early structured errors.
- **Metric target:** >= 30% storage reduction at equal retrieval recall@16; 0 NaN/Inf over 10,000 randomized extreme-scale inputs and max_bn2 <= 0.999

### GAP-0623 (P0, original wave 2)

- **File:** `src/wubu_kvfs_pager.c`
- **Weakness:** Pager recovery replays whole journal records without parallel layer recovery or partial-write checksum verification. There is no independent differential or brute-force oracle for wubu_kvfs_pager_open, wubu_kvfs_pager_scan, wubu_kvfs_pager_recover, so silent drift from the reference math is undetected.
- **Fix:** Add per-record CRC verification, parallel layer recovery, and explicit corrupt-record quarantine. Add finite-difference or brute-force reference tests for wubu_kvfs_pager_open, wubu_kvfs_pager_scan, wubu_kvfs_pager_recover over multiple seeds with tolerance assertions.
- **Metric target:** 100% recovery of committed pages and <= 2 s p99 recovery for 1M tokens; max relative error <= 1e-4 for numeric paths and exact match 100% for discrete paths

### GAP-0624 (P0, original wave 2)

- **File:** `src/wubu_kvfs_pager.c`
- **Weakness:** Pager recovery replays whole journal records without parallel layer recovery or partial-write checksum verification. No deterministic malformed-input fuzz or regression fixture is wired into the gate for wubu_kvfs_pager_open, wubu_kvfs_pager_scan, wubu_kvfs_pager_recover.
- **Fix:** Add per-record CRC verification, parallel layer recovery, and explicit corrupt-record quarantine. Add a deterministic fuzz corpus and fast regression fixture for wubu_kvfs_pager_open, wubu_kvfs_pager_scan, wubu_kvfs_pager_recover to scripts/wubu_regression_eval.sh.
- **Metric target:** 100% recovery of committed pages and <= 2 s p99 recovery for 1M tokens; fuzz and regression gate 100% pass in <= 2 s per suite with 0 leaks or sanitizer findings

### GAP-0633 (P0, original wave 2)

- **File:** `src/wubu_kvfs_pager.c`
- **Weakness:** Pager writes pages synchronously and leaves a checksum placeholder in the record path, so commit verification is incomplete. There is no independent differential or brute-force oracle for wubu_kvfs_pager_append_tokens, pager_write_page, journal path, so silent drift from the reference math is undetected.
- **Fix:** Fill the CRC before commit, batch page writes, and double-buffer page slots. Add finite-difference or brute-force reference tests for wubu_kvfs_pager_append_tokens, pager_write_page, journal path over multiple seeds with tolerance assertions.
- **Metric target:** 0 CRC placeholder records and >= 2x append throughput; max relative error <= 1e-4 for numeric paths and exact match 100% for discrete paths

### GAP-0634 (P0, original wave 2)

- **File:** `src/wubu_kvfs_pager.c`
- **Weakness:** Pager writes pages synchronously and leaves a checksum placeholder in the record path, so commit verification is incomplete. No deterministic malformed-input fuzz or regression fixture is wired into the gate for wubu_kvfs_pager_append_tokens, pager_write_page, journal path.
- **Fix:** Fill the CRC before commit, batch page writes, and double-buffer page slots. Add a deterministic fuzz corpus and fast regression fixture for wubu_kvfs_pager_append_tokens, pager_write_page, journal path to scripts/wubu_regression_eval.sh.
- **Metric target:** 0 CRC placeholder records and >= 2x append throughput; fuzz and regression gate 100% pass in <= 2 s per suite with 0 leaks or sanitizer findings

### GAP-0643 (P0, original wave 2)

- **File:** `src/wubu_kvfs_pager.c`
- **Weakness:** Ball-tree index build uses stack recursion and scans full leaf blocks, with no quantized key cache or layer-parallel build. There is no independent differential or brute-force oracle for wubu_kvfs_pager_index_build, wubu_kvfs_pager_retrieve, pager_leaf_distance, so silent drift from the reference math is undetected.
- **Fix:** Add iterative build, SIMD leaf distance, a quantized landmark cache, and parallel per-layer construction. Add finite-difference or brute-force reference tests for wubu_kvfs_pager_index_build, wubu_kvfs_pager_retrieve, pager_leaf_distance over multiple seeds with tolerance assertions.
- **Metric target:** >= 4x build speed at 1M tokens and recall@32 >= 0.95; max relative error <= 1e-4 for numeric paths and exact match 100% for discrete paths

### GAP-0644 (P0, original wave 2)

- **File:** `src/wubu_kvfs_pager.c`
- **Weakness:** Ball-tree index build uses stack recursion and scans full leaf blocks, with no quantized key cache or layer-parallel build. No deterministic malformed-input fuzz or regression fixture is wired into the gate for wubu_kvfs_pager_index_build, wubu_kvfs_pager_retrieve, pager_leaf_distance.
- **Fix:** Add iterative build, SIMD leaf distance, a quantized landmark cache, and parallel per-layer construction. Add a deterministic fuzz corpus and fast regression fixture for wubu_kvfs_pager_index_build, wubu_kvfs_pager_retrieve, pager_leaf_distance to scripts/wubu_regression_eval.sh.
- **Metric target:** >= 4x build speed at 1M tokens and recall@32 >= 0.95; fuzz and regression gate 100% pass in <= 2 s per suite with 0 leaks or sanitizer findings

## Required gates (run inside this worktree)

- `make clean && make -j4 all && make -j4 fast` (0 warnings, `-Werror`)
- `make -j4 test` (100% pass)
- `make -j4 san` (ASan + UBSan + LSan, 0 leaks, 0 UB)
- `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` (100% pass)
- `python3 scripts/wubu_gap_orchestrator.py --self-test`

Commit cleanly on your branch. Do not push. Do not rewrite history.
