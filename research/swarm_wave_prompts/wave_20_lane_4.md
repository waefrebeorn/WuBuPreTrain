# WuBu Swarm Wave Lane wave_20_lane_4

Wave: `wave_20`  |  Lane: 4  |  Priority mix: {"P0": 0, "P1": 0, "P2": 10}

## File locks (exclusive, conflict-free)

You may ONLY modify these paths:

- `src/wubu_kvfs_pager.c`

Do NOT edit `Makefile`, `src/wubu_main.c`, `include/wubu_model.h`, or
`scripts/wubu_regression_eval.sh` unless that exact path is listed above.
Shared integration files are reserved for the lane that owns them in this wave;
cross-lane edits are the #1 cause of merge conflicts and are forbidden here.

## Gaps assigned to this lane

### GAP-0649 (P2, original wave 5)

- **File:** `src/wubu_kvfs_pager.c`
- **Weakness:** Ball-tree index build uses stack recursion and scans full leaf blocks, with no quantized key cache or layer-parallel build. The wubu_kvfs_pager_index_build, wubu_kvfs_pager_retrieve, pager_leaf_distance path emits no structured counters, so regressions in errors, cycles, or memory are invisible to scorecards.
- **Fix:** Add iterative build, SIMD leaf distance, a quantized landmark cache, and parallel per-layer construction. Emit per-call counters, timing, and error totals into the scorecard/history JSONL with bounded cardinality.
- **Metric target:** >= 4x build speed at 1M tokens and recall@32 >= 0.95; 100% required JSON fields populated with <= 1% runtime overhead

### GAP-0650 (P2, original wave 5)

- **File:** `src/wubu_kvfs_pager.c`
- **Weakness:** Ball-tree index build uses stack recursion and scans full leaf blocks, with no quantized key cache or layer-parallel build. State or configuration for wubu_kvfs_pager_index_build, wubu_kvfs_pager_retrieve, pager_leaf_distance is not serialized and replay-verified, preventing reproducible resume.
- **Fix:** Add iterative build, SIMD leaf distance, a quantized landmark cache, and parallel per-layer construction. Add a CRC-protected self-describing checkpoint section and replay identical inputs after reload.
- **Metric target:** >= 4x build speed at 1M tokens and recall@32 >= 0.95; 100% bit-exact state roundtrip and 100% corrupt-CRC rejection

### GAP-0659 (P2, original wave 5)

- **File:** `src/wubu_kvfs_pager.c`
- **Weakness:** Cache eviction and compaction are independent passes that can race with prefetching and leave stale residency flags. The wubu_kvfs_pager_prefetch, wubu_kvfs_pager_compact, wubu_kvfs_pager_cache_contains path emits no structured counters, so regressions in errors, cycles, or memory are invisible to scorecards.
- **Fix:** Add a single residency state machine with generation counters and atomic compaction. Emit per-call counters, timing, and error totals into the scorecard/history JSONL with bounded cardinality.
- **Metric target:** 0 stale-cache hits in 10k randomized operations and >= 20% fewer page faults; 100% required JSON fields populated with <= 1% runtime overhead

### GAP-0660 (P2, original wave 5)

- **File:** `src/wubu_kvfs_pager.c`
- **Weakness:** Cache eviction and compaction are independent passes that can race with prefetching and leave stale residency flags. State or configuration for wubu_kvfs_pager_prefetch, wubu_kvfs_pager_compact, wubu_kvfs_pager_cache_contains is not serialized and replay-verified, preventing reproducible resume.
- **Fix:** Add a single residency state machine with generation counters and atomic compaction. Add a CRC-protected self-describing checkpoint section and replay identical inputs after reload.
- **Metric target:** 0 stale-cache hits in 10k randomized operations and >= 20% fewer page faults; 100% bit-exact state roundtrip and 100% corrupt-CRC rejection

### GAP-0669 (P2, original wave 5)

- **File:** `src/wubu_kvfs_pager.c`
- **Weakness:** Tensor page quantization uses fixed levels without per-page scale metadata validation or error-budget selection. The pager_encode_tensor, pager_decode_tensor, pager_quant_levels path emits no structured counters, so regressions in errors, cycles, or memory are invisible to scorecards.
- **Fix:** Add explicit per-page scales, error-budget-driven mode choice, and decode validation. Emit per-call counters, timing, and error totals into the scorecard/history JSONL with bounded cardinality.
- **Metric target:** <= 1% reconstruction error at q8 and >= 3x storage reduction vs f32; 100% required JSON fields populated with <= 1% runtime overhead

### GAP-0670 (P2, original wave 5)

- **File:** `src/wubu_kvfs_pager.c`
- **Weakness:** Tensor page quantization uses fixed levels without per-page scale metadata validation or error-budget selection. State or configuration for pager_encode_tensor, pager_decode_tensor, pager_quant_levels is not serialized and replay-verified, preventing reproducible resume.
- **Fix:** Add explicit per-page scales, error-budget-driven mode choice, and decode validation. Add a CRC-protected self-describing checkpoint section and replay identical inputs after reload.
- **Metric target:** <= 1% reconstruction error at q8 and >= 3x storage reduction vs f32; 100% bit-exact state roundtrip and 100% corrupt-CRC rejection

### GAP-0699 (P2, original wave 5)

- **File:** `src/wubu_kvfs_pager.c`
- **Weakness:** The needle benchmark writes and queries real filesystem pages but does not report IO amplification, cache hit rate, or tail latency. The wubu_kvfs_pager_bench_needle path emits no structured counters, so regressions in errors, cycles, or memory are invisible to scorecards.
- **Fix:** Extend benchmark output with p50/p99 latency, IO bytes, hit rate, and retrieval recall. Emit per-call counters, timing, and error totals into the scorecard/history JSONL with bounded cardinality.
- **Metric target:** complete benchmark JSON with p99 <= 50 ms and hit rate >= 90%; 100% required JSON fields populated with <= 1% runtime overhead

### GAP-0700 (P2, original wave 5)

- **File:** `src/wubu_kvfs_pager.c`
- **Weakness:** The needle benchmark writes and queries real filesystem pages but does not report IO amplification, cache hit rate, or tail latency. State or configuration for wubu_kvfs_pager_bench_needle is not serialized and replay-verified, preventing reproducible resume.
- **Fix:** Extend benchmark output with p50/p99 latency, IO bytes, hit rate, and retrieval recall. Add a CRC-protected self-describing checkpoint section and replay identical inputs after reload.
- **Metric target:** complete benchmark JSON with p99 <= 50 ms and hit rate >= 90%; 100% bit-exact state roundtrip and 100% corrupt-CRC rejection

### GAP-0889 (P2, original wave 5)

- **File:** `src/wubu_kvfs_pager.c`
- **Weakness:** Stored KV pages use one global quantization mode, so high-magnitude layers dominate the error budget. The pager_encode_tensor, page quantization path path emits no structured counters, so regressions in errors, cycles, or memory are invisible to scorecards.
- **Fix:** Add per-layer and per-page mode selection and error-aware page packing. Emit per-call counters, timing, and error totals into the scorecard/history JSONL with bounded cardinality.
- **Metric target:** >= 30% storage reduction at equal retrieval recall@16; 100% required JSON fields populated with <= 1% runtime overhead

### GAP-0890 (P2, original wave 5)

- **File:** `src/wubu_kvfs_pager.c`
- **Weakness:** Stored KV pages use one global quantization mode, so high-magnitude layers dominate the error budget. State or configuration for pager_encode_tensor, page quantization path is not serialized and replay-verified, preventing reproducible resume.
- **Fix:** Add per-layer and per-page mode selection and error-aware page packing. Add a CRC-protected self-describing checkpoint section and replay identical inputs after reload.
- **Metric target:** >= 30% storage reduction at equal retrieval recall@16; 100% bit-exact state roundtrip and 100% corrupt-CRC rejection

## Required gates (run inside this worktree)

- `make clean && make -j4 all && make -j4 fast` (0 warnings, `-Werror`)
- `make -j4 test` (100% pass)
- `make -j4 san` (ASan + UBSan + LSan, 0 leaks, 0 UB)
- `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` (100% pass)
- `python3 scripts/wubu_gap_orchestrator.py --self-test`

Commit cleanly on your branch. Do not push. Do not rewrite history.
