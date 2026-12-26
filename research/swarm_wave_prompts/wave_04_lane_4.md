# WuBu Swarm Wave Lane wave_04_lane_4

Wave: `wave_04`  |  Lane: 4  |  Priority mix: {"P0": 8, "P1": 2, "P2": 0}

## File locks (exclusive, conflict-free)

You may ONLY modify these paths:

- `src/wubu_kvfs_pager.c`

Do NOT edit `Makefile`, `src/wubu_main.c`, `include/wubu_model.h`, or
`scripts/wubu_regression_eval.sh` unless that exact path is listed above.
Shared integration files are reserved for the lane that owns them in this wave;
cross-lane edits are the #1 cause of merge conflicts and are forbidden here.

## Gaps assigned to this lane

### GAP-0653 (P0, original wave 2)

- **File:** `src/wubu_kvfs_pager.c`
- **Weakness:** Cache eviction and compaction are independent passes that can race with prefetching and leave stale residency flags. There is no independent differential or brute-force oracle for wubu_kvfs_pager_prefetch, wubu_kvfs_pager_compact, wubu_kvfs_pager_cache_contains, so silent drift from the reference math is undetected.
- **Fix:** Add a single residency state machine with generation counters and atomic compaction. Add finite-difference or brute-force reference tests for wubu_kvfs_pager_prefetch, wubu_kvfs_pager_compact, wubu_kvfs_pager_cache_contains over multiple seeds with tolerance assertions.
- **Metric target:** 0 stale-cache hits in 10k randomized operations and >= 20% fewer page faults; max relative error <= 1e-4 for numeric paths and exact match 100% for discrete paths

### GAP-0654 (P0, original wave 2)

- **File:** `src/wubu_kvfs_pager.c`
- **Weakness:** Cache eviction and compaction are independent passes that can race with prefetching and leave stale residency flags. No deterministic malformed-input fuzz or regression fixture is wired into the gate for wubu_kvfs_pager_prefetch, wubu_kvfs_pager_compact, wubu_kvfs_pager_cache_contains.
- **Fix:** Add a single residency state machine with generation counters and atomic compaction. Add a deterministic fuzz corpus and fast regression fixture for wubu_kvfs_pager_prefetch, wubu_kvfs_pager_compact, wubu_kvfs_pager_cache_contains to scripts/wubu_regression_eval.sh.
- **Metric target:** 0 stale-cache hits in 10k randomized operations and >= 20% fewer page faults; fuzz and regression gate 100% pass in <= 2 s per suite with 0 leaks or sanitizer findings

### GAP-0663 (P0, original wave 2)

- **File:** `src/wubu_kvfs_pager.c`
- **Weakness:** Tensor page quantization uses fixed levels without per-page scale metadata validation or error-budget selection. There is no independent differential or brute-force oracle for pager_encode_tensor, pager_decode_tensor, pager_quant_levels, so silent drift from the reference math is undetected.
- **Fix:** Add explicit per-page scales, error-budget-driven mode choice, and decode validation. Add finite-difference or brute-force reference tests for pager_encode_tensor, pager_decode_tensor, pager_quant_levels over multiple seeds with tolerance assertions.
- **Metric target:** <= 1% reconstruction error at q8 and >= 3x storage reduction vs f32; max relative error <= 1e-4 for numeric paths and exact match 100% for discrete paths

### GAP-0664 (P0, original wave 2)

- **File:** `src/wubu_kvfs_pager.c`
- **Weakness:** Tensor page quantization uses fixed levels without per-page scale metadata validation or error-budget selection. No deterministic malformed-input fuzz or regression fixture is wired into the gate for pager_encode_tensor, pager_decode_tensor, pager_quant_levels.
- **Fix:** Add explicit per-page scales, error-budget-driven mode choice, and decode validation. Add a deterministic fuzz corpus and fast regression fixture for pager_encode_tensor, pager_decode_tensor, pager_quant_levels to scripts/wubu_regression_eval.sh.
- **Metric target:** <= 1% reconstruction error at q8 and >= 3x storage reduction vs f32; fuzz and regression gate 100% pass in <= 2 s per suite with 0 leaks or sanitizer findings

### GAP-0693 (P0, original wave 2)

- **File:** `src/wubu_kvfs_pager.c`
- **Weakness:** The needle benchmark writes and queries real filesystem pages but does not report IO amplification, cache hit rate, or tail latency. There is no independent differential or brute-force oracle for wubu_kvfs_pager_bench_needle, so silent drift from the reference math is undetected.
- **Fix:** Extend benchmark output with p50/p99 latency, IO bytes, hit rate, and retrieval recall. Add finite-difference or brute-force reference tests for wubu_kvfs_pager_bench_needle over multiple seeds with tolerance assertions.
- **Metric target:** complete benchmark JSON with p99 <= 50 ms and hit rate >= 90%; max relative error <= 1e-4 for numeric paths and exact match 100% for discrete paths

### GAP-0694 (P0, original wave 2)

- **File:** `src/wubu_kvfs_pager.c`
- **Weakness:** The needle benchmark writes and queries real filesystem pages but does not report IO amplification, cache hit rate, or tail latency. No deterministic malformed-input fuzz or regression fixture is wired into the gate for wubu_kvfs_pager_bench_needle.
- **Fix:** Extend benchmark output with p50/p99 latency, IO bytes, hit rate, and retrieval recall. Add a deterministic fuzz corpus and fast regression fixture for wubu_kvfs_pager_bench_needle to scripts/wubu_regression_eval.sh.
- **Metric target:** complete benchmark JSON with p99 <= 50 ms and hit rate >= 90%; fuzz and regression gate 100% pass in <= 2 s per suite with 0 leaks or sanitizer findings

### GAP-0883 (P0, original wave 2)

- **File:** `src/wubu_kvfs_pager.c`
- **Weakness:** Stored KV pages use one global quantization mode, so high-magnitude layers dominate the error budget. There is no independent differential or brute-force oracle for pager_encode_tensor, page quantization path, so silent drift from the reference math is undetected.
- **Fix:** Add per-layer and per-page mode selection and error-aware page packing. Add finite-difference or brute-force reference tests for pager_encode_tensor, page quantization path over multiple seeds with tolerance assertions.
- **Metric target:** >= 30% storage reduction at equal retrieval recall@16; max relative error <= 1e-4 for numeric paths and exact match 100% for discrete paths

### GAP-0884 (P0, original wave 2)

- **File:** `src/wubu_kvfs_pager.c`
- **Weakness:** Stored KV pages use one global quantization mode, so high-magnitude layers dominate the error budget. No deterministic malformed-input fuzz or regression fixture is wired into the gate for pager_encode_tensor, page quantization path.
- **Fix:** Add per-layer and per-page mode selection and error-aware page packing. Add a deterministic fuzz corpus and fast regression fixture for pager_encode_tensor, page quantization path to scripts/wubu_regression_eval.sh.
- **Metric target:** >= 30% storage reduction at equal retrieval recall@16; fuzz and regression gate 100% pass in <= 2 s per suite with 0 leaks or sanitizer findings

### GAP-0625 (P1, original wave 3)

- **File:** `src/wubu_kvfs_pager.c`
- **Weakness:** Pager recovery replays whole journal records without parallel layer recovery or partial-write checksum verification. The wubu_kvfs_pager_open, wubu_kvfs_pager_scan, wubu_kvfs_pager_recover hot path remains scalar with no runtime AVX2/AVX-512 dispatch or blocked reduction.
- **Fix:** Add per-record CRC verification, parallel layer recovery, and explicit corrupt-record quarantine. Add AVX2 and AVX-512 kernels behind runtime ISA dispatch, keep a scalar oracle, and block loops for cache reuse.
- **Metric target:** 100% recovery of committed pages and <= 2 s p99 recovery for 1M tokens; >= 2.0x throughput vs current scalar path on a representative 4M-element workload

### GAP-0626 (P1, original wave 3)

- **File:** `src/wubu_kvfs_pager.c`
- **Weakness:** Pager recovery replays whole journal records without parallel layer recovery or partial-write checksum verification. The wubu_kvfs_pager_open, wubu_kvfs_pager_scan, wubu_kvfs_pager_recover path repeatedly reads unpacked, unaligned buffers and allocates scratch per call, increasing cache misses and RSS.
- **Fix:** Add per-record CRC verification, parallel layer recovery, and explicit corrupt-record quarantine. Pack operands into 64-byte-aligned tiled buffers, hoist invariants, and use caller-provided bounded scratch.
- **Metric target:** 100% recovery of committed pages and <= 2 s p99 recovery for 1M tokens; >= 30% lower peak RSS and >= 1.5x cache efficiency on a 4096-token batch

## Required gates (run inside this worktree)

- `make clean && make -j4 all && make -j4 fast` (0 warnings, `-Werror`)
- `make -j4 test` (100% pass)
- `make -j4 san` (ASan + UBSan + LSan, 0 leaks, 0 UB)
- `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` (100% pass)
- `python3 scripts/wubu_gap_orchestrator.py --self-test`

Commit cleanly on your branch. Do not push. Do not rewrite history.
