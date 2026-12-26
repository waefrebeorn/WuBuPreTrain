# WuBu Swarm Wave Lane wave_12_lane_5

Wave: `wave_12`  |  Lane: 5  |  Priority mix: {"P0": 0, "P1": 10, "P2": 0}

## File locks (exclusive, conflict-free)

You may ONLY modify these paths:

- `src/wubu_kvfs_pager.c`

Do NOT edit `Makefile`, `src/wubu_main.c`, `include/wubu_model.h`, or
`scripts/wubu_regression_eval.sh` unless that exact path is listed above.
Shared integration files are reserved for the lane that owns them in this wave;
cross-lane edits are the #1 cause of merge conflicts and are forbidden here.

## Gaps assigned to this lane

### GAP-0635 (P1, original wave 3)

- **File:** `src/wubu_kvfs_pager.c`
- **Weakness:** Pager writes pages synchronously and leaves a checksum placeholder in the record path, so commit verification is incomplete. The wubu_kvfs_pager_append_tokens, pager_write_page, journal path hot path remains scalar with no runtime AVX2/AVX-512 dispatch or blocked reduction.
- **Fix:** Fill the CRC before commit, batch page writes, and double-buffer page slots. Add AVX2 and AVX-512 kernels behind runtime ISA dispatch, keep a scalar oracle, and block loops for cache reuse.
- **Metric target:** 0 CRC placeholder records and >= 2x append throughput; >= 2.0x throughput vs current scalar path on a representative 4M-element workload

### GAP-0636 (P1, original wave 3)

- **File:** `src/wubu_kvfs_pager.c`
- **Weakness:** Pager writes pages synchronously and leaves a checksum placeholder in the record path, so commit verification is incomplete. The wubu_kvfs_pager_append_tokens, pager_write_page, journal path path repeatedly reads unpacked, unaligned buffers and allocates scratch per call, increasing cache misses and RSS.
- **Fix:** Fill the CRC before commit, batch page writes, and double-buffer page slots. Pack operands into 64-byte-aligned tiled buffers, hoist invariants, and use caller-provided bounded scratch.
- **Metric target:** 0 CRC placeholder records and >= 2x append throughput; >= 30% lower peak RSS and >= 1.5x cache efficiency on a 4096-token batch

### GAP-0645 (P1, original wave 3)

- **File:** `src/wubu_kvfs_pager.c`
- **Weakness:** Ball-tree index build uses stack recursion and scans full leaf blocks, with no quantized key cache or layer-parallel build. The wubu_kvfs_pager_index_build, wubu_kvfs_pager_retrieve, pager_leaf_distance hot path remains scalar with no runtime AVX2/AVX-512 dispatch or blocked reduction.
- **Fix:** Add iterative build, SIMD leaf distance, a quantized landmark cache, and parallel per-layer construction. Add AVX2 and AVX-512 kernels behind runtime ISA dispatch, keep a scalar oracle, and block loops for cache reuse.
- **Metric target:** >= 4x build speed at 1M tokens and recall@32 >= 0.95; >= 2.0x throughput vs current scalar path on a representative 4M-element workload

### GAP-0646 (P1, original wave 3)

- **File:** `src/wubu_kvfs_pager.c`
- **Weakness:** Ball-tree index build uses stack recursion and scans full leaf blocks, with no quantized key cache or layer-parallel build. The wubu_kvfs_pager_index_build, wubu_kvfs_pager_retrieve, pager_leaf_distance path repeatedly reads unpacked, unaligned buffers and allocates scratch per call, increasing cache misses and RSS.
- **Fix:** Add iterative build, SIMD leaf distance, a quantized landmark cache, and parallel per-layer construction. Pack operands into 64-byte-aligned tiled buffers, hoist invariants, and use caller-provided bounded scratch.
- **Metric target:** >= 4x build speed at 1M tokens and recall@32 >= 0.95; >= 30% lower peak RSS and >= 1.5x cache efficiency on a 4096-token batch

### GAP-0655 (P1, original wave 3)

- **File:** `src/wubu_kvfs_pager.c`
- **Weakness:** Cache eviction and compaction are independent passes that can race with prefetching and leave stale residency flags. The wubu_kvfs_pager_prefetch, wubu_kvfs_pager_compact, wubu_kvfs_pager_cache_contains hot path remains scalar with no runtime AVX2/AVX-512 dispatch or blocked reduction.
- **Fix:** Add a single residency state machine with generation counters and atomic compaction. Add AVX2 and AVX-512 kernels behind runtime ISA dispatch, keep a scalar oracle, and block loops for cache reuse.
- **Metric target:** 0 stale-cache hits in 10k randomized operations and >= 20% fewer page faults; >= 2.0x throughput vs current scalar path on a representative 4M-element workload

### GAP-0656 (P1, original wave 3)

- **File:** `src/wubu_kvfs_pager.c`
- **Weakness:** Cache eviction and compaction are independent passes that can race with prefetching and leave stale residency flags. The wubu_kvfs_pager_prefetch, wubu_kvfs_pager_compact, wubu_kvfs_pager_cache_contains path repeatedly reads unpacked, unaligned buffers and allocates scratch per call, increasing cache misses and RSS.
- **Fix:** Add a single residency state machine with generation counters and atomic compaction. Pack operands into 64-byte-aligned tiled buffers, hoist invariants, and use caller-provided bounded scratch.
- **Metric target:** 0 stale-cache hits in 10k randomized operations and >= 20% fewer page faults; >= 30% lower peak RSS and >= 1.5x cache efficiency on a 4096-token batch

### GAP-0665 (P1, original wave 3)

- **File:** `src/wubu_kvfs_pager.c`
- **Weakness:** Tensor page quantization uses fixed levels without per-page scale metadata validation or error-budget selection. The pager_encode_tensor, pager_decode_tensor, pager_quant_levels hot path remains scalar with no runtime AVX2/AVX-512 dispatch or blocked reduction.
- **Fix:** Add explicit per-page scales, error-budget-driven mode choice, and decode validation. Add AVX2 and AVX-512 kernels behind runtime ISA dispatch, keep a scalar oracle, and block loops for cache reuse.
- **Metric target:** <= 1% reconstruction error at q8 and >= 3x storage reduction vs f32; >= 2.0x throughput vs current scalar path on a representative 4M-element workload

### GAP-0666 (P1, original wave 3)

- **File:** `src/wubu_kvfs_pager.c`
- **Weakness:** Tensor page quantization uses fixed levels without per-page scale metadata validation or error-budget selection. The pager_encode_tensor, pager_decode_tensor, pager_quant_levels path repeatedly reads unpacked, unaligned buffers and allocates scratch per call, increasing cache misses and RSS.
- **Fix:** Add explicit per-page scales, error-budget-driven mode choice, and decode validation. Pack operands into 64-byte-aligned tiled buffers, hoist invariants, and use caller-provided bounded scratch.
- **Metric target:** <= 1% reconstruction error at q8 and >= 3x storage reduction vs f32; >= 30% lower peak RSS and >= 1.5x cache efficiency on a 4096-token batch

### GAP-0695 (P1, original wave 3)

- **File:** `src/wubu_kvfs_pager.c`
- **Weakness:** The needle benchmark writes and queries real filesystem pages but does not report IO amplification, cache hit rate, or tail latency. The wubu_kvfs_pager_bench_needle hot path remains scalar with no runtime AVX2/AVX-512 dispatch or blocked reduction.
- **Fix:** Extend benchmark output with p50/p99 latency, IO bytes, hit rate, and retrieval recall. Add AVX2 and AVX-512 kernels behind runtime ISA dispatch, keep a scalar oracle, and block loops for cache reuse.
- **Metric target:** complete benchmark JSON with p99 <= 50 ms and hit rate >= 90%; >= 2.0x throughput vs current scalar path on a representative 4M-element workload

### GAP-0696 (P1, original wave 3)

- **File:** `src/wubu_kvfs_pager.c`
- **Weakness:** The needle benchmark writes and queries real filesystem pages but does not report IO amplification, cache hit rate, or tail latency. The wubu_kvfs_pager_bench_needle path repeatedly reads unpacked, unaligned buffers and allocates scratch per call, increasing cache misses and RSS.
- **Fix:** Extend benchmark output with p50/p99 latency, IO bytes, hit rate, and retrieval recall. Pack operands into 64-byte-aligned tiled buffers, hoist invariants, and use caller-provided bounded scratch.
- **Metric target:** complete benchmark JSON with p99 <= 50 ms and hit rate >= 90%; >= 30% lower peak RSS and >= 1.5x cache efficiency on a 4096-token batch

## Required gates (run inside this worktree)

- `make clean && make -j4 all && make -j4 fast` (0 warnings, `-Werror`)
- `make -j4 test` (100% pass)
- `make -j4 san` (ASan + UBSan + LSan, 0 leaks, 0 UB)
- `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` (100% pass)
- `python3 scripts/wubu_gap_orchestrator.py --self-test`

Commit cleanly on your branch. Do not push. Do not rewrite history.
