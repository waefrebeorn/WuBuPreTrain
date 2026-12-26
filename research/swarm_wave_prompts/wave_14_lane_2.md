# WuBu Swarm Wave Lane wave_14_lane_2

Wave: `wave_14`  |  Lane: 2  |  Priority mix: {"P0": 0, "P1": 10, "P2": 0}

## File locks (exclusive, conflict-free)

You may ONLY modify these paths:

- `src/wubu_kvfs_pager.c`

Do NOT edit `Makefile`, `src/wubu_main.c`, `include/wubu_model.h`, or
`scripts/wubu_regression_eval.sh` unless that exact path is listed above.
Shared integration files are reserved for the lane that owns them in this wave;
cross-lane edits are the #1 cause of merge conflicts and are forbidden here.

## Gaps assigned to this lane

### GAP-0885 (P1, original wave 3)

- **File:** `src/wubu_kvfs_pager.c`
- **Weakness:** Stored KV pages use one global quantization mode, so high-magnitude layers dominate the error budget. The pager_encode_tensor, page quantization path hot path remains scalar with no runtime AVX2/AVX-512 dispatch or blocked reduction.
- **Fix:** Add per-layer and per-page mode selection and error-aware page packing. Add AVX2 and AVX-512 kernels behind runtime ISA dispatch, keep a scalar oracle, and block loops for cache reuse.
- **Metric target:** >= 30% storage reduction at equal retrieval recall@16; >= 2.0x throughput vs current scalar path on a representative 4M-element workload

### GAP-0886 (P1, original wave 3)

- **File:** `src/wubu_kvfs_pager.c`
- **Weakness:** Stored KV pages use one global quantization mode, so high-magnitude layers dominate the error budget. The pager_encode_tensor, page quantization path path repeatedly reads unpacked, unaligned buffers and allocates scratch per call, increasing cache misses and RSS.
- **Fix:** Add per-layer and per-page mode selection and error-aware page packing. Pack operands into 64-byte-aligned tiled buffers, hoist invariants, and use caller-provided bounded scratch.
- **Metric target:** >= 30% storage reduction at equal retrieval recall@16; >= 30% lower peak RSS and >= 1.5x cache efficiency on a 4096-token batch

### GAP-0627 (P1, original wave 4)

- **File:** `src/wubu_kvfs_pager.c`
- **Weakness:** Pager recovery replays whole journal records without parallel layer recovery or partial-write checksum verification. Only an f32 path exists for wubu_kvfs_pager_open, wubu_kvfs_pager_scan, wubu_kvfs_pager_recover; there is no error-bounded fp16/int8/ternary or compact-encoding variant for edge deployment.
- **Fix:** Add per-record CRC verification, parallel layer recovery, and explicit corrupt-record quarantine. Add quantized or compact variants with per-row scales and measure error against the f32 or canonical oracle.
- **Metric target:** 100% recovery of committed pages and <= 2 s p99 recovery for 1M tokens; <= 2% relative error, 100% bit-exact roundtrip, and >= 1.5x throughput at reduced bytes

### GAP-0628 (P1, original wave 4)

- **File:** `src/wubu_kvfs_pager.c`
- **Weakness:** Pager recovery replays whole journal records without parallel layer recovery or partial-write checksum verification. Thresholds in wubu_kvfs_pager_open, wubu_kvfs_pager_scan, wubu_kvfs_pager_recover are literal constants with no WuBuConfig field, CLI parsing, or range validation.
- **Fix:** Add per-record CRC verification, parallel layer recovery, and explicit corrupt-record quarantine. Move every threshold into WuBuConfig, parse a CLI override, validate ranges, and include it in the config fingerprint.
- **Metric target:** 100% recovery of committed pages and <= 2 s p99 recovery for 1M tokens; 0 hardcoded thresholds in the audited path and 100% config/CLI roundtrip pass

### GAP-0637 (P1, original wave 4)

- **File:** `src/wubu_kvfs_pager.c`
- **Weakness:** Pager writes pages synchronously and leaves a checksum placeholder in the record path, so commit verification is incomplete. Only an f32 path exists for wubu_kvfs_pager_append_tokens, pager_write_page, journal path; there is no error-bounded fp16/int8/ternary or compact-encoding variant for edge deployment.
- **Fix:** Fill the CRC before commit, batch page writes, and double-buffer page slots. Add quantized or compact variants with per-row scales and measure error against the f32 or canonical oracle.
- **Metric target:** 0 CRC placeholder records and >= 2x append throughput; <= 2% relative error, 100% bit-exact roundtrip, and >= 1.5x throughput at reduced bytes

### GAP-0638 (P1, original wave 4)

- **File:** `src/wubu_kvfs_pager.c`
- **Weakness:** Pager writes pages synchronously and leaves a checksum placeholder in the record path, so commit verification is incomplete. Thresholds in wubu_kvfs_pager_append_tokens, pager_write_page, journal path are literal constants with no WuBuConfig field, CLI parsing, or range validation.
- **Fix:** Fill the CRC before commit, batch page writes, and double-buffer page slots. Move every threshold into WuBuConfig, parse a CLI override, validate ranges, and include it in the config fingerprint.
- **Metric target:** 0 CRC placeholder records and >= 2x append throughput; 0 hardcoded thresholds in the audited path and 100% config/CLI roundtrip pass

### GAP-0647 (P1, original wave 4)

- **File:** `src/wubu_kvfs_pager.c`
- **Weakness:** Ball-tree index build uses stack recursion and scans full leaf blocks, with no quantized key cache or layer-parallel build. Only an f32 path exists for wubu_kvfs_pager_index_build, wubu_kvfs_pager_retrieve, pager_leaf_distance; there is no error-bounded fp16/int8/ternary or compact-encoding variant for edge deployment.
- **Fix:** Add iterative build, SIMD leaf distance, a quantized landmark cache, and parallel per-layer construction. Add quantized or compact variants with per-row scales and measure error against the f32 or canonical oracle.
- **Metric target:** >= 4x build speed at 1M tokens and recall@32 >= 0.95; <= 2% relative error, 100% bit-exact roundtrip, and >= 1.5x throughput at reduced bytes

### GAP-0648 (P1, original wave 4)

- **File:** `src/wubu_kvfs_pager.c`
- **Weakness:** Ball-tree index build uses stack recursion and scans full leaf blocks, with no quantized key cache or layer-parallel build. Thresholds in wubu_kvfs_pager_index_build, wubu_kvfs_pager_retrieve, pager_leaf_distance are literal constants with no WuBuConfig field, CLI parsing, or range validation.
- **Fix:** Add iterative build, SIMD leaf distance, a quantized landmark cache, and parallel per-layer construction. Move every threshold into WuBuConfig, parse a CLI override, validate ranges, and include it in the config fingerprint.
- **Metric target:** >= 4x build speed at 1M tokens and recall@32 >= 0.95; 0 hardcoded thresholds in the audited path and 100% config/CLI roundtrip pass

### GAP-0657 (P1, original wave 4)

- **File:** `src/wubu_kvfs_pager.c`
- **Weakness:** Cache eviction and compaction are independent passes that can race with prefetching and leave stale residency flags. Only an f32 path exists for wubu_kvfs_pager_prefetch, wubu_kvfs_pager_compact, wubu_kvfs_pager_cache_contains; there is no error-bounded fp16/int8/ternary or compact-encoding variant for edge deployment.
- **Fix:** Add a single residency state machine with generation counters and atomic compaction. Add quantized or compact variants with per-row scales and measure error against the f32 or canonical oracle.
- **Metric target:** 0 stale-cache hits in 10k randomized operations and >= 20% fewer page faults; <= 2% relative error, 100% bit-exact roundtrip, and >= 1.5x throughput at reduced bytes

### GAP-0658 (P1, original wave 4)

- **File:** `src/wubu_kvfs_pager.c`
- **Weakness:** Cache eviction and compaction are independent passes that can race with prefetching and leave stale residency flags. Thresholds in wubu_kvfs_pager_prefetch, wubu_kvfs_pager_compact, wubu_kvfs_pager_cache_contains are literal constants with no WuBuConfig field, CLI parsing, or range validation.
- **Fix:** Add a single residency state machine with generation counters and atomic compaction. Move every threshold into WuBuConfig, parse a CLI override, validate ranges, and include it in the config fingerprint.
- **Metric target:** 0 stale-cache hits in 10k randomized operations and >= 20% fewer page faults; 0 hardcoded thresholds in the audited path and 100% config/CLI roundtrip pass

## Required gates (run inside this worktree)

- `make clean && make -j4 all && make -j4 fast` (0 warnings, `-Werror`)
- `make -j4 test` (100% pass)
- `make -j4 san` (ASan + UBSan + LSan, 0 leaks, 0 UB)
- `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` (100% pass)
- `python3 scripts/wubu_gap_orchestrator.py --self-test`

Commit cleanly on your branch. Do not push. Do not rewrite history.
