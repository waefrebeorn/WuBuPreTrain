# WuBu Swarm Wave Lane wave_19_lane_3

Wave: `wave_19`  |  Lane: 3  |  Priority mix: {"P0": 0, "P1": 6, "P2": 4}

## File locks (exclusive, conflict-free)

You may ONLY modify these paths:

- `src/wubu_tiling.c`

Do NOT edit `Makefile`, `src/wubu_main.c`, `include/wubu_model.h`, or
`scripts/wubu_regression_eval.sh` unless that exact path is listed above.
Shared integration files are reserved for the lane that owns them in this wave;
cross-lane edits are the #1 cause of merge conflicts and are forbidden here.

## Gaps assigned to this lane

### GAP-0065 (P1, original wave 3)

- **File:** `src/wubu_tiling.c`
- **Weakness:** GEMV row-block kernels duplicate load logic and lack prefetch distance, NUMA stride selection, and aligned streaming loads for large weight matrices. The wubu_gemv_f32_simd, wubu_gemv_12row_f32, wubu_gemv_16row_f32, wubu_gemv_kblocked_f32 hot path remains scalar with no runtime AVX2/AVX-512 dispatch or blocked reduction.
- **Fix:** Select row and K blocks from cache size, add software prefetch, and use aligned streaming loads. Add AVX2 and AVX-512 kernels behind runtime ISA dispatch, keep a scalar oracle, and block loops for cache reuse.
- **Metric target:** >= 1.4x GEMV throughput at 16M weights with <= 2% latency variance; >= 2.0x throughput vs current scalar path on a representative 4M-element workload

### GAP-0066 (P1, original wave 3)

- **File:** `src/wubu_tiling.c`
- **Weakness:** GEMV row-block kernels duplicate load logic and lack prefetch distance, NUMA stride selection, and aligned streaming loads for large weight matrices. The wubu_gemv_f32_simd, wubu_gemv_12row_f32, wubu_gemv_16row_f32, wubu_gemv_kblocked_f32 path repeatedly reads unpacked, unaligned buffers and allocates scratch per call, increasing cache misses and RSS.
- **Fix:** Select row and K blocks from cache size, add software prefetch, and use aligned streaming loads. Pack operands into 64-byte-aligned tiled buffers, hoist invariants, and use caller-provided bounded scratch.
- **Metric target:** >= 1.4x GEMV throughput at 16M weights with <= 2% latency variance; >= 30% lower peak RSS and >= 1.5x cache efficiency on a 4096-token batch

### GAP-0057 (P1, original wave 4)

- **File:** `src/wubu_tiling.c`
- **Weakness:** Tiled GEMM copies panels through a generic path without ISA-specific micro-packing, and all three edge dimensions fall back to element loops. Only an f32 path exists for wubu_tiled_gemm, wubu_tile_choose_shape, wubu_tiled_gemm_bias; there is no error-bounded fp16/int8/ternary or compact-encoding variant for edge deployment.
- **Fix:** Add packed A and B panels and dedicated masked edge kernels for the three tile dimensions. Add quantized or compact variants with per-row scales and measure error against the f32 or canonical oracle.
- **Metric target:** >= 1.5x tiled GEMM on non-multiple-of-16 shapes and >= 10 GFLOP/s; <= 2% relative error, 100% bit-exact roundtrip, and >= 1.5x throughput at reduced bytes

### GAP-0058 (P1, original wave 4)

- **File:** `src/wubu_tiling.c`
- **Weakness:** Tiled GEMM copies panels through a generic path without ISA-specific micro-packing, and all three edge dimensions fall back to element loops. Thresholds in wubu_tiled_gemm, wubu_tile_choose_shape, wubu_tiled_gemm_bias are literal constants with no WuBuConfig field, CLI parsing, or range validation.
- **Fix:** Add packed A and B panels and dedicated masked edge kernels for the three tile dimensions. Move every threshold into WuBuConfig, parse a CLI override, validate ranges, and include it in the config fingerprint.
- **Metric target:** >= 1.5x tiled GEMM on non-multiple-of-16 shapes and >= 10 GFLOP/s; 0 hardcoded thresholds in the audited path and 100% config/CLI roundtrip pass

### GAP-0067 (P1, original wave 4)

- **File:** `src/wubu_tiling.c`
- **Weakness:** GEMV row-block kernels duplicate load logic and lack prefetch distance, NUMA stride selection, and aligned streaming loads for large weight matrices. Only an f32 path exists for wubu_gemv_f32_simd, wubu_gemv_12row_f32, wubu_gemv_16row_f32, wubu_gemv_kblocked_f32; there is no error-bounded fp16/int8/ternary or compact-encoding variant for edge deployment.
- **Fix:** Select row and K blocks from cache size, add software prefetch, and use aligned streaming loads. Add quantized or compact variants with per-row scales and measure error against the f32 or canonical oracle.
- **Metric target:** >= 1.4x GEMV throughput at 16M weights with <= 2% latency variance; <= 2% relative error, 100% bit-exact roundtrip, and >= 1.5x throughput at reduced bytes

### GAP-0068 (P1, original wave 4)

- **File:** `src/wubu_tiling.c`
- **Weakness:** GEMV row-block kernels duplicate load logic and lack prefetch distance, NUMA stride selection, and aligned streaming loads for large weight matrices. Thresholds in wubu_gemv_f32_simd, wubu_gemv_12row_f32, wubu_gemv_16row_f32, wubu_gemv_kblocked_f32 are literal constants with no WuBuConfig field, CLI parsing, or range validation.
- **Fix:** Select row and K blocks from cache size, add software prefetch, and use aligned streaming loads. Move every threshold into WuBuConfig, parse a CLI override, validate ranges, and include it in the config fingerprint.
- **Metric target:** >= 1.4x GEMV throughput at 16M weights with <= 2% latency variance; 0 hardcoded thresholds in the audited path and 100% config/CLI roundtrip pass

### GAP-0059 (P2, original wave 5)

- **File:** `src/wubu_tiling.c`
- **Weakness:** Tiled GEMM copies panels through a generic path without ISA-specific micro-packing, and all three edge dimensions fall back to element loops. The wubu_tiled_gemm, wubu_tile_choose_shape, wubu_tiled_gemm_bias path emits no structured counters, so regressions in errors, cycles, or memory are invisible to scorecards.
- **Fix:** Add packed A and B panels and dedicated masked edge kernels for the three tile dimensions. Emit per-call counters, timing, and error totals into the scorecard/history JSONL with bounded cardinality.
- **Metric target:** >= 1.5x tiled GEMM on non-multiple-of-16 shapes and >= 10 GFLOP/s; 100% required JSON fields populated with <= 1% runtime overhead

### GAP-0060 (P2, original wave 5)

- **File:** `src/wubu_tiling.c`
- **Weakness:** Tiled GEMM copies panels through a generic path without ISA-specific micro-packing, and all three edge dimensions fall back to element loops. State or configuration for wubu_tiled_gemm, wubu_tile_choose_shape, wubu_tiled_gemm_bias is not serialized and replay-verified, preventing reproducible resume.
- **Fix:** Add packed A and B panels and dedicated masked edge kernels for the three tile dimensions. Add a CRC-protected self-describing checkpoint section and replay identical inputs after reload.
- **Metric target:** >= 1.5x tiled GEMM on non-multiple-of-16 shapes and >= 10 GFLOP/s; 100% bit-exact state roundtrip and 100% corrupt-CRC rejection

### GAP-0069 (P2, original wave 5)

- **File:** `src/wubu_tiling.c`
- **Weakness:** GEMV row-block kernels duplicate load logic and lack prefetch distance, NUMA stride selection, and aligned streaming loads for large weight matrices. The wubu_gemv_f32_simd, wubu_gemv_12row_f32, wubu_gemv_16row_f32, wubu_gemv_kblocked_f32 path emits no structured counters, so regressions in errors, cycles, or memory are invisible to scorecards.
- **Fix:** Select row and K blocks from cache size, add software prefetch, and use aligned streaming loads. Emit per-call counters, timing, and error totals into the scorecard/history JSONL with bounded cardinality.
- **Metric target:** >= 1.4x GEMV throughput at 16M weights with <= 2% latency variance; 100% required JSON fields populated with <= 1% runtime overhead

### GAP-0070 (P2, original wave 5)

- **File:** `src/wubu_tiling.c`
- **Weakness:** GEMV row-block kernels duplicate load logic and lack prefetch distance, NUMA stride selection, and aligned streaming loads for large weight matrices. State or configuration for wubu_gemv_f32_simd, wubu_gemv_12row_f32, wubu_gemv_16row_f32, wubu_gemv_kblocked_f32 is not serialized and replay-verified, preventing reproducible resume.
- **Fix:** Select row and K blocks from cache size, add software prefetch, and use aligned streaming loads. Add a CRC-protected self-describing checkpoint section and replay identical inputs after reload.
- **Metric target:** >= 1.4x GEMV throughput at 16M weights with <= 2% latency variance; 100% bit-exact state roundtrip and 100% corrupt-CRC rejection

## Required gates (run inside this worktree)

- `make clean && make -j4 all && make -j4 fast` (0 warnings, `-Werror`)
- `make -j4 test` (100% pass)
- `make -j4 san` (ASan + UBSan + LSan, 0 leaks, 0 UB)
- `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` (100% pass)
- `python3 scripts/wubu_gap_orchestrator.py --self-test`

Commit cleanly on your branch. Do not push. Do not rewrite history.
