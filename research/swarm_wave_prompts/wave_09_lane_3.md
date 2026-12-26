# WuBu Swarm Wave Lane wave_09_lane_3

Wave: `wave_09`  |  Lane: 3  |  Priority mix: {"P0": 8, "P1": 2, "P2": 0}

## File locks (exclusive, conflict-free)

You may ONLY modify these paths:

- `src/wubu_tiling.c`

Do NOT edit `Makefile`, `src/wubu_main.c`, `include/wubu_model.h`, or
`scripts/wubu_regression_eval.sh` unless that exact path is listed above.
Shared integration files are reserved for the lane that owns them in this wave;
cross-lane edits are the #1 cause of merge conflicts and are forbidden here.

## Gaps assigned to this lane

### GAP-0051 (P0, original wave 1)

- **File:** `src/wubu_tiling.c`
- **Weakness:** Tiled GEMM copies panels through a generic path without ISA-specific micro-packing, and all three edge dimensions fall back to element loops. Boundary coverage for wubu_tiled_gemm, wubu_tile_choose_shape, wubu_tiled_gemm_bias is missing for empty, singleton, unaligned, non-multiple-width, and capacity-limit inputs.
- **Fix:** Add packed A and B panels and dedicated masked edge kernels for the three tile dimensions. Add explicit boundary cases and scalar fallbacks for each edge shape, returning deterministic error codes.
- **Metric target:** >= 1.5x tiled GEMM on non-multiple-of-16 shapes and >= 10 GFLOP/s; all 1,000 boundary and fuzz lengths handled with 0 memory faults and 100% pass

### GAP-0052 (P0, original wave 1)

- **File:** `src/wubu_tiling.c`
- **Weakness:** Tiled GEMM copies panels through a generic path without ISA-specific micro-packing, and all three edge dimensions fall back to element loops. No finite-value, norm, or epsilon guard exists around wubu_tiled_gemm, wubu_tile_choose_shape, wubu_tiled_gemm_bias at curvature and scale extremes, so NaN/Inf can propagate silently.
- **Fix:** Add packed A and B panels and dedicated masked edge kernels for the three tile dimensions. Add finite checks, config-derived norm clamps, epsilon floors, and early structured errors.
- **Metric target:** >= 1.5x tiled GEMM on non-multiple-of-16 shapes and >= 10 GFLOP/s; 0 NaN/Inf over 10,000 randomized extreme-scale inputs and max_bn2 <= 0.999

### GAP-0061 (P0, original wave 1)

- **File:** `src/wubu_tiling.c`
- **Weakness:** GEMV row-block kernels duplicate load logic and lack prefetch distance, NUMA stride selection, and aligned streaming loads for large weight matrices. Boundary coverage for wubu_gemv_f32_simd, wubu_gemv_12row_f32, wubu_gemv_16row_f32, wubu_gemv_kblocked_f32 is missing for empty, singleton, unaligned, non-multiple-width, and capacity-limit inputs.
- **Fix:** Select row and K blocks from cache size, add software prefetch, and use aligned streaming loads. Add explicit boundary cases and scalar fallbacks for each edge shape, returning deterministic error codes.
- **Metric target:** >= 1.4x GEMV throughput at 16M weights with <= 2% latency variance; all 1,000 boundary and fuzz lengths handled with 0 memory faults and 100% pass

### GAP-0062 (P0, original wave 1)

- **File:** `src/wubu_tiling.c`
- **Weakness:** GEMV row-block kernels duplicate load logic and lack prefetch distance, NUMA stride selection, and aligned streaming loads for large weight matrices. No finite-value, norm, or epsilon guard exists around wubu_gemv_f32_simd, wubu_gemv_12row_f32, wubu_gemv_16row_f32, wubu_gemv_kblocked_f32 at curvature and scale extremes, so NaN/Inf can propagate silently.
- **Fix:** Select row and K blocks from cache size, add software prefetch, and use aligned streaming loads. Add finite checks, config-derived norm clamps, epsilon floors, and early structured errors.
- **Metric target:** >= 1.4x GEMV throughput at 16M weights with <= 2% latency variance; 0 NaN/Inf over 10,000 randomized extreme-scale inputs and max_bn2 <= 0.999

### GAP-0053 (P0, original wave 2)

- **File:** `src/wubu_tiling.c`
- **Weakness:** Tiled GEMM copies panels through a generic path without ISA-specific micro-packing, and all three edge dimensions fall back to element loops. There is no independent differential or brute-force oracle for wubu_tiled_gemm, wubu_tile_choose_shape, wubu_tiled_gemm_bias, so silent drift from the reference math is undetected.
- **Fix:** Add packed A and B panels and dedicated masked edge kernels for the three tile dimensions. Add finite-difference or brute-force reference tests for wubu_tiled_gemm, wubu_tile_choose_shape, wubu_tiled_gemm_bias over multiple seeds with tolerance assertions.
- **Metric target:** >= 1.5x tiled GEMM on non-multiple-of-16 shapes and >= 10 GFLOP/s; max relative error <= 1e-4 for numeric paths and exact match 100% for discrete paths

### GAP-0054 (P0, original wave 2)

- **File:** `src/wubu_tiling.c`
- **Weakness:** Tiled GEMM copies panels through a generic path without ISA-specific micro-packing, and all three edge dimensions fall back to element loops. No deterministic malformed-input fuzz or regression fixture is wired into the gate for wubu_tiled_gemm, wubu_tile_choose_shape, wubu_tiled_gemm_bias.
- **Fix:** Add packed A and B panels and dedicated masked edge kernels for the three tile dimensions. Add a deterministic fuzz corpus and fast regression fixture for wubu_tiled_gemm, wubu_tile_choose_shape, wubu_tiled_gemm_bias to scripts/wubu_regression_eval.sh.
- **Metric target:** >= 1.5x tiled GEMM on non-multiple-of-16 shapes and >= 10 GFLOP/s; fuzz and regression gate 100% pass in <= 2 s per suite with 0 leaks or sanitizer findings

### GAP-0063 (P0, original wave 2)

- **File:** `src/wubu_tiling.c`
- **Weakness:** GEMV row-block kernels duplicate load logic and lack prefetch distance, NUMA stride selection, and aligned streaming loads for large weight matrices. There is no independent differential or brute-force oracle for wubu_gemv_f32_simd, wubu_gemv_12row_f32, wubu_gemv_16row_f32, wubu_gemv_kblocked_f32, so silent drift from the reference math is undetected.
- **Fix:** Select row and K blocks from cache size, add software prefetch, and use aligned streaming loads. Add finite-difference or brute-force reference tests for wubu_gemv_f32_simd, wubu_gemv_12row_f32, wubu_gemv_16row_f32, wubu_gemv_kblocked_f32 over multiple seeds with tolerance assertions.
- **Metric target:** >= 1.4x GEMV throughput at 16M weights with <= 2% latency variance; max relative error <= 1e-4 for numeric paths and exact match 100% for discrete paths

### GAP-0064 (P0, original wave 2)

- **File:** `src/wubu_tiling.c`
- **Weakness:** GEMV row-block kernels duplicate load logic and lack prefetch distance, NUMA stride selection, and aligned streaming loads for large weight matrices. No deterministic malformed-input fuzz or regression fixture is wired into the gate for wubu_gemv_f32_simd, wubu_gemv_12row_f32, wubu_gemv_16row_f32, wubu_gemv_kblocked_f32.
- **Fix:** Select row and K blocks from cache size, add software prefetch, and use aligned streaming loads. Add a deterministic fuzz corpus and fast regression fixture for wubu_gemv_f32_simd, wubu_gemv_12row_f32, wubu_gemv_16row_f32, wubu_gemv_kblocked_f32 to scripts/wubu_regression_eval.sh.
- **Metric target:** >= 1.4x GEMV throughput at 16M weights with <= 2% latency variance; fuzz and regression gate 100% pass in <= 2 s per suite with 0 leaks or sanitizer findings

### GAP-0055 (P1, original wave 3)

- **File:** `src/wubu_tiling.c`
- **Weakness:** Tiled GEMM copies panels through a generic path without ISA-specific micro-packing, and all three edge dimensions fall back to element loops. The wubu_tiled_gemm, wubu_tile_choose_shape, wubu_tiled_gemm_bias hot path remains scalar with no runtime AVX2/AVX-512 dispatch or blocked reduction.
- **Fix:** Add packed A and B panels and dedicated masked edge kernels for the three tile dimensions. Add AVX2 and AVX-512 kernels behind runtime ISA dispatch, keep a scalar oracle, and block loops for cache reuse.
- **Metric target:** >= 1.5x tiled GEMM on non-multiple-of-16 shapes and >= 10 GFLOP/s; >= 2.0x throughput vs current scalar path on a representative 4M-element workload

### GAP-0056 (P1, original wave 3)

- **File:** `src/wubu_tiling.c`
- **Weakness:** Tiled GEMM copies panels through a generic path without ISA-specific micro-packing, and all three edge dimensions fall back to element loops. The wubu_tiled_gemm, wubu_tile_choose_shape, wubu_tiled_gemm_bias path repeatedly reads unpacked, unaligned buffers and allocates scratch per call, increasing cache misses and RSS.
- **Fix:** Add packed A and B panels and dedicated masked edge kernels for the three tile dimensions. Pack operands into 64-byte-aligned tiled buffers, hoist invariants, and use caller-provided bounded scratch.
- **Metric target:** >= 1.5x tiled GEMM on non-multiple-of-16 shapes and >= 10 GFLOP/s; >= 30% lower peak RSS and >= 1.5x cache efficiency on a 4096-token batch

## Required gates (run inside this worktree)

- `make clean && make -j4 all && make -j4 fast` (0 warnings, `-Werror`)
- `make -j4 test` (100% pass)
- `make -j4 san` (ASan + UBSan + LSan, 0 leaks, 0 UB)
- `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` (100% pass)
- `python3 scripts/wubu_gap_orchestrator.py --self-test`

Commit cleanly on your branch. Do not push. Do not rewrite history.
