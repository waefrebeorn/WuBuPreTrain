# WuBu Swarm Wave Lane wave_02_lane_3

Wave: `wave_02`  |  Lane: 3  |  Priority mix: {"P0": 10, "P1": 0, "P2": 0}

## File locks (exclusive, conflict-free)

You may ONLY modify these paths:

- `scripts/wubu_ckpt_tool.py`
- `src/wubu_bitball.c`

Do NOT edit `Makefile`, `src/wubu_main.c`, `include/wubu_model.h`, or
`scripts/wubu_regression_eval.sh` unless that exact path is listed above.
Shared integration files are reserved for the lane that owns them in this wave;
cross-lane edits are the #1 cause of merge conflicts and are forbidden here.

## Gaps assigned to this lane

### GAP-0891 (P0, original wave 1)

- **File:** `scripts/wubu_ckpt_tool.py, src/wubu_bitball.c`
- **Weakness:** Checkpoint tooling can verify and inspect but cannot export quantized edge bundles or validate conversion equivalence. Boundary coverage for checkpoint verify, inspect, and quantized export path is missing for empty, singleton, unaligned, non-multiple-width, and capacity-limit inputs.
- **Fix:** Add BitBall export and import commands with roundtrip equivalence checks and manifest signing. Add explicit boundary cases and scalar fallbacks for each edge shape, returning deterministic error codes.
- **Metric target:** export plus verify passes 100% and <= 50 ms verification for a 100 MB bundle; all 1,000 boundary and fuzz lengths handled with 0 memory faults and 100% pass

### GAP-0892 (P0, original wave 1)

- **File:** `scripts/wubu_ckpt_tool.py, src/wubu_bitball.c`
- **Weakness:** Checkpoint tooling can verify and inspect but cannot export quantized edge bundles or validate conversion equivalence. No finite-value, norm, or epsilon guard exists around checkpoint verify, inspect, and quantized export path at curvature and scale extremes, so NaN/Inf can propagate silently.
- **Fix:** Add BitBall export and import commands with roundtrip equivalence checks and manifest signing. Add finite checks, config-derived norm clamps, epsilon floors, and early structured errors.
- **Metric target:** export plus verify passes 100% and <= 50 ms verification for a 100 MB bundle; 0 NaN/Inf over 10,000 randomized extreme-scale inputs and max_bn2 <= 0.999

### GAP-0941 (P0, original wave 1)

- **File:** `scripts/wubu_ckpt_tool.py`
- **Weakness:** Checkpoint verification checks structure but does not recompute tensor hashes, audit metadata consistency, or detect silent truncation. Boundary coverage for checkpoint verify, manifest, overlap, inspect is missing for empty, singleton, unaligned, non-multiple-width, and capacity-limit inputs.
- **Fix:** Add per-tensor SHA-256, metadata cross-checks, truncation detection, and a canonical JSON certificate. Add explicit boundary cases and scalar fallbacks for each edge shape, returning deterministic error codes.
- **Metric target:** 100% detection of single-byte corruption and <= 2 s verify on a 1 GB checkpoint; all 1,000 boundary and fuzz lengths handled with 0 memory faults and 100% pass

### GAP-0942 (P0, original wave 1)

- **File:** `scripts/wubu_ckpt_tool.py`
- **Weakness:** Checkpoint verification checks structure but does not recompute tensor hashes, audit metadata consistency, or detect silent truncation. The checkpoint verify, manifest, overlap, inspect path has no guard for empty artifacts, missing keys, non-finite metrics, or corrupted JSON, so CI can pass on malformed data.
- **Fix:** Add per-tensor SHA-256, metadata cross-checks, truncation detection, and a canonical JSON certificate. Validate schemas and finite metrics, fail closed on missing artifacts, and return structured errors.
- **Metric target:** 100% detection of single-byte corruption and <= 2 s verify on a 1 GB checkpoint; 100% malformed-fixture rejection and 0 false passes

### GAP-0803 (P0, original wave 2)

- **File:** `src/wubu_bitball.c`
- **Weakness:** Ternary packing supports two encodings but has no AVX-512 VBMI unpack path or per-group scale error budget. There is no independent differential or brute-force oracle for wubu_bitball_ternarize, wubu_bitball_absmean, wubu_bitball_pack_two_bit, wubu_bitball_pack_base3, so silent drift from the reference math is undetected.
- **Fix:** Add VBMI fast unpack, per-group scales, and encode-mode selection from zero density. Add finite-difference or brute-force reference tests for wubu_bitball_ternarize, wubu_bitball_absmean, wubu_bitball_pack_two_bit, wubu_bitball_pack_base3 over multiple seeds with tolerance assertions.
- **Metric target:** packed size <= 2.0 bits/weight and unpack throughput >= 10 GB/s; max relative error <= 1e-4 for numeric paths and exact match 100% for discrete paths

### GAP-0804 (P0, original wave 2)

- **File:** `src/wubu_bitball.c`
- **Weakness:** Ternary packing supports two encodings but has no AVX-512 VBMI unpack path or per-group scale error budget. No deterministic malformed-input fuzz or regression fixture is wired into the gate for wubu_bitball_ternarize, wubu_bitball_absmean, wubu_bitball_pack_two_bit, wubu_bitball_pack_base3.
- **Fix:** Add VBMI fast unpack, per-group scales, and encode-mode selection from zero density. Add a deterministic fuzz corpus and fast regression fixture for wubu_bitball_ternarize, wubu_bitball_absmean, wubu_bitball_pack_two_bit, wubu_bitball_pack_base3 to scripts/wubu_regression_eval.sh.
- **Metric target:** packed size <= 2.0 bits/weight and unpack throughput >= 10 GB/s; fuzz and regression gate 100% pass in <= 2 s per suite with 0 leaks or sanitizer findings

### GAP-0813 (P0, original wave 2)

- **File:** `src/wubu_bitball.c`
- **Weakness:** Matrix quantization verifies only roundtrip equality, with no per-row outlier handling, calibration set, or relative-error gate. There is no independent differential or brute-force oracle for wubu_bitball_matrix_quantize, wubu_bitball_matrix_dequantize, wubu_bitball_matrix_verify, so silent drift from the reference math is undetected.
- **Fix:** Add row-wise scales, outlier clipping, calibration, and measured error metrics. Add finite-difference or brute-force reference tests for wubu_bitball_matrix_quantize, wubu_bitball_matrix_dequantize, wubu_bitball_matrix_verify over multiple seeds with tolerance assertions.
- **Metric target:** max relative error <= 2% and >= 8x memory reduction vs f32; max relative error <= 1e-4 for numeric paths and exact match 100% for discrete paths

### GAP-0814 (P0, original wave 2)

- **File:** `src/wubu_bitball.c`
- **Weakness:** Matrix quantization verifies only roundtrip equality, with no per-row outlier handling, calibration set, or relative-error gate. No deterministic malformed-input fuzz or regression fixture is wired into the gate for wubu_bitball_matrix_quantize, wubu_bitball_matrix_dequantize, wubu_bitball_matrix_verify.
- **Fix:** Add row-wise scales, outlier clipping, calibration, and measured error metrics. Add a deterministic fuzz corpus and fast regression fixture for wubu_bitball_matrix_quantize, wubu_bitball_matrix_dequantize, wubu_bitball_matrix_verify to scripts/wubu_regression_eval.sh.
- **Metric target:** max relative error <= 2% and >= 8x memory reduction vs f32; fuzz and regression gate 100% pass in <= 2 s per suite with 0 leaks or sanitizer findings

### GAP-0823 (P0, original wave 2)

- **File:** `src/wubu_bitball.c`
- **Weakness:** LUT GEMV and GEMM perform scalar table lookups per output with no tiled reuse of LUT entries or fused activation quantization. There is no independent differential or brute-force oracle for wubu_bitball_gemv_lut, wubu_bitball_gemm_lut, wubu_bitball_gemv_lut_act, so silent drift from the reference math is undetected.
- **Fix:** Tile rows over shared LUT blocks and fuse activation quantization inside the GEMV loop. Add finite-difference or brute-force reference tests for wubu_bitball_gemv_lut, wubu_bitball_gemm_lut, wubu_bitball_gemv_lut_act over multiple seeds with tolerance assertions.
- **Metric target:** >= 2x LUT GEMV throughput and <= 1% output drift vs the dequantize path; max relative error <= 1e-4 for numeric paths and exact match 100% for discrete paths

### GAP-0824 (P0, original wave 2)

- **File:** `src/wubu_bitball.c`
- **Weakness:** LUT GEMV and GEMM perform scalar table lookups per output with no tiled reuse of LUT entries or fused activation quantization. No deterministic malformed-input fuzz or regression fixture is wired into the gate for wubu_bitball_gemv_lut, wubu_bitball_gemm_lut, wubu_bitball_gemv_lut_act.
- **Fix:** Tile rows over shared LUT blocks and fuse activation quantization inside the GEMV loop. Add a deterministic fuzz corpus and fast regression fixture for wubu_bitball_gemv_lut, wubu_bitball_gemm_lut, wubu_bitball_gemv_lut_act to scripts/wubu_regression_eval.sh.
- **Metric target:** >= 2x LUT GEMV throughput and <= 1% output drift vs the dequantize path; fuzz and regression gate 100% pass in <= 2 s per suite with 0 leaks or sanitizer findings

## Required gates (run inside this worktree)

- `make clean && make -j4 all && make -j4 fast` (0 warnings, `-Werror`)
- `make -j4 test` (100% pass)
- `make -j4 san` (ASan + UBSan + LSan, 0 leaks, 0 UB)
- `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` (100% pass)
- `python3 scripts/wubu_gap_orchestrator.py --self-test`

Commit cleanly on your branch. Do not push. Do not rewrite history.
