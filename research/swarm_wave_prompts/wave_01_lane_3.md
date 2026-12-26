# WuBu Swarm Wave Lane wave_01_lane_3

Wave: `wave_01`  |  Lane: 3  |  Priority mix: {"P0": 10, "P1": 0, "P2": 0}

## File locks (exclusive, conflict-free)

You may ONLY modify these paths:

- `scripts/wubu_ckpt_tool.py`
- `src/wubu_bitball.c`

Do NOT edit `Makefile`, `src/wubu_main.c`, `include/wubu_model.h`, or
`scripts/wubu_regression_eval.sh` unless that exact path is listed above.
Shared integration files are reserved for the lane that owns them in this wave;
cross-lane edits are the #1 cause of merge conflicts and are forbidden here.

## Gaps assigned to this lane

### GAP-0801 (P0, original wave 1)

- **File:** `src/wubu_bitball.c`
- **Weakness:** Ternary packing supports two encodings but has no AVX-512 VBMI unpack path or per-group scale error budget. Boundary coverage for wubu_bitball_ternarize, wubu_bitball_absmean, wubu_bitball_pack_two_bit, wubu_bitball_pack_base3 is missing for empty, singleton, unaligned, non-multiple-width, and capacity-limit inputs.
- **Fix:** Add VBMI fast unpack, per-group scales, and encode-mode selection from zero density. Add explicit boundary cases and scalar fallbacks for each edge shape, returning deterministic error codes.
- **Metric target:** packed size <= 2.0 bits/weight and unpack throughput >= 10 GB/s; all 1,000 boundary and fuzz lengths handled with 0 memory faults and 100% pass

### GAP-0802 (P0, original wave 1)

- **File:** `src/wubu_bitball.c`
- **Weakness:** Ternary packing supports two encodings but has no AVX-512 VBMI unpack path or per-group scale error budget. No finite-value, norm, or epsilon guard exists around wubu_bitball_ternarize, wubu_bitball_absmean, wubu_bitball_pack_two_bit, wubu_bitball_pack_base3 at curvature and scale extremes, so NaN/Inf can propagate silently.
- **Fix:** Add VBMI fast unpack, per-group scales, and encode-mode selection from zero density. Add finite checks, config-derived norm clamps, epsilon floors, and early structured errors.
- **Metric target:** packed size <= 2.0 bits/weight and unpack throughput >= 10 GB/s; 0 NaN/Inf over 10,000 randomized extreme-scale inputs and max_bn2 <= 0.999

### GAP-0811 (P0, original wave 1)

- **File:** `src/wubu_bitball.c`
- **Weakness:** Matrix quantization verifies only roundtrip equality, with no per-row outlier handling, calibration set, or relative-error gate. Boundary coverage for wubu_bitball_matrix_quantize, wubu_bitball_matrix_dequantize, wubu_bitball_matrix_verify is missing for empty, singleton, unaligned, non-multiple-width, and capacity-limit inputs.
- **Fix:** Add row-wise scales, outlier clipping, calibration, and measured error metrics. Add explicit boundary cases and scalar fallbacks for each edge shape, returning deterministic error codes.
- **Metric target:** max relative error <= 2% and >= 8x memory reduction vs f32; all 1,000 boundary and fuzz lengths handled with 0 memory faults and 100% pass

### GAP-0812 (P0, original wave 1)

- **File:** `src/wubu_bitball.c`
- **Weakness:** Matrix quantization verifies only roundtrip equality, with no per-row outlier handling, calibration set, or relative-error gate. No finite-value, norm, or epsilon guard exists around wubu_bitball_matrix_quantize, wubu_bitball_matrix_dequantize, wubu_bitball_matrix_verify at curvature and scale extremes, so NaN/Inf can propagate silently.
- **Fix:** Add row-wise scales, outlier clipping, calibration, and measured error metrics. Add finite checks, config-derived norm clamps, epsilon floors, and early structured errors.
- **Metric target:** max relative error <= 2% and >= 8x memory reduction vs f32; 0 NaN/Inf over 10,000 randomized extreme-scale inputs and max_bn2 <= 0.999

### GAP-0821 (P0, original wave 1)

- **File:** `src/wubu_bitball.c`
- **Weakness:** LUT GEMV and GEMM perform scalar table lookups per output with no tiled reuse of LUT entries or fused activation quantization. Boundary coverage for wubu_bitball_gemv_lut, wubu_bitball_gemm_lut, wubu_bitball_gemv_lut_act is missing for empty, singleton, unaligned, non-multiple-width, and capacity-limit inputs.
- **Fix:** Tile rows over shared LUT blocks and fuse activation quantization inside the GEMV loop. Add explicit boundary cases and scalar fallbacks for each edge shape, returning deterministic error codes.
- **Metric target:** >= 2x LUT GEMV throughput and <= 1% output drift vs the dequantize path; all 1,000 boundary and fuzz lengths handled with 0 memory faults and 100% pass

### GAP-0822 (P0, original wave 1)

- **File:** `src/wubu_bitball.c`
- **Weakness:** LUT GEMV and GEMM perform scalar table lookups per output with no tiled reuse of LUT entries or fused activation quantization. No finite-value, norm, or epsilon guard exists around wubu_bitball_gemv_lut, wubu_bitball_gemm_lut, wubu_bitball_gemv_lut_act at curvature and scale extremes, so NaN/Inf can propagate silently.
- **Fix:** Tile rows over shared LUT blocks and fuse activation quantization inside the GEMV loop. Add finite checks, config-derived norm clamps, epsilon floors, and early structured errors.
- **Metric target:** >= 2x LUT GEMV throughput and <= 1% output drift vs the dequantize path; 0 NaN/Inf over 10,000 randomized extreme-scale inputs and max_bn2 <= 0.999

### GAP-0831 (P0, original wave 1)

- **File:** `src/wubu_bitball.c`
- **Weakness:** QAT uses a fixed straight-through estimator and no latent-weight scaling schedule, so low-bit training can stall at high LR. Boundary coverage for wubu_bitball_ste_grad, wubu_bitball_qat_step, wubu_bitball_riemannian_retract is missing for empty, singleton, unaligned, non-multiple-width, and capacity-limit inputs.
- **Fix:** Add learnable per-row scales, STE clipping, and a curvature-aware retraction schedule. Add explicit boundary cases and scalar fallbacks for each edge shape, returning deterministic error codes.
- **Metric target:** >= 5% lower perplexity than fixed-scale QAT after 2k steps; all 1,000 boundary and fuzz lengths handled with 0 memory faults and 100% pass

### GAP-0832 (P0, original wave 1)

- **File:** `src/wubu_bitball.c`
- **Weakness:** QAT uses a fixed straight-through estimator and no latent-weight scaling schedule, so low-bit training can stall at high LR. No finite-value, norm, or epsilon guard exists around wubu_bitball_ste_grad, wubu_bitball_qat_step, wubu_bitball_riemannian_retract at curvature and scale extremes, so NaN/Inf can propagate silently.
- **Fix:** Add learnable per-row scales, STE clipping, and a curvature-aware retraction schedule. Add finite checks, config-derived norm clamps, epsilon floors, and early structured errors.
- **Metric target:** >= 5% lower perplexity than fixed-scale QAT after 2k steps; 0 NaN/Inf over 10,000 randomized extreme-scale inputs and max_bn2 <= 0.999

### GAP-0841 (P0, original wave 1)

- **File:** `src/wubu_bitball.c`
- **Weakness:** Activation quantization is statically configured and precision planning ignores observed activation-range drift. Boundary coverage for wubu_bitball_act_init, wubu_bitball_act_quantize, wubu_bitball_act_dequantize, wubu_bitball_precision_plan is missing for empty, singleton, unaligned, non-multiple-width, and capacity-limit inputs.
- **Fix:** Add runtime range calibration, a per-layer precision plan, and f32 fallback for outlier layers. Add explicit boundary cases and scalar fallbacks for each edge shape, returning deterministic error codes.
- **Metric target:** activation SNR >= 30 dB and 0 layer-level accuracy drop > 1%; all 1,000 boundary and fuzz lengths handled with 0 memory faults and 100% pass

### GAP-0842 (P0, original wave 1)

- **File:** `src/wubu_bitball.c`
- **Weakness:** Activation quantization is statically configured and precision planning ignores observed activation-range drift. No finite-value, norm, or epsilon guard exists around wubu_bitball_act_init, wubu_bitball_act_quantize, wubu_bitball_act_dequantize, wubu_bitball_precision_plan at curvature and scale extremes, so NaN/Inf can propagate silently.
- **Fix:** Add runtime range calibration, a per-layer precision plan, and f32 fallback for outlier layers. Add finite checks, config-derived norm clamps, epsilon floors, and early structured errors.
- **Metric target:** activation SNR >= 30 dB and 0 layer-level accuracy drop > 1%; 0 NaN/Inf over 10,000 randomized extreme-scale inputs and max_bn2 <= 0.999

## Required gates (run inside this worktree)

- `make clean && make -j4 all && make -j4 fast` (0 warnings, `-Werror`)
- `make -j4 test` (100% pass)
- `make -j4 san` (ASan + UBSan + LSan, 0 leaks, 0 UB)
- `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` (100% pass)
- `python3 scripts/wubu_gap_orchestrator.py --self-test`

Commit cleanly on your branch. Do not push. Do not rewrite history.
