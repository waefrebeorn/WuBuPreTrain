# WuBu Swarm Wave Lane wave_13_lane_3

Wave: `wave_13`  |  Lane: 3  |  Priority mix: {"P0": 0, "P1": 10, "P2": 0}

## File locks (exclusive, conflict-free)

You may ONLY modify these paths:

- `scripts/wubu_ckpt_tool.py`
- `src/wubu_bitball.c`

Do NOT edit `Makefile`, `src/wubu_main.c`, `include/wubu_model.h`, or
`scripts/wubu_regression_eval.sh` unless that exact path is listed above.
Shared integration files are reserved for the lane that owns them in this wave;
cross-lane edits are the #1 cause of merge conflicts and are forbidden here.

## Gaps assigned to this lane

### GAP-0945 (P1, original wave 3)

- **File:** `scripts/wubu_ckpt_tool.py`
- **Weakness:** Checkpoint verification checks structure but does not recompute tensor hashes, audit metadata consistency, or detect silent truncation. The checkpoint verify, manifest, overlap, inspect path runs serially and has no parallel or cached execution mode with a measured scaling curve.
- **Fix:** Add per-tensor SHA-256, metadata cross-checks, truncation detection, and a canonical JSON certificate. Add parallel or cached execution, benchmark scaling across worker counts, and keep deterministic output ordering.
- **Metric target:** 100% detection of single-byte corruption and <= 2 s verify on a 1 GB checkpoint; >= 2.0x wall-clock speedup on 4 cores with identical outputs

### GAP-0946 (P1, original wave 3)

- **File:** `scripts/wubu_ckpt_tool.py`
- **Weakness:** Checkpoint verification checks structure but does not recompute tensor hashes, audit metadata consistency, or detect silent truncation. Memory and disk footprint of checkpoint verify, manifest, overlap, inspect is not bounded or measured, so large reports and logs can exhaust CI runners.
- **Fix:** Add per-tensor SHA-256, metadata cross-checks, truncation detection, and a canonical JSON certificate. Report and bound artifact size, stream large JSON, and enforce a disk budget.
- **Metric target:** 100% detection of single-byte corruption and <= 2 s verify on a 1 GB checkpoint; <= 50 MB artifact footprint and <= 5% overhead on a 1 GB checkpoint

### GAP-0807 (P1, original wave 4)

- **File:** `src/wubu_bitball.c`
- **Weakness:** Ternary packing supports two encodings but has no AVX-512 VBMI unpack path or per-group scale error budget. Only an f32 path exists for wubu_bitball_ternarize, wubu_bitball_absmean, wubu_bitball_pack_two_bit, wubu_bitball_pack_base3; there is no error-bounded fp16/int8/ternary or compact-encoding variant for edge deployment.
- **Fix:** Add VBMI fast unpack, per-group scales, and encode-mode selection from zero density. Add quantized or compact variants with per-row scales and measure error against the f32 or canonical oracle.
- **Metric target:** packed size <= 2.0 bits/weight and unpack throughput >= 10 GB/s; <= 2% relative error, 100% bit-exact roundtrip, and >= 1.5x throughput at reduced bytes

### GAP-0808 (P1, original wave 4)

- **File:** `src/wubu_bitball.c`
- **Weakness:** Ternary packing supports two encodings but has no AVX-512 VBMI unpack path or per-group scale error budget. Thresholds in wubu_bitball_ternarize, wubu_bitball_absmean, wubu_bitball_pack_two_bit, wubu_bitball_pack_base3 are literal constants with no WuBuConfig field, CLI parsing, or range validation.
- **Fix:** Add VBMI fast unpack, per-group scales, and encode-mode selection from zero density. Move every threshold into WuBuConfig, parse a CLI override, validate ranges, and include it in the config fingerprint.
- **Metric target:** packed size <= 2.0 bits/weight and unpack throughput >= 10 GB/s; 0 hardcoded thresholds in the audited path and 100% config/CLI roundtrip pass

### GAP-0817 (P1, original wave 4)

- **File:** `src/wubu_bitball.c`
- **Weakness:** Matrix quantization verifies only roundtrip equality, with no per-row outlier handling, calibration set, or relative-error gate. Only an f32 path exists for wubu_bitball_matrix_quantize, wubu_bitball_matrix_dequantize, wubu_bitball_matrix_verify; there is no error-bounded fp16/int8/ternary or compact-encoding variant for edge deployment.
- **Fix:** Add row-wise scales, outlier clipping, calibration, and measured error metrics. Add quantized or compact variants with per-row scales and measure error against the f32 or canonical oracle.
- **Metric target:** max relative error <= 2% and >= 8x memory reduction vs f32; <= 2% relative error, 100% bit-exact roundtrip, and >= 1.5x throughput at reduced bytes

### GAP-0818 (P1, original wave 4)

- **File:** `src/wubu_bitball.c`
- **Weakness:** Matrix quantization verifies only roundtrip equality, with no per-row outlier handling, calibration set, or relative-error gate. Thresholds in wubu_bitball_matrix_quantize, wubu_bitball_matrix_dequantize, wubu_bitball_matrix_verify are literal constants with no WuBuConfig field, CLI parsing, or range validation.
- **Fix:** Add row-wise scales, outlier clipping, calibration, and measured error metrics. Move every threshold into WuBuConfig, parse a CLI override, validate ranges, and include it in the config fingerprint.
- **Metric target:** max relative error <= 2% and >= 8x memory reduction vs f32; 0 hardcoded thresholds in the audited path and 100% config/CLI roundtrip pass

### GAP-0827 (P1, original wave 4)

- **File:** `src/wubu_bitball.c`
- **Weakness:** LUT GEMV and GEMM perform scalar table lookups per output with no tiled reuse of LUT entries or fused activation quantization. Only an f32 path exists for wubu_bitball_gemv_lut, wubu_bitball_gemm_lut, wubu_bitball_gemv_lut_act; there is no error-bounded fp16/int8/ternary or compact-encoding variant for edge deployment.
- **Fix:** Tile rows over shared LUT blocks and fuse activation quantization inside the GEMV loop. Add quantized or compact variants with per-row scales and measure error against the f32 or canonical oracle.
- **Metric target:** >= 2x LUT GEMV throughput and <= 1% output drift vs the dequantize path; <= 2% relative error, 100% bit-exact roundtrip, and >= 1.5x throughput at reduced bytes

### GAP-0828 (P1, original wave 4)

- **File:** `src/wubu_bitball.c`
- **Weakness:** LUT GEMV and GEMM perform scalar table lookups per output with no tiled reuse of LUT entries or fused activation quantization. Thresholds in wubu_bitball_gemv_lut, wubu_bitball_gemm_lut, wubu_bitball_gemv_lut_act are literal constants with no WuBuConfig field, CLI parsing, or range validation.
- **Fix:** Tile rows over shared LUT blocks and fuse activation quantization inside the GEMV loop. Move every threshold into WuBuConfig, parse a CLI override, validate ranges, and include it in the config fingerprint.
- **Metric target:** >= 2x LUT GEMV throughput and <= 1% output drift vs the dequantize path; 0 hardcoded thresholds in the audited path and 100% config/CLI roundtrip pass

### GAP-0837 (P1, original wave 4)

- **File:** `src/wubu_bitball.c`
- **Weakness:** QAT uses a fixed straight-through estimator and no latent-weight scaling schedule, so low-bit training can stall at high LR. Only an f32 path exists for wubu_bitball_ste_grad, wubu_bitball_qat_step, wubu_bitball_riemannian_retract; there is no error-bounded fp16/int8/ternary or compact-encoding variant for edge deployment.
- **Fix:** Add learnable per-row scales, STE clipping, and a curvature-aware retraction schedule. Add quantized or compact variants with per-row scales and measure error against the f32 or canonical oracle.
- **Metric target:** >= 5% lower perplexity than fixed-scale QAT after 2k steps; <= 2% relative error, 100% bit-exact roundtrip, and >= 1.5x throughput at reduced bytes

### GAP-0838 (P1, original wave 4)

- **File:** `src/wubu_bitball.c`
- **Weakness:** QAT uses a fixed straight-through estimator and no latent-weight scaling schedule, so low-bit training can stall at high LR. Thresholds in wubu_bitball_ste_grad, wubu_bitball_qat_step, wubu_bitball_riemannian_retract are literal constants with no WuBuConfig field, CLI parsing, or range validation.
- **Fix:** Add learnable per-row scales, STE clipping, and a curvature-aware retraction schedule. Move every threshold into WuBuConfig, parse a CLI override, validate ranges, and include it in the config fingerprint.
- **Metric target:** >= 5% lower perplexity than fixed-scale QAT after 2k steps; 0 hardcoded thresholds in the audited path and 100% config/CLI roundtrip pass

## Required gates (run inside this worktree)

- `make clean && make -j4 all && make -j4 fast` (0 warnings, `-Werror`)
- `make -j4 test` (100% pass)
- `make -j4 san` (ASan + UBSan + LSan, 0 leaks, 0 UB)
- `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` (100% pass)
- `python3 scripts/wubu_gap_orchestrator.py --self-test`

Commit cleanly on your branch. Do not push. Do not rewrite history.
