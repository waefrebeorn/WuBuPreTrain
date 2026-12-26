# WuBu Swarm Wave Lane wave_12_lane_3

Wave: `wave_12`  |  Lane: 3  |  Priority mix: {"P0": 0, "P1": 10, "P2": 0}

## File locks (exclusive, conflict-free)

You may ONLY modify these paths:

- `scripts/wubu_ckpt_tool.py`
- `src/wubu_bitball.c`

Do NOT edit `Makefile`, `src/wubu_main.c`, `include/wubu_model.h`, or
`scripts/wubu_regression_eval.sh` unless that exact path is listed above.
Shared integration files are reserved for the lane that owns them in this wave;
cross-lane edits are the #1 cause of merge conflicts and are forbidden here.

## Gaps assigned to this lane

### GAP-0815 (P1, original wave 3)

- **File:** `src/wubu_bitball.c`
- **Weakness:** Matrix quantization verifies only roundtrip equality, with no per-row outlier handling, calibration set, or relative-error gate. The wubu_bitball_matrix_quantize, wubu_bitball_matrix_dequantize, wubu_bitball_matrix_verify hot path remains scalar with no runtime AVX2/AVX-512 dispatch or blocked reduction.
- **Fix:** Add row-wise scales, outlier clipping, calibration, and measured error metrics. Add AVX2 and AVX-512 kernels behind runtime ISA dispatch, keep a scalar oracle, and block loops for cache reuse.
- **Metric target:** max relative error <= 2% and >= 8x memory reduction vs f32; >= 2.0x throughput vs current scalar path on a representative 4M-element workload

### GAP-0816 (P1, original wave 3)

- **File:** `src/wubu_bitball.c`
- **Weakness:** Matrix quantization verifies only roundtrip equality, with no per-row outlier handling, calibration set, or relative-error gate. The wubu_bitball_matrix_quantize, wubu_bitball_matrix_dequantize, wubu_bitball_matrix_verify path repeatedly reads unpacked, unaligned buffers and allocates scratch per call, increasing cache misses and RSS.
- **Fix:** Add row-wise scales, outlier clipping, calibration, and measured error metrics. Pack operands into 64-byte-aligned tiled buffers, hoist invariants, and use caller-provided bounded scratch.
- **Metric target:** max relative error <= 2% and >= 8x memory reduction vs f32; >= 30% lower peak RSS and >= 1.5x cache efficiency on a 4096-token batch

### GAP-0825 (P1, original wave 3)

- **File:** `src/wubu_bitball.c`
- **Weakness:** LUT GEMV and GEMM perform scalar table lookups per output with no tiled reuse of LUT entries or fused activation quantization. The wubu_bitball_gemv_lut, wubu_bitball_gemm_lut, wubu_bitball_gemv_lut_act hot path remains scalar with no runtime AVX2/AVX-512 dispatch or blocked reduction.
- **Fix:** Tile rows over shared LUT blocks and fuse activation quantization inside the GEMV loop. Add AVX2 and AVX-512 kernels behind runtime ISA dispatch, keep a scalar oracle, and block loops for cache reuse.
- **Metric target:** >= 2x LUT GEMV throughput and <= 1% output drift vs the dequantize path; >= 2.0x throughput vs current scalar path on a representative 4M-element workload

### GAP-0826 (P1, original wave 3)

- **File:** `src/wubu_bitball.c`
- **Weakness:** LUT GEMV and GEMM perform scalar table lookups per output with no tiled reuse of LUT entries or fused activation quantization. The wubu_bitball_gemv_lut, wubu_bitball_gemm_lut, wubu_bitball_gemv_lut_act path repeatedly reads unpacked, unaligned buffers and allocates scratch per call, increasing cache misses and RSS.
- **Fix:** Tile rows over shared LUT blocks and fuse activation quantization inside the GEMV loop. Pack operands into 64-byte-aligned tiled buffers, hoist invariants, and use caller-provided bounded scratch.
- **Metric target:** >= 2x LUT GEMV throughput and <= 1% output drift vs the dequantize path; >= 30% lower peak RSS and >= 1.5x cache efficiency on a 4096-token batch

### GAP-0835 (P1, original wave 3)

- **File:** `src/wubu_bitball.c`
- **Weakness:** QAT uses a fixed straight-through estimator and no latent-weight scaling schedule, so low-bit training can stall at high LR. The wubu_bitball_ste_grad, wubu_bitball_qat_step, wubu_bitball_riemannian_retract hot path remains scalar with no runtime AVX2/AVX-512 dispatch or blocked reduction.
- **Fix:** Add learnable per-row scales, STE clipping, and a curvature-aware retraction schedule. Add AVX2 and AVX-512 kernels behind runtime ISA dispatch, keep a scalar oracle, and block loops for cache reuse.
- **Metric target:** >= 5% lower perplexity than fixed-scale QAT after 2k steps; >= 2.0x throughput vs current scalar path on a representative 4M-element workload

### GAP-0836 (P1, original wave 3)

- **File:** `src/wubu_bitball.c`
- **Weakness:** QAT uses a fixed straight-through estimator and no latent-weight scaling schedule, so low-bit training can stall at high LR. The wubu_bitball_ste_grad, wubu_bitball_qat_step, wubu_bitball_riemannian_retract path repeatedly reads unpacked, unaligned buffers and allocates scratch per call, increasing cache misses and RSS.
- **Fix:** Add learnable per-row scales, STE clipping, and a curvature-aware retraction schedule. Pack operands into 64-byte-aligned tiled buffers, hoist invariants, and use caller-provided bounded scratch.
- **Metric target:** >= 5% lower perplexity than fixed-scale QAT after 2k steps; >= 30% lower peak RSS and >= 1.5x cache efficiency on a 4096-token batch

### GAP-0845 (P1, original wave 3)

- **File:** `src/wubu_bitball.c`
- **Weakness:** Activation quantization is statically configured and precision planning ignores observed activation-range drift. The wubu_bitball_act_init, wubu_bitball_act_quantize, wubu_bitball_act_dequantize, wubu_bitball_precision_plan hot path remains scalar with no runtime AVX2/AVX-512 dispatch or blocked reduction.
- **Fix:** Add runtime range calibration, a per-layer precision plan, and f32 fallback for outlier layers. Add AVX2 and AVX-512 kernels behind runtime ISA dispatch, keep a scalar oracle, and block loops for cache reuse.
- **Metric target:** activation SNR >= 30 dB and 0 layer-level accuracy drop > 1%; >= 2.0x throughput vs current scalar path on a representative 4M-element workload

### GAP-0846 (P1, original wave 3)

- **File:** `src/wubu_bitball.c`
- **Weakness:** Activation quantization is statically configured and precision planning ignores observed activation-range drift. The wubu_bitball_act_init, wubu_bitball_act_quantize, wubu_bitball_act_dequantize, wubu_bitball_precision_plan path repeatedly reads unpacked, unaligned buffers and allocates scratch per call, increasing cache misses and RSS.
- **Fix:** Add runtime range calibration, a per-layer precision plan, and f32 fallback for outlier layers. Pack operands into 64-byte-aligned tiled buffers, hoist invariants, and use caller-provided bounded scratch.
- **Metric target:** activation SNR >= 30 dB and 0 layer-level accuracy drop > 1%; >= 30% lower peak RSS and >= 1.5x cache efficiency on a 4096-token batch

### GAP-0895 (P1, original wave 3)

- **File:** `scripts/wubu_ckpt_tool.py, src/wubu_bitball.c`
- **Weakness:** Checkpoint tooling can verify and inspect but cannot export quantized edge bundles or validate conversion equivalence. The checkpoint verify, inspect, and quantized export path hot path remains scalar with no runtime AVX2/AVX-512 dispatch or blocked reduction.
- **Fix:** Add BitBall export and import commands with roundtrip equivalence checks and manifest signing. Add AVX2 and AVX-512 kernels behind runtime ISA dispatch, keep a scalar oracle, and block loops for cache reuse.
- **Metric target:** export plus verify passes 100% and <= 50 ms verification for a 100 MB bundle; >= 2.0x throughput vs current scalar path on a representative 4M-element workload

### GAP-0896 (P1, original wave 3)

- **File:** `scripts/wubu_ckpt_tool.py, src/wubu_bitball.c`
- **Weakness:** Checkpoint tooling can verify and inspect but cannot export quantized edge bundles or validate conversion equivalence. The checkpoint verify, inspect, and quantized export path path repeatedly reads unpacked, unaligned buffers and allocates scratch per call, increasing cache misses and RSS.
- **Fix:** Add BitBall export and import commands with roundtrip equivalence checks and manifest signing. Pack operands into 64-byte-aligned tiled buffers, hoist invariants, and use caller-provided bounded scratch.
- **Metric target:** export plus verify passes 100% and <= 50 ms verification for a 100 MB bundle; >= 30% lower peak RSS and >= 1.5x cache efficiency on a 4096-token batch

## Required gates (run inside this worktree)

- `make clean && make -j4 all && make -j4 fast` (0 warnings, `-Werror`)
- `make -j4 test` (100% pass)
- `make -j4 san` (ASan + UBSan + LSan, 0 leaks, 0 UB)
- `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` (100% pass)
- `python3 scripts/wubu_gap_orchestrator.py --self-test`

Commit cleanly on your branch. Do not push. Do not rewrite history.
