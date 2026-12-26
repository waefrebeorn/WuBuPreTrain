# WuBu Swarm Wave Lane wave_03_lane_1

Wave: `wave_03`  |  Lane: 1  |  Priority mix: {"P0": 10, "P1": 0, "P2": 0}

## File locks (exclusive, conflict-free)

You may ONLY modify these paths:

- `src/wubu_kernels.c`

Do NOT edit `Makefile`, `src/wubu_main.c`, `include/wubu_model.h`, or
`scripts/wubu_regression_eval.sh` unless that exact path is listed above.
Shared integration files are reserved for the lane that owns them in this wave;
cross-lane edits are the #1 cause of merge conflicts and are forbidden here.

## Gaps assigned to this lane

### GAP-0001 (P0, original wave 1)

- **File:** `src/wubu_kernels.c`
- **Weakness:** Core reductions and axpy pay per-call dispatch overhead and scalar tails, and there is no fused three-vector kernel for attention score normalization. Boundary coverage for wubu_kdot_f32, wubu_kaxpy_f32, wubu_knorm2_f32 is missing for empty, singleton, unaligned, non-multiple-width, and capacity-limit inputs.
- **Fix:** Add a fused dot-axpy-norm micro-kernel with runtime ISA selection and hoisted dispatch state. Add explicit boundary cases and scalar fallbacks for each edge shape, returning deterministic error codes.
- **Metric target:** >= 8 GB/s single-core memory bandwidth on 1M-element f32 vectors; all 1,000 boundary and fuzz lengths handled with 0 memory faults and 100% pass

### GAP-0002 (P0, original wave 1)

- **File:** `src/wubu_kernels.c`
- **Weakness:** Core reductions and axpy pay per-call dispatch overhead and scalar tails, and there is no fused three-vector kernel for attention score normalization. No finite-value, norm, or epsilon guard exists around wubu_kdot_f32, wubu_kaxpy_f32, wubu_knorm2_f32 at curvature and scale extremes, so NaN/Inf can propagate silently.
- **Fix:** Add a fused dot-axpy-norm micro-kernel with runtime ISA selection and hoisted dispatch state. Add finite checks, config-derived norm clamps, epsilon floors, and early structured errors.
- **Metric target:** >= 8 GB/s single-core memory bandwidth on 1M-element f32 vectors; 0 NaN/Inf over 10,000 randomized extreme-scale inputs and max_bn2 <= 0.999

### GAP-0011 (P0, original wave 1)

- **File:** `src/wubu_kernels.c`
- **Weakness:** GEMM has no explicit int8 VNNI or bf16 blocked micro-kernel, and tile selection is heuristic-only without measured cache blocking per ISA. Boundary coverage for wubu_kmatmul_f32, wubu_kcached_gemm_f32, wubu_kgemm_tile_shape is missing for empty, singleton, unaligned, non-multiple-width, and capacity-limit inputs.
- **Fix:** Add ISA-specific 6x16 AVX2 and 12x32 AVX-512 micro-kernels and select tiles from measured cycles. Add explicit boundary cases and scalar fallbacks for each edge shape, returning deterministic error codes.
- **Metric target:** >= 20 GFLOP/s f32 and >= 40 GOPS int8 on a 1024x1024x1024 GEMM; all 1,000 boundary and fuzz lengths handled with 0 memory faults and 100% pass

### GAP-0012 (P0, original wave 1)

- **File:** `src/wubu_kernels.c`
- **Weakness:** GEMM has no explicit int8 VNNI or bf16 blocked micro-kernel, and tile selection is heuristic-only without measured cache blocking per ISA. No finite-value, norm, or epsilon guard exists around wubu_kmatmul_f32, wubu_kcached_gemm_f32, wubu_kgemm_tile_shape at curvature and scale extremes, so NaN/Inf can propagate silently.
- **Fix:** Add ISA-specific 6x16 AVX2 and 12x32 AVX-512 micro-kernels and select tiles from measured cycles. Add finite checks, config-derived norm clamps, epsilon floors, and early structured errors.
- **Metric target:** >= 20 GFLOP/s f32 and >= 40 GOPS int8 on a 1024x1024x1024 GEMM; 0 NaN/Inf over 10,000 randomized extreme-scale inputs and max_bn2 <= 0.999

### GAP-0021 (P0, original wave 1)

- **File:** `src/wubu_kernels.c`
- **Weakness:** Quantized matvec dequantizes blocks inside the inner loop instead of using pre-packed VNNI width-4 layouts and integer accumulators. Boundary coverage for wubu_kmatvec_q8_0, wubu_kmatvec_q4_k, wubu_kmatvec_fp16, wubu_kdot_q4_k is missing for empty, singleton, unaligned, non-multiple-width, and capacity-limit inputs.
- **Fix:** Store weights in VNNI4 blocked layout with fused activation quantization and per-block integer accumulation. Add explicit boundary cases and scalar fallbacks for each edge shape, returning deterministic error codes.
- **Metric target:** >= 1.8x decode tok/s vs the dequantize-then-fma path at Q4_K; all 1,000 boundary and fuzz lengths handled with 0 memory faults and 100% pass

### GAP-0022 (P0, original wave 1)

- **File:** `src/wubu_kernels.c`
- **Weakness:** Quantized matvec dequantizes blocks inside the inner loop instead of using pre-packed VNNI width-4 layouts and integer accumulators. No finite-value, norm, or epsilon guard exists around wubu_kmatvec_q8_0, wubu_kmatvec_q4_k, wubu_kmatvec_fp16, wubu_kdot_q4_k at curvature and scale extremes, so NaN/Inf can propagate silently.
- **Fix:** Store weights in VNNI4 blocked layout with fused activation quantization and per-block integer accumulation. Add finite checks, config-derived norm clamps, epsilon floors, and early structured errors.
- **Metric target:** >= 1.8x decode tok/s vs the dequantize-then-fma path at Q4_K; 0 NaN/Inf over 10,000 randomized extreme-scale inputs and max_bn2 <= 0.999

### GAP-0031 (P0, original wave 1)

- **File:** `src/wubu_kernels.c`
- **Weakness:** Hyperbolic fused kernels recompute conformal factors and norms in separate passes, and no fused add-plus-norm2-plus-exp path exists. Boundary coverage for wubu_kmobius_add_f32, wubu_kmobius_add_norm2_f32, wubu_kparallel_transport_f32, wubu_kexp_map_zero_f32 is missing for empty, singleton, unaligned, non-multiple-width, and capacity-limit inputs.
- **Fix:** Add a single-pass fused Mobius add, norm2, and exp kernel that keeps intermediate norms in registers. Add explicit boundary cases and scalar fallbacks for each edge shape, returning deterministic error codes.
- **Metric target:** >= 2.5x speedup on d=1024 Mobius add with max abs error <= 1e-5; all 1,000 boundary and fuzz lengths handled with 0 memory faults and 100% pass

### GAP-0032 (P0, original wave 1)

- **File:** `src/wubu_kernels.c`
- **Weakness:** Hyperbolic fused kernels recompute conformal factors and norms in separate passes, and no fused add-plus-norm2-plus-exp path exists. No finite-value, norm, or epsilon guard exists around wubu_kmobius_add_f32, wubu_kmobius_add_norm2_f32, wubu_kparallel_transport_f32, wubu_kexp_map_zero_f32 at curvature and scale extremes, so NaN/Inf can propagate silently.
- **Fix:** Add a single-pass fused Mobius add, norm2, and exp kernel that keeps intermediate norms in registers. Add finite checks, config-derived norm clamps, epsilon floors, and early structured errors.
- **Metric target:** >= 2.5x speedup on d=1024 Mobius add with max abs error <= 1e-5; 0 NaN/Inf over 10,000 randomized extreme-scale inputs and max_bn2 <= 0.999

### GAP-0041 (P0, original wave 1)

- **File:** `src/wubu_kernels.c`
- **Weakness:** RMSNorm and SwiGLU fusion covers only forward, and the backward path re-reads activations instead of reusing cached norm statistics. Boundary coverage for wubu_krmsnorm_f32, wubu_kfused_rmsnorm_swiglu_f32, wubu_kswiglu_bwd_f32 is missing for empty, singleton, unaligned, non-multiple-width, and capacity-limit inputs.
- **Fix:** Add fused RMSNorm-SwiGLU forward and backward with saved reciprocal RMS, gate/up reuse, and vectorized sigmoid. Add explicit boundary cases and scalar fallbacks for each edge shape, returning deterministic error codes.
- **Metric target:** >= 1.6x fwd+bwd throughput and max relative gradient error <= 1e-4; all 1,000 boundary and fuzz lengths handled with 0 memory faults and 100% pass

### GAP-0042 (P0, original wave 1)

- **File:** `src/wubu_kernels.c`
- **Weakness:** RMSNorm and SwiGLU fusion covers only forward, and the backward path re-reads activations instead of reusing cached norm statistics. No finite-value, norm, or epsilon guard exists around wubu_krmsnorm_f32, wubu_kfused_rmsnorm_swiglu_f32, wubu_kswiglu_bwd_f32 at curvature and scale extremes, so NaN/Inf can propagate silently.
- **Fix:** Add fused RMSNorm-SwiGLU forward and backward with saved reciprocal RMS, gate/up reuse, and vectorized sigmoid. Add finite checks, config-derived norm clamps, epsilon floors, and early structured errors.
- **Metric target:** >= 1.6x fwd+bwd throughput and max relative gradient error <= 1e-4; 0 NaN/Inf over 10,000 randomized extreme-scale inputs and max_bn2 <= 0.999

## Required gates (run inside this worktree)

- `make clean && make -j4 all && make -j4 fast` (0 warnings, `-Werror`)
- `make -j4 test` (100% pass)
- `make -j4 san` (ASan + UBSan + LSan, 0 leaks, 0 UB)
- `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` (100% pass)
- `python3 scripts/wubu_gap_orchestrator.py --self-test`

Commit cleanly on your branch. Do not push. Do not rewrite history.
