# WuBu Swarm Wave Lane wave_04_lane_3

Wave: `wave_04`  |  Lane: 3  |  Priority mix: {"P0": 10, "P1": 0, "P2": 0}

## File locks (exclusive, conflict-free)

You may ONLY modify these paths:

- `src/wubu_kernels.c`

Do NOT edit `Makefile`, `src/wubu_main.c`, `include/wubu_model.h`, or
`scripts/wubu_regression_eval.sh` unless that exact path is listed above.
Shared integration files are reserved for the lane that owns them in this wave;
cross-lane edits are the #1 cause of merge conflicts and are forbidden here.

## Gaps assigned to this lane

### GAP-0851 (P0, original wave 1)

- **File:** `src/wubu_kernels.c`
- **Weakness:** Quantized block encoders compute scales in scalar loops and do not validate block alignment or NaN inputs. Boundary coverage for wubu_kquantize_q8_0, wubu_kquantize_q4_k, wubu_kdequantize_q4_k, wubu_kdot_q4_k is missing for empty, singleton, unaligned, non-multiple-width, and capacity-limit inputs.
- **Fix:** Vectorize block scale computation and quantization, validate alignment, and return structured errors on non-finite input. Add explicit boundary cases and scalar fallbacks for each edge shape, returning deterministic error codes.
- **Metric target:** >= 3x quantization throughput and 0 non-finite output on NaN input; all 1,000 boundary and fuzz lengths handled with 0 memory faults and 100% pass

### GAP-0852 (P0, original wave 1)

- **File:** `src/wubu_kernels.c`
- **Weakness:** Quantized block encoders compute scales in scalar loops and do not validate block alignment or NaN inputs. No finite-value, norm, or epsilon guard exists around wubu_kquantize_q8_0, wubu_kquantize_q4_k, wubu_kdequantize_q4_k, wubu_kdot_q4_k at curvature and scale extremes, so NaN/Inf can propagate silently.
- **Fix:** Vectorize block scale computation and quantization, validate alignment, and return structured errors on non-finite input. Add finite checks, config-derived norm clamps, epsilon floors, and early structured errors.
- **Metric target:** >= 3x quantization throughput and 0 non-finite output on NaN input; 0 NaN/Inf over 10,000 randomized extreme-scale inputs and max_bn2 <= 0.999

### GAP-0003 (P0, original wave 2)

- **File:** `src/wubu_kernels.c`
- **Weakness:** Core reductions and axpy pay per-call dispatch overhead and scalar tails, and there is no fused three-vector kernel for attention score normalization. There is no independent differential or brute-force oracle for wubu_kdot_f32, wubu_kaxpy_f32, wubu_knorm2_f32, so silent drift from the reference math is undetected.
- **Fix:** Add a fused dot-axpy-norm micro-kernel with runtime ISA selection and hoisted dispatch state. Add finite-difference or brute-force reference tests for wubu_kdot_f32, wubu_kaxpy_f32, wubu_knorm2_f32 over multiple seeds with tolerance assertions.
- **Metric target:** >= 8 GB/s single-core memory bandwidth on 1M-element f32 vectors; max relative error <= 1e-4 for numeric paths and exact match 100% for discrete paths

### GAP-0004 (P0, original wave 2)

- **File:** `src/wubu_kernels.c`
- **Weakness:** Core reductions and axpy pay per-call dispatch overhead and scalar tails, and there is no fused three-vector kernel for attention score normalization. No deterministic malformed-input fuzz or regression fixture is wired into the gate for wubu_kdot_f32, wubu_kaxpy_f32, wubu_knorm2_f32.
- **Fix:** Add a fused dot-axpy-norm micro-kernel with runtime ISA selection and hoisted dispatch state. Add a deterministic fuzz corpus and fast regression fixture for wubu_kdot_f32, wubu_kaxpy_f32, wubu_knorm2_f32 to scripts/wubu_regression_eval.sh.
- **Metric target:** >= 8 GB/s single-core memory bandwidth on 1M-element f32 vectors; fuzz and regression gate 100% pass in <= 2 s per suite with 0 leaks or sanitizer findings

### GAP-0013 (P0, original wave 2)

- **File:** `src/wubu_kernels.c`
- **Weakness:** GEMM has no explicit int8 VNNI or bf16 blocked micro-kernel, and tile selection is heuristic-only without measured cache blocking per ISA. There is no independent differential or brute-force oracle for wubu_kmatmul_f32, wubu_kcached_gemm_f32, wubu_kgemm_tile_shape, so silent drift from the reference math is undetected.
- **Fix:** Add ISA-specific 6x16 AVX2 and 12x32 AVX-512 micro-kernels and select tiles from measured cycles. Add finite-difference or brute-force reference tests for wubu_kmatmul_f32, wubu_kcached_gemm_f32, wubu_kgemm_tile_shape over multiple seeds with tolerance assertions.
- **Metric target:** >= 20 GFLOP/s f32 and >= 40 GOPS int8 on a 1024x1024x1024 GEMM; max relative error <= 1e-4 for numeric paths and exact match 100% for discrete paths

### GAP-0014 (P0, original wave 2)

- **File:** `src/wubu_kernels.c`
- **Weakness:** GEMM has no explicit int8 VNNI or bf16 blocked micro-kernel, and tile selection is heuristic-only without measured cache blocking per ISA. No deterministic malformed-input fuzz or regression fixture is wired into the gate for wubu_kmatmul_f32, wubu_kcached_gemm_f32, wubu_kgemm_tile_shape.
- **Fix:** Add ISA-specific 6x16 AVX2 and 12x32 AVX-512 micro-kernels and select tiles from measured cycles. Add a deterministic fuzz corpus and fast regression fixture for wubu_kmatmul_f32, wubu_kcached_gemm_f32, wubu_kgemm_tile_shape to scripts/wubu_regression_eval.sh.
- **Metric target:** >= 20 GFLOP/s f32 and >= 40 GOPS int8 on a 1024x1024x1024 GEMM; fuzz and regression gate 100% pass in <= 2 s per suite with 0 leaks or sanitizer findings

### GAP-0023 (P0, original wave 2)

- **File:** `src/wubu_kernels.c`
- **Weakness:** Quantized matvec dequantizes blocks inside the inner loop instead of using pre-packed VNNI width-4 layouts and integer accumulators. There is no independent differential or brute-force oracle for wubu_kmatvec_q8_0, wubu_kmatvec_q4_k, wubu_kmatvec_fp16, wubu_kdot_q4_k, so silent drift from the reference math is undetected.
- **Fix:** Store weights in VNNI4 blocked layout with fused activation quantization and per-block integer accumulation. Add finite-difference or brute-force reference tests for wubu_kmatvec_q8_0, wubu_kmatvec_q4_k, wubu_kmatvec_fp16, wubu_kdot_q4_k over multiple seeds with tolerance assertions.
- **Metric target:** >= 1.8x decode tok/s vs the dequantize-then-fma path at Q4_K; max relative error <= 1e-4 for numeric paths and exact match 100% for discrete paths

### GAP-0024 (P0, original wave 2)

- **File:** `src/wubu_kernels.c`
- **Weakness:** Quantized matvec dequantizes blocks inside the inner loop instead of using pre-packed VNNI width-4 layouts and integer accumulators. No deterministic malformed-input fuzz or regression fixture is wired into the gate for wubu_kmatvec_q8_0, wubu_kmatvec_q4_k, wubu_kmatvec_fp16, wubu_kdot_q4_k.
- **Fix:** Store weights in VNNI4 blocked layout with fused activation quantization and per-block integer accumulation. Add a deterministic fuzz corpus and fast regression fixture for wubu_kmatvec_q8_0, wubu_kmatvec_q4_k, wubu_kmatvec_fp16, wubu_kdot_q4_k to scripts/wubu_regression_eval.sh.
- **Metric target:** >= 1.8x decode tok/s vs the dequantize-then-fma path at Q4_K; fuzz and regression gate 100% pass in <= 2 s per suite with 0 leaks or sanitizer findings

### GAP-0033 (P0, original wave 2)

- **File:** `src/wubu_kernels.c`
- **Weakness:** Hyperbolic fused kernels recompute conformal factors and norms in separate passes, and no fused add-plus-norm2-plus-exp path exists. There is no independent differential or brute-force oracle for wubu_kmobius_add_f32, wubu_kmobius_add_norm2_f32, wubu_kparallel_transport_f32, wubu_kexp_map_zero_f32, so silent drift from the reference math is undetected.
- **Fix:** Add a single-pass fused Mobius add, norm2, and exp kernel that keeps intermediate norms in registers. Add finite-difference or brute-force reference tests for wubu_kmobius_add_f32, wubu_kmobius_add_norm2_f32, wubu_kparallel_transport_f32, wubu_kexp_map_zero_f32 over multiple seeds with tolerance assertions.
- **Metric target:** >= 2.5x speedup on d=1024 Mobius add with max abs error <= 1e-5; max relative error <= 1e-4 for numeric paths and exact match 100% for discrete paths

### GAP-0034 (P0, original wave 2)

- **File:** `src/wubu_kernels.c`
- **Weakness:** Hyperbolic fused kernels recompute conformal factors and norms in separate passes, and no fused add-plus-norm2-plus-exp path exists. No deterministic malformed-input fuzz or regression fixture is wired into the gate for wubu_kmobius_add_f32, wubu_kmobius_add_norm2_f32, wubu_kparallel_transport_f32, wubu_kexp_map_zero_f32.
- **Fix:** Add a single-pass fused Mobius add, norm2, and exp kernel that keeps intermediate norms in registers. Add a deterministic fuzz corpus and fast regression fixture for wubu_kmobius_add_f32, wubu_kmobius_add_norm2_f32, wubu_kparallel_transport_f32, wubu_kexp_map_zero_f32 to scripts/wubu_regression_eval.sh.
- **Metric target:** >= 2.5x speedup on d=1024 Mobius add with max abs error <= 1e-5; fuzz and regression gate 100% pass in <= 2 s per suite with 0 leaks or sanitizer findings

## Required gates (run inside this worktree)

- `make clean && make -j4 all && make -j4 fast` (0 warnings, `-Werror`)
- `make -j4 test` (100% pass)
- `make -j4 san` (ASan + UBSan + LSan, 0 leaks, 0 UB)
- `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` (100% pass)
- `python3 scripts/wubu_gap_orchestrator.py --self-test`

Commit cleanly on your branch. Do not push. Do not rewrite history.
