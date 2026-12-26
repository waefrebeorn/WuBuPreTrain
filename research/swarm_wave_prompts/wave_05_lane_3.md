# WuBu Swarm Wave Lane wave_05_lane_3

Wave: `wave_05`  |  Lane: 3  |  Priority mix: {"P0": 4, "P1": 6, "P2": 0}

## File locks (exclusive, conflict-free)

You may ONLY modify these paths:

- `src/wubu_kernels.c`

Do NOT edit `Makefile`, `src/wubu_main.c`, `include/wubu_model.h`, or
`scripts/wubu_regression_eval.sh` unless that exact path is listed above.
Shared integration files are reserved for the lane that owns them in this wave;
cross-lane edits are the #1 cause of merge conflicts and are forbidden here.

## Gaps assigned to this lane

### GAP-0043 (P0, original wave 2)

- **File:** `src/wubu_kernels.c`
- **Weakness:** RMSNorm and SwiGLU fusion covers only forward, and the backward path re-reads activations instead of reusing cached norm statistics. There is no independent differential or brute-force oracle for wubu_krmsnorm_f32, wubu_kfused_rmsnorm_swiglu_f32, wubu_kswiglu_bwd_f32, so silent drift from the reference math is undetected.
- **Fix:** Add fused RMSNorm-SwiGLU forward and backward with saved reciprocal RMS, gate/up reuse, and vectorized sigmoid. Add finite-difference or brute-force reference tests for wubu_krmsnorm_f32, wubu_kfused_rmsnorm_swiglu_f32, wubu_kswiglu_bwd_f32 over multiple seeds with tolerance assertions.
- **Metric target:** >= 1.6x fwd+bwd throughput and max relative gradient error <= 1e-4; max relative error <= 1e-4 for numeric paths and exact match 100% for discrete paths

### GAP-0044 (P0, original wave 2)

- **File:** `src/wubu_kernels.c`
- **Weakness:** RMSNorm and SwiGLU fusion covers only forward, and the backward path re-reads activations instead of reusing cached norm statistics. No deterministic malformed-input fuzz or regression fixture is wired into the gate for wubu_krmsnorm_f32, wubu_kfused_rmsnorm_swiglu_f32, wubu_kswiglu_bwd_f32.
- **Fix:** Add fused RMSNorm-SwiGLU forward and backward with saved reciprocal RMS, gate/up reuse, and vectorized sigmoid. Add a deterministic fuzz corpus and fast regression fixture for wubu_krmsnorm_f32, wubu_kfused_rmsnorm_swiglu_f32, wubu_kswiglu_bwd_f32 to scripts/wubu_regression_eval.sh.
- **Metric target:** >= 1.6x fwd+bwd throughput and max relative gradient error <= 1e-4; fuzz and regression gate 100% pass in <= 2 s per suite with 0 leaks or sanitizer findings

### GAP-0853 (P0, original wave 2)

- **File:** `src/wubu_kernels.c`
- **Weakness:** Quantized block encoders compute scales in scalar loops and do not validate block alignment or NaN inputs. There is no independent differential or brute-force oracle for wubu_kquantize_q8_0, wubu_kquantize_q4_k, wubu_kdequantize_q4_k, wubu_kdot_q4_k, so silent drift from the reference math is undetected.
- **Fix:** Vectorize block scale computation and quantization, validate alignment, and return structured errors on non-finite input. Add finite-difference or brute-force reference tests for wubu_kquantize_q8_0, wubu_kquantize_q4_k, wubu_kdequantize_q4_k, wubu_kdot_q4_k over multiple seeds with tolerance assertions.
- **Metric target:** >= 3x quantization throughput and 0 non-finite output on NaN input; max relative error <= 1e-4 for numeric paths and exact match 100% for discrete paths

### GAP-0854 (P0, original wave 2)

- **File:** `src/wubu_kernels.c`
- **Weakness:** Quantized block encoders compute scales in scalar loops and do not validate block alignment or NaN inputs. No deterministic malformed-input fuzz or regression fixture is wired into the gate for wubu_kquantize_q8_0, wubu_kquantize_q4_k, wubu_kdequantize_q4_k, wubu_kdot_q4_k.
- **Fix:** Vectorize block scale computation and quantization, validate alignment, and return structured errors on non-finite input. Add a deterministic fuzz corpus and fast regression fixture for wubu_kquantize_q8_0, wubu_kquantize_q4_k, wubu_kdequantize_q4_k, wubu_kdot_q4_k to scripts/wubu_regression_eval.sh.
- **Metric target:** >= 3x quantization throughput and 0 non-finite output on NaN input; fuzz and regression gate 100% pass in <= 2 s per suite with 0 leaks or sanitizer findings

### GAP-0005 (P1, original wave 3)

- **File:** `src/wubu_kernels.c`
- **Weakness:** Core reductions and axpy pay per-call dispatch overhead and scalar tails, and there is no fused three-vector kernel for attention score normalization. The wubu_kdot_f32, wubu_kaxpy_f32, wubu_knorm2_f32 hot path remains scalar with no runtime AVX2/AVX-512 dispatch or blocked reduction.
- **Fix:** Add a fused dot-axpy-norm micro-kernel with runtime ISA selection and hoisted dispatch state. Add AVX2 and AVX-512 kernels behind runtime ISA dispatch, keep a scalar oracle, and block loops for cache reuse.
- **Metric target:** >= 8 GB/s single-core memory bandwidth on 1M-element f32 vectors; >= 2.0x throughput vs current scalar path on a representative 4M-element workload

### GAP-0006 (P1, original wave 3)

- **File:** `src/wubu_kernels.c`
- **Weakness:** Core reductions and axpy pay per-call dispatch overhead and scalar tails, and there is no fused three-vector kernel for attention score normalization. The wubu_kdot_f32, wubu_kaxpy_f32, wubu_knorm2_f32 path repeatedly reads unpacked, unaligned buffers and allocates scratch per call, increasing cache misses and RSS.
- **Fix:** Add a fused dot-axpy-norm micro-kernel with runtime ISA selection and hoisted dispatch state. Pack operands into 64-byte-aligned tiled buffers, hoist invariants, and use caller-provided bounded scratch.
- **Metric target:** >= 8 GB/s single-core memory bandwidth on 1M-element f32 vectors; >= 30% lower peak RSS and >= 1.5x cache efficiency on a 4096-token batch

### GAP-0015 (P1, original wave 3)

- **File:** `src/wubu_kernels.c`
- **Weakness:** GEMM has no explicit int8 VNNI or bf16 blocked micro-kernel, and tile selection is heuristic-only without measured cache blocking per ISA. The wubu_kmatmul_f32, wubu_kcached_gemm_f32, wubu_kgemm_tile_shape hot path remains scalar with no runtime AVX2/AVX-512 dispatch or blocked reduction.
- **Fix:** Add ISA-specific 6x16 AVX2 and 12x32 AVX-512 micro-kernels and select tiles from measured cycles. Add AVX2 and AVX-512 kernels behind runtime ISA dispatch, keep a scalar oracle, and block loops for cache reuse.
- **Metric target:** >= 20 GFLOP/s f32 and >= 40 GOPS int8 on a 1024x1024x1024 GEMM; >= 2.0x throughput vs current scalar path on a representative 4M-element workload

### GAP-0016 (P1, original wave 3)

- **File:** `src/wubu_kernels.c`
- **Weakness:** GEMM has no explicit int8 VNNI or bf16 blocked micro-kernel, and tile selection is heuristic-only without measured cache blocking per ISA. The wubu_kmatmul_f32, wubu_kcached_gemm_f32, wubu_kgemm_tile_shape path repeatedly reads unpacked, unaligned buffers and allocates scratch per call, increasing cache misses and RSS.
- **Fix:** Add ISA-specific 6x16 AVX2 and 12x32 AVX-512 micro-kernels and select tiles from measured cycles. Pack operands into 64-byte-aligned tiled buffers, hoist invariants, and use caller-provided bounded scratch.
- **Metric target:** >= 20 GFLOP/s f32 and >= 40 GOPS int8 on a 1024x1024x1024 GEMM; >= 30% lower peak RSS and >= 1.5x cache efficiency on a 4096-token batch

### GAP-0025 (P1, original wave 3)

- **File:** `src/wubu_kernels.c`
- **Weakness:** Quantized matvec dequantizes blocks inside the inner loop instead of using pre-packed VNNI width-4 layouts and integer accumulators. The wubu_kmatvec_q8_0, wubu_kmatvec_q4_k, wubu_kmatvec_fp16, wubu_kdot_q4_k hot path remains scalar with no runtime AVX2/AVX-512 dispatch or blocked reduction.
- **Fix:** Store weights in VNNI4 blocked layout with fused activation quantization and per-block integer accumulation. Add AVX2 and AVX-512 kernels behind runtime ISA dispatch, keep a scalar oracle, and block loops for cache reuse.
- **Metric target:** >= 1.8x decode tok/s vs the dequantize-then-fma path at Q4_K; >= 2.0x throughput vs current scalar path on a representative 4M-element workload

### GAP-0026 (P1, original wave 3)

- **File:** `src/wubu_kernels.c`
- **Weakness:** Quantized matvec dequantizes blocks inside the inner loop instead of using pre-packed VNNI width-4 layouts and integer accumulators. The wubu_kmatvec_q8_0, wubu_kmatvec_q4_k, wubu_kmatvec_fp16, wubu_kdot_q4_k path repeatedly reads unpacked, unaligned buffers and allocates scratch per call, increasing cache misses and RSS.
- **Fix:** Store weights in VNNI4 blocked layout with fused activation quantization and per-block integer accumulation. Pack operands into 64-byte-aligned tiled buffers, hoist invariants, and use caller-provided bounded scratch.
- **Metric target:** >= 1.8x decode tok/s vs the dequantize-then-fma path at Q4_K; >= 30% lower peak RSS and >= 1.5x cache efficiency on a 4096-token batch

## Required gates (run inside this worktree)

- `make clean && make -j4 all && make -j4 fast` (0 warnings, `-Werror`)
- `make -j4 test` (100% pass)
- `make -j4 san` (ASan + UBSan + LSan, 0 leaks, 0 UB)
- `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` (100% pass)
- `python3 scripts/wubu_gap_orchestrator.py --self-test`

Commit cleanly on your branch. Do not push. Do not rewrite history.
