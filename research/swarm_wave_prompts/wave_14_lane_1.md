# WuBu Swarm Wave Lane wave_14_lane_1

Wave: `wave_14`  |  Lane: 1  |  Priority mix: {"P0": 0, "P1": 10, "P2": 0}

## File locks (exclusive, conflict-free)

You may ONLY modify these paths:

- `src/wubu_kernels.c`

Do NOT edit `Makefile`, `src/wubu_main.c`, `include/wubu_model.h`, or
`scripts/wubu_regression_eval.sh` unless that exact path is listed above.
Shared integration files are reserved for the lane that owns them in this wave;
cross-lane edits are the #1 cause of merge conflicts and are forbidden here.

## Gaps assigned to this lane

### GAP-0035 (P1, original wave 3)

- **File:** `src/wubu_kernels.c`
- **Weakness:** Hyperbolic fused kernels recompute conformal factors and norms in separate passes, and no fused add-plus-norm2-plus-exp path exists. The wubu_kmobius_add_f32, wubu_kmobius_add_norm2_f32, wubu_kparallel_transport_f32, wubu_kexp_map_zero_f32 hot path remains scalar with no runtime AVX2/AVX-512 dispatch or blocked reduction.
- **Fix:** Add a single-pass fused Mobius add, norm2, and exp kernel that keeps intermediate norms in registers. Add AVX2 and AVX-512 kernels behind runtime ISA dispatch, keep a scalar oracle, and block loops for cache reuse.
- **Metric target:** >= 2.5x speedup on d=1024 Mobius add with max abs error <= 1e-5; >= 2.0x throughput vs current scalar path on a representative 4M-element workload

### GAP-0036 (P1, original wave 3)

- **File:** `src/wubu_kernels.c`
- **Weakness:** Hyperbolic fused kernels recompute conformal factors and norms in separate passes, and no fused add-plus-norm2-plus-exp path exists. The wubu_kmobius_add_f32, wubu_kmobius_add_norm2_f32, wubu_kparallel_transport_f32, wubu_kexp_map_zero_f32 path repeatedly reads unpacked, unaligned buffers and allocates scratch per call, increasing cache misses and RSS.
- **Fix:** Add a single-pass fused Mobius add, norm2, and exp kernel that keeps intermediate norms in registers. Pack operands into 64-byte-aligned tiled buffers, hoist invariants, and use caller-provided bounded scratch.
- **Metric target:** >= 2.5x speedup on d=1024 Mobius add with max abs error <= 1e-5; >= 30% lower peak RSS and >= 1.5x cache efficiency on a 4096-token batch

### GAP-0045 (P1, original wave 3)

- **File:** `src/wubu_kernels.c`
- **Weakness:** RMSNorm and SwiGLU fusion covers only forward, and the backward path re-reads activations instead of reusing cached norm statistics. The wubu_krmsnorm_f32, wubu_kfused_rmsnorm_swiglu_f32, wubu_kswiglu_bwd_f32 hot path remains scalar with no runtime AVX2/AVX-512 dispatch or blocked reduction.
- **Fix:** Add fused RMSNorm-SwiGLU forward and backward with saved reciprocal RMS, gate/up reuse, and vectorized sigmoid. Add AVX2 and AVX-512 kernels behind runtime ISA dispatch, keep a scalar oracle, and block loops for cache reuse.
- **Metric target:** >= 1.6x fwd+bwd throughput and max relative gradient error <= 1e-4; >= 2.0x throughput vs current scalar path on a representative 4M-element workload

### GAP-0046 (P1, original wave 3)

- **File:** `src/wubu_kernels.c`
- **Weakness:** RMSNorm and SwiGLU fusion covers only forward, and the backward path re-reads activations instead of reusing cached norm statistics. The wubu_krmsnorm_f32, wubu_kfused_rmsnorm_swiglu_f32, wubu_kswiglu_bwd_f32 path repeatedly reads unpacked, unaligned buffers and allocates scratch per call, increasing cache misses and RSS.
- **Fix:** Add fused RMSNorm-SwiGLU forward and backward with saved reciprocal RMS, gate/up reuse, and vectorized sigmoid. Pack operands into 64-byte-aligned tiled buffers, hoist invariants, and use caller-provided bounded scratch.
- **Metric target:** >= 1.6x fwd+bwd throughput and max relative gradient error <= 1e-4; >= 30% lower peak RSS and >= 1.5x cache efficiency on a 4096-token batch

### GAP-0855 (P1, original wave 3)

- **File:** `src/wubu_kernels.c`
- **Weakness:** Quantized block encoders compute scales in scalar loops and do not validate block alignment or NaN inputs. The wubu_kquantize_q8_0, wubu_kquantize_q4_k, wubu_kdequantize_q4_k, wubu_kdot_q4_k hot path remains scalar with no runtime AVX2/AVX-512 dispatch or blocked reduction.
- **Fix:** Vectorize block scale computation and quantization, validate alignment, and return structured errors on non-finite input. Add AVX2 and AVX-512 kernels behind runtime ISA dispatch, keep a scalar oracle, and block loops for cache reuse.
- **Metric target:** >= 3x quantization throughput and 0 non-finite output on NaN input; >= 2.0x throughput vs current scalar path on a representative 4M-element workload

### GAP-0856 (P1, original wave 3)

- **File:** `src/wubu_kernels.c`
- **Weakness:** Quantized block encoders compute scales in scalar loops and do not validate block alignment or NaN inputs. The wubu_kquantize_q8_0, wubu_kquantize_q4_k, wubu_kdequantize_q4_k, wubu_kdot_q4_k path repeatedly reads unpacked, unaligned buffers and allocates scratch per call, increasing cache misses and RSS.
- **Fix:** Vectorize block scale computation and quantization, validate alignment, and return structured errors on non-finite input. Pack operands into 64-byte-aligned tiled buffers, hoist invariants, and use caller-provided bounded scratch.
- **Metric target:** >= 3x quantization throughput and 0 non-finite output on NaN input; >= 30% lower peak RSS and >= 1.5x cache efficiency on a 4096-token batch

### GAP-0007 (P1, original wave 4)

- **File:** `src/wubu_kernels.c`
- **Weakness:** Core reductions and axpy pay per-call dispatch overhead and scalar tails, and there is no fused three-vector kernel for attention score normalization. Only an f32 path exists for wubu_kdot_f32, wubu_kaxpy_f32, wubu_knorm2_f32; there is no error-bounded fp16/int8/ternary or compact-encoding variant for edge deployment.
- **Fix:** Add a fused dot-axpy-norm micro-kernel with runtime ISA selection and hoisted dispatch state. Add quantized or compact variants with per-row scales and measure error against the f32 or canonical oracle.
- **Metric target:** >= 8 GB/s single-core memory bandwidth on 1M-element f32 vectors; <= 2% relative error, 100% bit-exact roundtrip, and >= 1.5x throughput at reduced bytes

### GAP-0008 (P1, original wave 4)

- **File:** `src/wubu_kernels.c`
- **Weakness:** Core reductions and axpy pay per-call dispatch overhead and scalar tails, and there is no fused three-vector kernel for attention score normalization. Thresholds in wubu_kdot_f32, wubu_kaxpy_f32, wubu_knorm2_f32 are literal constants with no WuBuConfig field, CLI parsing, or range validation.
- **Fix:** Add a fused dot-axpy-norm micro-kernel with runtime ISA selection and hoisted dispatch state. Move every threshold into WuBuConfig, parse a CLI override, validate ranges, and include it in the config fingerprint.
- **Metric target:** >= 8 GB/s single-core memory bandwidth on 1M-element f32 vectors; 0 hardcoded thresholds in the audited path and 100% config/CLI roundtrip pass

### GAP-0017 (P1, original wave 4)

- **File:** `src/wubu_kernels.c`
- **Weakness:** GEMM has no explicit int8 VNNI or bf16 blocked micro-kernel, and tile selection is heuristic-only without measured cache blocking per ISA. Only an f32 path exists for wubu_kmatmul_f32, wubu_kcached_gemm_f32, wubu_kgemm_tile_shape; there is no error-bounded fp16/int8/ternary or compact-encoding variant for edge deployment.
- **Fix:** Add ISA-specific 6x16 AVX2 and 12x32 AVX-512 micro-kernels and select tiles from measured cycles. Add quantized or compact variants with per-row scales and measure error against the f32 or canonical oracle.
- **Metric target:** >= 20 GFLOP/s f32 and >= 40 GOPS int8 on a 1024x1024x1024 GEMM; <= 2% relative error, 100% bit-exact roundtrip, and >= 1.5x throughput at reduced bytes

### GAP-0018 (P1, original wave 4)

- **File:** `src/wubu_kernels.c`
- **Weakness:** GEMM has no explicit int8 VNNI or bf16 blocked micro-kernel, and tile selection is heuristic-only without measured cache blocking per ISA. Thresholds in wubu_kmatmul_f32, wubu_kcached_gemm_f32, wubu_kgemm_tile_shape are literal constants with no WuBuConfig field, CLI parsing, or range validation.
- **Fix:** Add ISA-specific 6x16 AVX2 and 12x32 AVX-512 micro-kernels and select tiles from measured cycles. Move every threshold into WuBuConfig, parse a CLI override, validate ranges, and include it in the config fingerprint.
- **Metric target:** >= 20 GFLOP/s f32 and >= 40 GOPS int8 on a 1024x1024x1024 GEMM; 0 hardcoded thresholds in the audited path and 100% config/CLI roundtrip pass

## Required gates (run inside this worktree)

- `make clean && make -j4 all && make -j4 fast` (0 warnings, `-Werror`)
- `make -j4 test` (100% pass)
- `make -j4 san` (ASan + UBSan + LSan, 0 leaks, 0 UB)
- `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` (100% pass)
- `python3 scripts/wubu_gap_orchestrator.py --self-test`

Commit cleanly on your branch. Do not push. Do not rewrite history.
