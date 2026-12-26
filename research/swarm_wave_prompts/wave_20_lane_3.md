# WuBu Swarm Wave Lane wave_20_lane_3

Wave: `wave_20`  |  Lane: 3  |  Priority mix: {"P0": 0, "P1": 0, "P2": 10}

## File locks (exclusive, conflict-free)

You may ONLY modify these paths:

- `src/wubu_kernels.c`

Do NOT edit `Makefile`, `src/wubu_main.c`, `include/wubu_model.h`, or
`scripts/wubu_regression_eval.sh` unless that exact path is listed above.
Shared integration files are reserved for the lane that owns them in this wave;
cross-lane edits are the #1 cause of merge conflicts and are forbidden here.

## Gaps assigned to this lane

### GAP-0019 (P2, original wave 5)

- **File:** `src/wubu_kernels.c`
- **Weakness:** GEMM has no explicit int8 VNNI or bf16 blocked micro-kernel, and tile selection is heuristic-only without measured cache blocking per ISA. The wubu_kmatmul_f32, wubu_kcached_gemm_f32, wubu_kgemm_tile_shape path emits no structured counters, so regressions in errors, cycles, or memory are invisible to scorecards.
- **Fix:** Add ISA-specific 6x16 AVX2 and 12x32 AVX-512 micro-kernels and select tiles from measured cycles. Emit per-call counters, timing, and error totals into the scorecard/history JSONL with bounded cardinality.
- **Metric target:** >= 20 GFLOP/s f32 and >= 40 GOPS int8 on a 1024x1024x1024 GEMM; 100% required JSON fields populated with <= 1% runtime overhead

### GAP-0020 (P2, original wave 5)

- **File:** `src/wubu_kernels.c`
- **Weakness:** GEMM has no explicit int8 VNNI or bf16 blocked micro-kernel, and tile selection is heuristic-only without measured cache blocking per ISA. State or configuration for wubu_kmatmul_f32, wubu_kcached_gemm_f32, wubu_kgemm_tile_shape is not serialized and replay-verified, preventing reproducible resume.
- **Fix:** Add ISA-specific 6x16 AVX2 and 12x32 AVX-512 micro-kernels and select tiles from measured cycles. Add a CRC-protected self-describing checkpoint section and replay identical inputs after reload.
- **Metric target:** >= 20 GFLOP/s f32 and >= 40 GOPS int8 on a 1024x1024x1024 GEMM; 100% bit-exact state roundtrip and 100% corrupt-CRC rejection

### GAP-0029 (P2, original wave 5)

- **File:** `src/wubu_kernels.c`
- **Weakness:** Quantized matvec dequantizes blocks inside the inner loop instead of using pre-packed VNNI width-4 layouts and integer accumulators. The wubu_kmatvec_q8_0, wubu_kmatvec_q4_k, wubu_kmatvec_fp16, wubu_kdot_q4_k path emits no structured counters, so regressions in errors, cycles, or memory are invisible to scorecards.
- **Fix:** Store weights in VNNI4 blocked layout with fused activation quantization and per-block integer accumulation. Emit per-call counters, timing, and error totals into the scorecard/history JSONL with bounded cardinality.
- **Metric target:** >= 1.8x decode tok/s vs the dequantize-then-fma path at Q4_K; 100% required JSON fields populated with <= 1% runtime overhead

### GAP-0030 (P2, original wave 5)

- **File:** `src/wubu_kernels.c`
- **Weakness:** Quantized matvec dequantizes blocks inside the inner loop instead of using pre-packed VNNI width-4 layouts and integer accumulators. State or configuration for wubu_kmatvec_q8_0, wubu_kmatvec_q4_k, wubu_kmatvec_fp16, wubu_kdot_q4_k is not serialized and replay-verified, preventing reproducible resume.
- **Fix:** Store weights in VNNI4 blocked layout with fused activation quantization and per-block integer accumulation. Add a CRC-protected self-describing checkpoint section and replay identical inputs after reload.
- **Metric target:** >= 1.8x decode tok/s vs the dequantize-then-fma path at Q4_K; 100% bit-exact state roundtrip and 100% corrupt-CRC rejection

### GAP-0039 (P2, original wave 5)

- **File:** `src/wubu_kernels.c`
- **Weakness:** Hyperbolic fused kernels recompute conformal factors and norms in separate passes, and no fused add-plus-norm2-plus-exp path exists. The wubu_kmobius_add_f32, wubu_kmobius_add_norm2_f32, wubu_kparallel_transport_f32, wubu_kexp_map_zero_f32 path emits no structured counters, so regressions in errors, cycles, or memory are invisible to scorecards.
- **Fix:** Add a single-pass fused Mobius add, norm2, and exp kernel that keeps intermediate norms in registers. Emit per-call counters, timing, and error totals into the scorecard/history JSONL with bounded cardinality.
- **Metric target:** >= 2.5x speedup on d=1024 Mobius add with max abs error <= 1e-5; 100% required JSON fields populated with <= 1% runtime overhead

### GAP-0040 (P2, original wave 5)

- **File:** `src/wubu_kernels.c`
- **Weakness:** Hyperbolic fused kernels recompute conformal factors and norms in separate passes, and no fused add-plus-norm2-plus-exp path exists. State or configuration for wubu_kmobius_add_f32, wubu_kmobius_add_norm2_f32, wubu_kparallel_transport_f32, wubu_kexp_map_zero_f32 is not serialized and replay-verified, preventing reproducible resume.
- **Fix:** Add a single-pass fused Mobius add, norm2, and exp kernel that keeps intermediate norms in registers. Add a CRC-protected self-describing checkpoint section and replay identical inputs after reload.
- **Metric target:** >= 2.5x speedup on d=1024 Mobius add with max abs error <= 1e-5; 100% bit-exact state roundtrip and 100% corrupt-CRC rejection

### GAP-0049 (P2, original wave 5)

- **File:** `src/wubu_kernels.c`
- **Weakness:** RMSNorm and SwiGLU fusion covers only forward, and the backward path re-reads activations instead of reusing cached norm statistics. The wubu_krmsnorm_f32, wubu_kfused_rmsnorm_swiglu_f32, wubu_kswiglu_bwd_f32 path emits no structured counters, so regressions in errors, cycles, or memory are invisible to scorecards.
- **Fix:** Add fused RMSNorm-SwiGLU forward and backward with saved reciprocal RMS, gate/up reuse, and vectorized sigmoid. Emit per-call counters, timing, and error totals into the scorecard/history JSONL with bounded cardinality.
- **Metric target:** >= 1.6x fwd+bwd throughput and max relative gradient error <= 1e-4; 100% required JSON fields populated with <= 1% runtime overhead

### GAP-0050 (P2, original wave 5)

- **File:** `src/wubu_kernels.c`
- **Weakness:** RMSNorm and SwiGLU fusion covers only forward, and the backward path re-reads activations instead of reusing cached norm statistics. State or configuration for wubu_krmsnorm_f32, wubu_kfused_rmsnorm_swiglu_f32, wubu_kswiglu_bwd_f32 is not serialized and replay-verified, preventing reproducible resume.
- **Fix:** Add fused RMSNorm-SwiGLU forward and backward with saved reciprocal RMS, gate/up reuse, and vectorized sigmoid. Add a CRC-protected self-describing checkpoint section and replay identical inputs after reload.
- **Metric target:** >= 1.6x fwd+bwd throughput and max relative gradient error <= 1e-4; 100% bit-exact state roundtrip and 100% corrupt-CRC rejection

### GAP-0859 (P2, original wave 5)

- **File:** `src/wubu_kernels.c`
- **Weakness:** Quantized block encoders compute scales in scalar loops and do not validate block alignment or NaN inputs. The wubu_kquantize_q8_0, wubu_kquantize_q4_k, wubu_kdequantize_q4_k, wubu_kdot_q4_k path emits no structured counters, so regressions in errors, cycles, or memory are invisible to scorecards.
- **Fix:** Vectorize block scale computation and quantization, validate alignment, and return structured errors on non-finite input. Emit per-call counters, timing, and error totals into the scorecard/history JSONL with bounded cardinality.
- **Metric target:** >= 3x quantization throughput and 0 non-finite output on NaN input; 100% required JSON fields populated with <= 1% runtime overhead

### GAP-0860 (P2, original wave 5)

- **File:** `src/wubu_kernels.c`
- **Weakness:** Quantized block encoders compute scales in scalar loops and do not validate block alignment or NaN inputs. State or configuration for wubu_kquantize_q8_0, wubu_kquantize_q4_k, wubu_kdequantize_q4_k, wubu_kdot_q4_k is not serialized and replay-verified, preventing reproducible resume.
- **Fix:** Vectorize block scale computation and quantization, validate alignment, and return structured errors on non-finite input. Add a CRC-protected self-describing checkpoint section and replay identical inputs after reload.
- **Metric target:** >= 3x quantization throughput and 0 non-finite output on NaN input; 100% bit-exact state roundtrip and 100% corrupt-CRC rejection

## Required gates (run inside this worktree)

- `make clean && make -j4 all && make -j4 fast` (0 warnings, `-Werror`)
- `make -j4 test` (100% pass)
- `make -j4 san` (ASan + UBSan + LSan, 0 leaks, 0 UB)
- `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` (100% pass)
- `python3 scripts/wubu_gap_orchestrator.py --self-test`

Commit cleanly on your branch. Do not push. Do not rewrite history.
