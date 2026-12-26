# WuBu Swarm Wave Lane wave_15_lane_4

Wave: `wave_15`  |  Lane: 4  |  Priority mix: {"P0": 0, "P1": 8, "P2": 2}

## File locks (exclusive, conflict-free)

You may ONLY modify these paths:

- `src/wubu_kernels.c`

Do NOT edit `Makefile`, `src/wubu_main.c`, `include/wubu_model.h`, or
`scripts/wubu_regression_eval.sh` unless that exact path is listed above.
Shared integration files are reserved for the lane that owns them in this wave;
cross-lane edits are the #1 cause of merge conflicts and are forbidden here.

## Gaps assigned to this lane

### GAP-0027 (P1, original wave 4)

- **File:** `src/wubu_kernels.c`
- **Weakness:** Quantized matvec dequantizes blocks inside the inner loop instead of using pre-packed VNNI width-4 layouts and integer accumulators. Only an f32 path exists for wubu_kmatvec_q8_0, wubu_kmatvec_q4_k, wubu_kmatvec_fp16, wubu_kdot_q4_k; there is no error-bounded fp16/int8/ternary or compact-encoding variant for edge deployment.
- **Fix:** Store weights in VNNI4 blocked layout with fused activation quantization and per-block integer accumulation. Add quantized or compact variants with per-row scales and measure error against the f32 or canonical oracle.
- **Metric target:** >= 1.8x decode tok/s vs the dequantize-then-fma path at Q4_K; <= 2% relative error, 100% bit-exact roundtrip, and >= 1.5x throughput at reduced bytes

### GAP-0028 (P1, original wave 4)

- **File:** `src/wubu_kernels.c`
- **Weakness:** Quantized matvec dequantizes blocks inside the inner loop instead of using pre-packed VNNI width-4 layouts and integer accumulators. Thresholds in wubu_kmatvec_q8_0, wubu_kmatvec_q4_k, wubu_kmatvec_fp16, wubu_kdot_q4_k are literal constants with no WuBuConfig field, CLI parsing, or range validation.
- **Fix:** Store weights in VNNI4 blocked layout with fused activation quantization and per-block integer accumulation. Move every threshold into WuBuConfig, parse a CLI override, validate ranges, and include it in the config fingerprint.
- **Metric target:** >= 1.8x decode tok/s vs the dequantize-then-fma path at Q4_K; 0 hardcoded thresholds in the audited path and 100% config/CLI roundtrip pass

### GAP-0037 (P1, original wave 4)

- **File:** `src/wubu_kernels.c`
- **Weakness:** Hyperbolic fused kernels recompute conformal factors and norms in separate passes, and no fused add-plus-norm2-plus-exp path exists. Only an f32 path exists for wubu_kmobius_add_f32, wubu_kmobius_add_norm2_f32, wubu_kparallel_transport_f32, wubu_kexp_map_zero_f32; there is no error-bounded fp16/int8/ternary or compact-encoding variant for edge deployment.
- **Fix:** Add a single-pass fused Mobius add, norm2, and exp kernel that keeps intermediate norms in registers. Add quantized or compact variants with per-row scales and measure error against the f32 or canonical oracle.
- **Metric target:** >= 2.5x speedup on d=1024 Mobius add with max abs error <= 1e-5; <= 2% relative error, 100% bit-exact roundtrip, and >= 1.5x throughput at reduced bytes

### GAP-0038 (P1, original wave 4)

- **File:** `src/wubu_kernels.c`
- **Weakness:** Hyperbolic fused kernels recompute conformal factors and norms in separate passes, and no fused add-plus-norm2-plus-exp path exists. Thresholds in wubu_kmobius_add_f32, wubu_kmobius_add_norm2_f32, wubu_kparallel_transport_f32, wubu_kexp_map_zero_f32 are literal constants with no WuBuConfig field, CLI parsing, or range validation.
- **Fix:** Add a single-pass fused Mobius add, norm2, and exp kernel that keeps intermediate norms in registers. Move every threshold into WuBuConfig, parse a CLI override, validate ranges, and include it in the config fingerprint.
- **Metric target:** >= 2.5x speedup on d=1024 Mobius add with max abs error <= 1e-5; 0 hardcoded thresholds in the audited path and 100% config/CLI roundtrip pass

### GAP-0047 (P1, original wave 4)

- **File:** `src/wubu_kernels.c`
- **Weakness:** RMSNorm and SwiGLU fusion covers only forward, and the backward path re-reads activations instead of reusing cached norm statistics. Only an f32 path exists for wubu_krmsnorm_f32, wubu_kfused_rmsnorm_swiglu_f32, wubu_kswiglu_bwd_f32; there is no error-bounded fp16/int8/ternary or compact-encoding variant for edge deployment.
- **Fix:** Add fused RMSNorm-SwiGLU forward and backward with saved reciprocal RMS, gate/up reuse, and vectorized sigmoid. Add quantized or compact variants with per-row scales and measure error against the f32 or canonical oracle.
- **Metric target:** >= 1.6x fwd+bwd throughput and max relative gradient error <= 1e-4; <= 2% relative error, 100% bit-exact roundtrip, and >= 1.5x throughput at reduced bytes

### GAP-0048 (P1, original wave 4)

- **File:** `src/wubu_kernels.c`
- **Weakness:** RMSNorm and SwiGLU fusion covers only forward, and the backward path re-reads activations instead of reusing cached norm statistics. Thresholds in wubu_krmsnorm_f32, wubu_kfused_rmsnorm_swiglu_f32, wubu_kswiglu_bwd_f32 are literal constants with no WuBuConfig field, CLI parsing, or range validation.
- **Fix:** Add fused RMSNorm-SwiGLU forward and backward with saved reciprocal RMS, gate/up reuse, and vectorized sigmoid. Move every threshold into WuBuConfig, parse a CLI override, validate ranges, and include it in the config fingerprint.
- **Metric target:** >= 1.6x fwd+bwd throughput and max relative gradient error <= 1e-4; 0 hardcoded thresholds in the audited path and 100% config/CLI roundtrip pass

### GAP-0857 (P1, original wave 4)

- **File:** `src/wubu_kernels.c`
- **Weakness:** Quantized block encoders compute scales in scalar loops and do not validate block alignment or NaN inputs. Only an f32 path exists for wubu_kquantize_q8_0, wubu_kquantize_q4_k, wubu_kdequantize_q4_k, wubu_kdot_q4_k; there is no error-bounded fp16/int8/ternary or compact-encoding variant for edge deployment.
- **Fix:** Vectorize block scale computation and quantization, validate alignment, and return structured errors on non-finite input. Add quantized or compact variants with per-row scales and measure error against the f32 or canonical oracle.
- **Metric target:** >= 3x quantization throughput and 0 non-finite output on NaN input; <= 2% relative error, 100% bit-exact roundtrip, and >= 1.5x throughput at reduced bytes

### GAP-0858 (P1, original wave 4)

- **File:** `src/wubu_kernels.c`
- **Weakness:** Quantized block encoders compute scales in scalar loops and do not validate block alignment or NaN inputs. Thresholds in wubu_kquantize_q8_0, wubu_kquantize_q4_k, wubu_kdequantize_q4_k, wubu_kdot_q4_k are literal constants with no WuBuConfig field, CLI parsing, or range validation.
- **Fix:** Vectorize block scale computation and quantization, validate alignment, and return structured errors on non-finite input. Move every threshold into WuBuConfig, parse a CLI override, validate ranges, and include it in the config fingerprint.
- **Metric target:** >= 3x quantization throughput and 0 non-finite output on NaN input; 0 hardcoded thresholds in the audited path and 100% config/CLI roundtrip pass

### GAP-0009 (P2, original wave 5)

- **File:** `src/wubu_kernels.c`
- **Weakness:** Core reductions and axpy pay per-call dispatch overhead and scalar tails, and there is no fused three-vector kernel for attention score normalization. The wubu_kdot_f32, wubu_kaxpy_f32, wubu_knorm2_f32 path emits no structured counters, so regressions in errors, cycles, or memory are invisible to scorecards.
- **Fix:** Add a fused dot-axpy-norm micro-kernel with runtime ISA selection and hoisted dispatch state. Emit per-call counters, timing, and error totals into the scorecard/history JSONL with bounded cardinality.
- **Metric target:** >= 8 GB/s single-core memory bandwidth on 1M-element f32 vectors; 100% required JSON fields populated with <= 1% runtime overhead

### GAP-0010 (P2, original wave 5)

- **File:** `src/wubu_kernels.c`
- **Weakness:** Core reductions and axpy pay per-call dispatch overhead and scalar tails, and there is no fused three-vector kernel for attention score normalization. State or configuration for wubu_kdot_f32, wubu_kaxpy_f32, wubu_knorm2_f32 is not serialized and replay-verified, preventing reproducible resume.
- **Fix:** Add a fused dot-axpy-norm micro-kernel with runtime ISA selection and hoisted dispatch state. Add a CRC-protected self-describing checkpoint section and replay identical inputs after reload.
- **Metric target:** >= 8 GB/s single-core memory bandwidth on 1M-element f32 vectors; 100% bit-exact state roundtrip and 100% corrupt-CRC rejection

## Required gates (run inside this worktree)

- `make clean && make -j4 all && make -j4 fast` (0 warnings, `-Werror`)
- `make -j4 test` (100% pass)
- `make -j4 san` (ASan + UBSan + LSan, 0 leaks, 0 UB)
- `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` (100% pass)
- `python3 scripts/wubu_gap_orchestrator.py --self-test`

Commit cleanly on your branch. Do not push. Do not rewrite history.
