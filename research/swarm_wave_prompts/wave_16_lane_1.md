# WuBu Swarm Wave Lane wave_16_lane_1

Wave: `wave_16`  |  Lane: 1  |  Priority mix: {"P0": 0, "P1": 10, "P2": 0}

## File locks (exclusive, conflict-free)

You may ONLY modify these paths:

- `src/wubu_model.c`

Do NOT edit `Makefile`, `src/wubu_main.c`, `include/wubu_model.h`, or
`scripts/wubu_regression_eval.sh` unless that exact path is listed above.
Shared integration files are reserved for the lane that owns them in this wave;
cross-lane edits are the #1 cause of merge conflicts and are forbidden here.

## Gaps assigned to this lane

### GAP-0585 (P1, original wave 3)

- **File:** `src/wubu_model.c`
- **Weakness:** Generation paths duplicate stop-token, seed, and cache handling, and streaming has no backpressure or cancellation contract. The wubu_generate, wubu_generate_stream, wubu_generate_speculative sampling and verification hot path is scalar with no SIMD probability scan, batched request loop, or measured scaling.
- **Fix:** Unify decoding behind one state machine with cancellation tokens, bounded output queues, and consistent stop criteria. Add SIMD logit scan, batched sampling, and measured multi-request scaling.
- **Metric target:** <= 2% overhead vs direct loop, 100% cancellation within 50 ms, and 0 leaks; >= 2x tokens/s at batch 8 with identical samples for fixed seeds

### GAP-0586 (P1, original wave 3)

- **File:** `src/wubu_model.c`
- **Weakness:** Generation paths duplicate stop-token, seed, and cache handling, and streaming has no backpressure or cancellation contract. The wubu_generate, wubu_generate_stream, wubu_generate_speculative search and decoding path allocates per-token workspaces and duplicates logit buffers instead of reusing a bounded arena.
- **Fix:** Unify decoding behind one state machine with cancellation tokens, bounded output queues, and consistent stop criteria. Use a caller-provided decoding arena, reuse logit scratch, and bound queue depth.
- **Metric target:** <= 2% overhead vs direct loop, 100% cancellation within 50 ms, and 0 leaks; >= 30% lower peak RSS at 8 concurrent requests

### GAP-0875 (P1, original wave 3)

- **File:** `src/wubu_model.c`
- **Weakness:** Checkpoint serialization is monolithic and does not include quantization metadata or streaming mmap tensor offsets. The wubu_save, wubu_load, wubu_load_mmap, wubu_load_with_config hot path remains scalar with no runtime AVX2/AVX-512 dispatch or blocked reduction.
- **Fix:** Add per-tensor mmap offsets, quantization descriptors, and CRC-verified section tables. Add AVX2 and AVX-512 kernels behind runtime ISA dispatch, keep a scalar oracle, and block loops for cache reuse.
- **Metric target:** <= 50 ms open-to-first-token on a 1 GB checkpoint and 100% CRC verification; >= 2.0x throughput vs current scalar path on a representative 4M-element workload

### GAP-0876 (P1, original wave 3)

- **File:** `src/wubu_model.c`
- **Weakness:** Checkpoint serialization is monolithic and does not include quantization metadata or streaming mmap tensor offsets. The wubu_save, wubu_load, wubu_load_mmap, wubu_load_with_config path repeatedly reads unpacked, unaligned buffers and allocates scratch per call, increasing cache misses and RSS.
- **Fix:** Add per-tensor mmap offsets, quantization descriptors, and CRC-verified section tables. Pack operands into 64-byte-aligned tiled buffers, hoist invariants, and use caller-provided bounded scratch.
- **Metric target:** <= 50 ms open-to-first-token on a 1 GB checkpoint and 100% CRC verification; >= 30% lower peak RSS and >= 1.5x cache efficiency on a 4096-token batch

### GAP-0097 (P1, original wave 4)

- **File:** `src/wubu_model.c`
- **Weakness:** The decoder hot loop performs per-layer float-to-double conversions and separate attention/FFN passes without fusing residual and norm traffic. Only an f32 path exists for wubu_seq_forward_backward, wubu_seq_logits, wubu_seq_forward_backward_loops; there is no error-bounded fp16/int8/ternary or compact-encoding variant for edge deployment.
- **Fix:** Hoist precision conversions out of the token loop and fuse residual plus RMSNorm plus matvec reads for hot shapes. Add quantized or compact variants with per-row scales and measure error against the f32 or canonical oracle.
- **Metric target:** >= 2.0M tok/s forward in the fast build and >= 1.3x end-to-end decode throughput; <= 2% relative error, 100% bit-exact roundtrip, and >= 1.5x throughput at reduced bytes

### GAP-0098 (P1, original wave 4)

- **File:** `src/wubu_model.c`
- **Weakness:** The decoder hot loop performs per-layer float-to-double conversions and separate attention/FFN passes without fusing residual and norm traffic. Thresholds in wubu_seq_forward_backward, wubu_seq_logits, wubu_seq_forward_backward_loops are literal constants with no WuBuConfig field, CLI parsing, or range validation.
- **Fix:** Hoist precision conversions out of the token loop and fuse residual plus RMSNorm plus matvec reads for hot shapes. Move every threshold into WuBuConfig, parse a CLI override, validate ranges, and include it in the config fingerprint.
- **Metric target:** >= 2.0M tok/s forward in the fast build and >= 1.3x end-to-end decode throughput; 0 hardcoded thresholds in the audited path and 100% config/CLI roundtrip pass

### GAP-0187 (P1, original wave 4)

- **File:** `src/wubu_model.c`
- **Weakness:** Loop curvature gradients and best-validation tracking have no deterministic seed isolation, so replaying a step can produce different curvature telemetry. Only an f32 path exists for wubu_seq_forward_backward_loops, wubu_update_best_val; there is no error-bounded fp16/int8/ternary or compact-encoding variant for edge deployment.
- **Fix:** Isolate loop RNG streams and store per-step curvature and gradient metrics with checkpointed best state. Add quantized or compact variants with per-row scales and measure error against the f32 or canonical oracle.
- **Metric target:** bit-identical replay for 100 steps and 0 best-checkpoint regressions; <= 2% relative error, 100% bit-exact roundtrip, and >= 1.5x throughput at reduced bytes

### GAP-0188 (P1, original wave 4)

- **File:** `src/wubu_model.c`
- **Weakness:** Loop curvature gradients and best-validation tracking have no deterministic seed isolation, so replaying a step can produce different curvature telemetry. Thresholds in wubu_seq_forward_backward_loops, wubu_update_best_val are literal constants with no WuBuConfig field, CLI parsing, or range validation.
- **Fix:** Isolate loop RNG streams and store per-step curvature and gradient metrics with checkpointed best state. Move every threshold into WuBuConfig, parse a CLI override, validate ranges, and include it in the config fingerprint.
- **Metric target:** bit-identical replay for 100 steps and 0 best-checkpoint regressions; 0 hardcoded thresholds in the audited path and 100% config/CLI roundtrip pass

### GAP-0587 (P1, original wave 4)

- **File:** `src/wubu_model.c`
- **Weakness:** Generation paths duplicate stop-token, seed, and cache handling, and streaming has no backpressure or cancellation contract. The wubu_generate, wubu_generate_stream, wubu_generate_speculative decoding path keeps f32 logits and KV caches only, with no fp16 or quantized low-memory variant for edge decoding.
- **Fix:** Unify decoding behind one state machine with cancellation tokens, bounded output queues, and consistent stop criteria. Add fp16 logits and KV paths with max error bounds and a fallback to f32.
- **Metric target:** <= 2% overhead vs direct loop, 100% cancellation within 50 ms, and 0 leaks; >= 2x KV memory reduction with <= 0.5% top-1 divergence

### GAP-0588 (P1, original wave 4)

- **File:** `src/wubu_model.c`
- **Weakness:** Generation paths duplicate stop-token, seed, and cache handling, and streaming has no backpressure or cancellation contract. Thresholds in wubu_generate, wubu_generate_stream, wubu_generate_speculative are literal constants with no WuBuConfig field, CLI parsing, or range validation.
- **Fix:** Unify decoding behind one state machine with cancellation tokens, bounded output queues, and consistent stop criteria. Move every threshold into WuBuConfig, parse a CLI override, validate ranges, and include it in the config fingerprint.
- **Metric target:** <= 2% overhead vs direct loop, 100% cancellation within 50 ms, and 0 leaks; 0 hardcoded thresholds in the audited path and 100% config/CLI roundtrip pass

## Required gates (run inside this worktree)

- `make clean && make -j4 all && make -j4 fast` (0 warnings, `-Werror`)
- `make -j4 test` (100% pass)
- `make -j4 san` (ASan + UBSan + LSan, 0 leaks, 0 UB)
- `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` (100% pass)
- `python3 scripts/wubu_gap_orchestrator.py --self-test`

Commit cleanly on your branch. Do not push. Do not rewrite history.
