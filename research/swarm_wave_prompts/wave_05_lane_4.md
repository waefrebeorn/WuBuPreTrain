# WuBu Swarm Wave Lane wave_05_lane_4

Wave: `wave_05`  |  Lane: 4  |  Priority mix: {"P0": 10, "P1": 0, "P2": 0}

## File locks (exclusive, conflict-free)

You may ONLY modify these paths:

- `src/wubu_model.c`

Do NOT edit `Makefile`, `src/wubu_main.c`, `include/wubu_model.h`, or
`scripts/wubu_regression_eval.sh` unless that exact path is listed above.
Shared integration files are reserved for the lane that owns them in this wave;
cross-lane edits are the #1 cause of merge conflicts and are forbidden here.

## Gaps assigned to this lane

### GAP-0091 (P0, original wave 1)

- **File:** `src/wubu_model.c`
- **Weakness:** The decoder hot loop performs per-layer float-to-double conversions and separate attention/FFN passes without fusing residual and norm traffic. Boundary coverage for wubu_seq_forward_backward, wubu_seq_logits, wubu_seq_forward_backward_loops is missing for empty, singleton, unaligned, non-multiple-width, and capacity-limit inputs.
- **Fix:** Hoist precision conversions out of the token loop and fuse residual plus RMSNorm plus matvec reads for hot shapes. Add explicit boundary cases and scalar fallbacks for each edge shape, returning deterministic error codes.
- **Metric target:** >= 2.0M tok/s forward in the fast build and >= 1.3x end-to-end decode throughput; all 1,000 boundary and fuzz lengths handled with 0 memory faults and 100% pass

### GAP-0092 (P0, original wave 1)

- **File:** `src/wubu_model.c`
- **Weakness:** The decoder hot loop performs per-layer float-to-double conversions and separate attention/FFN passes without fusing residual and norm traffic. No finite-value, norm, or epsilon guard exists around wubu_seq_forward_backward, wubu_seq_logits, wubu_seq_forward_backward_loops at curvature and scale extremes, so NaN/Inf can propagate silently.
- **Fix:** Hoist precision conversions out of the token loop and fuse residual plus RMSNorm plus matvec reads for hot shapes. Add finite checks, config-derived norm clamps, epsilon floors, and early structured errors.
- **Metric target:** >= 2.0M tok/s forward in the fast build and >= 1.3x end-to-end decode throughput; 0 NaN/Inf over 10,000 randomized extreme-scale inputs and max_bn2 <= 0.999

### GAP-0181 (P0, original wave 1)

- **File:** `src/wubu_model.c`
- **Weakness:** Loop curvature gradients and best-validation tracking have no deterministic seed isolation, so replaying a step can produce different curvature telemetry. Boundary coverage for wubu_seq_forward_backward_loops, wubu_update_best_val is missing for empty, singleton, unaligned, non-multiple-width, and capacity-limit inputs.
- **Fix:** Isolate loop RNG streams and store per-step curvature and gradient metrics with checkpointed best state. Add explicit boundary cases and scalar fallbacks for each edge shape, returning deterministic error codes.
- **Metric target:** bit-identical replay for 100 steps and 0 best-checkpoint regressions; all 1,000 boundary and fuzz lengths handled with 0 memory faults and 100% pass

### GAP-0182 (P0, original wave 1)

- **File:** `src/wubu_model.c`
- **Weakness:** Loop curvature gradients and best-validation tracking have no deterministic seed isolation, so replaying a step can produce different curvature telemetry. No finite-value, norm, or epsilon guard exists around wubu_seq_forward_backward_loops, wubu_update_best_val at curvature and scale extremes, so NaN/Inf can propagate silently.
- **Fix:** Isolate loop RNG streams and store per-step curvature and gradient metrics with checkpointed best state. Add finite checks, config-derived norm clamps, epsilon floors, and early structured errors.
- **Metric target:** bit-identical replay for 100 steps and 0 best-checkpoint regressions; 0 NaN/Inf over 10,000 randomized extreme-scale inputs and max_bn2 <= 0.999

### GAP-0581 (P0, original wave 1)

- **File:** `src/wubu_model.c`
- **Weakness:** Generation paths duplicate stop-token, seed, and cache handling, and streaming has no backpressure or cancellation contract. Boundary coverage for wubu_generate, wubu_generate_stream, wubu_generate_speculative is missing for empty, singleton, unaligned, non-multiple-width, and capacity-limit inputs.
- **Fix:** Unify decoding behind one state machine with cancellation tokens, bounded output queues, and consistent stop criteria. Add explicit boundary cases and scalar fallbacks for each edge shape, returning deterministic error codes.
- **Metric target:** <= 2% overhead vs direct loop, 100% cancellation within 50 ms, and 0 leaks; all 1,000 boundary and fuzz lengths handled with 0 memory faults and 100% pass

### GAP-0582 (P0, original wave 1)

- **File:** `src/wubu_model.c`
- **Weakness:** Generation paths duplicate stop-token, seed, and cache handling, and streaming has no backpressure or cancellation contract. The wubu_generate, wubu_generate_stream, wubu_generate_speculative path has no guard for all-masked logits, NaN logits, zero temperature, or zero-probability tails.
- **Fix:** Unify decoding behind one state machine with cancellation tokens, bounded output queues, and consistent stop criteria. Add finite logit checks, temperature floors, mask-aware fallbacks, and explicit error codes.
- **Metric target:** <= 2% overhead vs direct loop, 100% cancellation within 50 ms, and 0 leaks; 0 NaN/Inf samples over 10,000 adversarial logit vectors

### GAP-0871 (P0, original wave 1)

- **File:** `src/wubu_model.c`
- **Weakness:** Checkpoint serialization is monolithic and does not include quantization metadata or streaming mmap tensor offsets. Boundary coverage for wubu_save, wubu_load, wubu_load_mmap, wubu_load_with_config is missing for empty, singleton, unaligned, non-multiple-width, and capacity-limit inputs.
- **Fix:** Add per-tensor mmap offsets, quantization descriptors, and CRC-verified section tables. Add explicit boundary cases and scalar fallbacks for each edge shape, returning deterministic error codes.
- **Metric target:** <= 50 ms open-to-first-token on a 1 GB checkpoint and 100% CRC verification; all 1,000 boundary and fuzz lengths handled with 0 memory faults and 100% pass

### GAP-0872 (P0, original wave 1)

- **File:** `src/wubu_model.c`
- **Weakness:** Checkpoint serialization is monolithic and does not include quantization metadata or streaming mmap tensor offsets. No finite-value, norm, or epsilon guard exists around wubu_save, wubu_load, wubu_load_mmap, wubu_load_with_config at curvature and scale extremes, so NaN/Inf can propagate silently.
- **Fix:** Add per-tensor mmap offsets, quantization descriptors, and CRC-verified section tables. Add finite checks, config-derived norm clamps, epsilon floors, and early structured errors.
- **Metric target:** <= 50 ms open-to-first-token on a 1 GB checkpoint and 100% CRC verification; 0 NaN/Inf over 10,000 randomized extreme-scale inputs and max_bn2 <= 0.999

### GAP-0093 (P0, original wave 2)

- **File:** `src/wubu_model.c`
- **Weakness:** The decoder hot loop performs per-layer float-to-double conversions and separate attention/FFN passes without fusing residual and norm traffic. There is no independent differential or brute-force oracle for wubu_seq_forward_backward, wubu_seq_logits, wubu_seq_forward_backward_loops, so silent drift from the reference math is undetected.
- **Fix:** Hoist precision conversions out of the token loop and fuse residual plus RMSNorm plus matvec reads for hot shapes. Add finite-difference or brute-force reference tests for wubu_seq_forward_backward, wubu_seq_logits, wubu_seq_forward_backward_loops over multiple seeds with tolerance assertions.
- **Metric target:** >= 2.0M tok/s forward in the fast build and >= 1.3x end-to-end decode throughput; max relative error <= 1e-4 for numeric paths and exact match 100% for discrete paths

### GAP-0094 (P0, original wave 2)

- **File:** `src/wubu_model.c`
- **Weakness:** The decoder hot loop performs per-layer float-to-double conversions and separate attention/FFN passes without fusing residual and norm traffic. No deterministic malformed-input fuzz or regression fixture is wired into the gate for wubu_seq_forward_backward, wubu_seq_logits, wubu_seq_forward_backward_loops.
- **Fix:** Hoist precision conversions out of the token loop and fuse residual plus RMSNorm plus matvec reads for hot shapes. Add a deterministic fuzz corpus and fast regression fixture for wubu_seq_forward_backward, wubu_seq_logits, wubu_seq_forward_backward_loops to scripts/wubu_regression_eval.sh.
- **Metric target:** >= 2.0M tok/s forward in the fast build and >= 1.3x end-to-end decode throughput; fuzz and regression gate 100% pass in <= 2 s per suite with 0 leaks or sanitizer findings

## Required gates (run inside this worktree)

- `make clean && make -j4 all && make -j4 fast` (0 warnings, `-Werror`)
- `make -j4 test` (100% pass)
- `make -j4 san` (ASan + UBSan + LSan, 0 leaks, 0 UB)
- `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` (100% pass)
- `python3 scripts/wubu_gap_orchestrator.py --self-test`

Commit cleanly on your branch. Do not push. Do not rewrite history.
