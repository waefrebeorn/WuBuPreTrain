# WuBu Swarm Wave Lane wave_06_lane_4

Wave: `wave_06`  |  Lane: 4  |  Priority mix: {"P0": 6, "P1": 4, "P2": 0}

## File locks (exclusive, conflict-free)

You may ONLY modify these paths:

- `src/wubu_model.c`

Do NOT edit `Makefile`, `src/wubu_main.c`, `include/wubu_model.h`, or
`scripts/wubu_regression_eval.sh` unless that exact path is listed above.
Shared integration files are reserved for the lane that owns them in this wave;
cross-lane edits are the #1 cause of merge conflicts and are forbidden here.

## Gaps assigned to this lane

### GAP-0183 (P0, original wave 2)

- **File:** `src/wubu_model.c`
- **Weakness:** Loop curvature gradients and best-validation tracking have no deterministic seed isolation, so replaying a step can produce different curvature telemetry. There is no independent differential or brute-force oracle for wubu_seq_forward_backward_loops, wubu_update_best_val, so silent drift from the reference math is undetected.
- **Fix:** Isolate loop RNG streams and store per-step curvature and gradient metrics with checkpointed best state. Add finite-difference or brute-force reference tests for wubu_seq_forward_backward_loops, wubu_update_best_val over multiple seeds with tolerance assertions.
- **Metric target:** bit-identical replay for 100 steps and 0 best-checkpoint regressions; max relative error <= 1e-4 for numeric paths and exact match 100% for discrete paths

### GAP-0184 (P0, original wave 2)

- **File:** `src/wubu_model.c`
- **Weakness:** Loop curvature gradients and best-validation tracking have no deterministic seed isolation, so replaying a step can produce different curvature telemetry. No deterministic malformed-input fuzz or regression fixture is wired into the gate for wubu_seq_forward_backward_loops, wubu_update_best_val.
- **Fix:** Isolate loop RNG streams and store per-step curvature and gradient metrics with checkpointed best state. Add a deterministic fuzz corpus and fast regression fixture for wubu_seq_forward_backward_loops, wubu_update_best_val to scripts/wubu_regression_eval.sh.
- **Metric target:** bit-identical replay for 100 steps and 0 best-checkpoint regressions; fuzz and regression gate 100% pass in <= 2 s per suite with 0 leaks or sanitizer findings

### GAP-0583 (P0, original wave 2)

- **File:** `src/wubu_model.c`
- **Weakness:** Generation paths duplicate stop-token, seed, and cache handling, and streaming has no backpressure or cancellation contract. There is no independent differential or brute-force oracle for wubu_generate, wubu_generate_stream, wubu_generate_speculative, so silent drift from the reference math is undetected.
- **Fix:** Unify decoding behind one state machine with cancellation tokens, bounded output queues, and consistent stop criteria. Add finite-difference or brute-force reference tests for wubu_generate, wubu_generate_stream, wubu_generate_speculative over multiple seeds with tolerance assertions.
- **Metric target:** <= 2% overhead vs direct loop, 100% cancellation within 50 ms, and 0 leaks; max relative error <= 1e-4 for numeric paths and exact match 100% for discrete paths

### GAP-0584 (P0, original wave 2)

- **File:** `src/wubu_model.c`
- **Weakness:** Generation paths duplicate stop-token, seed, and cache handling, and streaming has no backpressure or cancellation contract. No deterministic malformed-input fuzz or regression fixture is wired into the gate for wubu_generate, wubu_generate_stream, wubu_generate_speculative.
- **Fix:** Unify decoding behind one state machine with cancellation tokens, bounded output queues, and consistent stop criteria. Add a deterministic fuzz corpus and fast regression fixture for wubu_generate, wubu_generate_stream, wubu_generate_speculative to scripts/wubu_regression_eval.sh.
- **Metric target:** <= 2% overhead vs direct loop, 100% cancellation within 50 ms, and 0 leaks; fuzz and regression gate 100% pass in <= 2 s per suite with 0 leaks or sanitizer findings

### GAP-0873 (P0, original wave 2)

- **File:** `src/wubu_model.c`
- **Weakness:** Checkpoint serialization is monolithic and does not include quantization metadata or streaming mmap tensor offsets. There is no independent differential or brute-force oracle for wubu_save, wubu_load, wubu_load_mmap, wubu_load_with_config, so silent drift from the reference math is undetected.
- **Fix:** Add per-tensor mmap offsets, quantization descriptors, and CRC-verified section tables. Add finite-difference or brute-force reference tests for wubu_save, wubu_load, wubu_load_mmap, wubu_load_with_config over multiple seeds with tolerance assertions.
- **Metric target:** <= 50 ms open-to-first-token on a 1 GB checkpoint and 100% CRC verification; max relative error <= 1e-4 for numeric paths and exact match 100% for discrete paths

### GAP-0874 (P0, original wave 2)

- **File:** `src/wubu_model.c`
- **Weakness:** Checkpoint serialization is monolithic and does not include quantization metadata or streaming mmap tensor offsets. No deterministic malformed-input fuzz or regression fixture is wired into the gate for wubu_save, wubu_load, wubu_load_mmap, wubu_load_with_config.
- **Fix:** Add per-tensor mmap offsets, quantization descriptors, and CRC-verified section tables. Add a deterministic fuzz corpus and fast regression fixture for wubu_save, wubu_load, wubu_load_mmap, wubu_load_with_config to scripts/wubu_regression_eval.sh.
- **Metric target:** <= 50 ms open-to-first-token on a 1 GB checkpoint and 100% CRC verification; fuzz and regression gate 100% pass in <= 2 s per suite with 0 leaks or sanitizer findings

### GAP-0095 (P1, original wave 3)

- **File:** `src/wubu_model.c`
- **Weakness:** The decoder hot loop performs per-layer float-to-double conversions and separate attention/FFN passes without fusing residual and norm traffic. The wubu_seq_forward_backward, wubu_seq_logits, wubu_seq_forward_backward_loops hot path remains scalar with no runtime AVX2/AVX-512 dispatch or blocked reduction.
- **Fix:** Hoist precision conversions out of the token loop and fuse residual plus RMSNorm plus matvec reads for hot shapes. Add AVX2 and AVX-512 kernels behind runtime ISA dispatch, keep a scalar oracle, and block loops for cache reuse.
- **Metric target:** >= 2.0M tok/s forward in the fast build and >= 1.3x end-to-end decode throughput; >= 2.0x throughput vs current scalar path on a representative 4M-element workload

### GAP-0096 (P1, original wave 3)

- **File:** `src/wubu_model.c`
- **Weakness:** The decoder hot loop performs per-layer float-to-double conversions and separate attention/FFN passes without fusing residual and norm traffic. The wubu_seq_forward_backward, wubu_seq_logits, wubu_seq_forward_backward_loops path repeatedly reads unpacked, unaligned buffers and allocates scratch per call, increasing cache misses and RSS.
- **Fix:** Hoist precision conversions out of the token loop and fuse residual plus RMSNorm plus matvec reads for hot shapes. Pack operands into 64-byte-aligned tiled buffers, hoist invariants, and use caller-provided bounded scratch.
- **Metric target:** >= 2.0M tok/s forward in the fast build and >= 1.3x end-to-end decode throughput; >= 30% lower peak RSS and >= 1.5x cache efficiency on a 4096-token batch

### GAP-0185 (P1, original wave 3)

- **File:** `src/wubu_model.c`
- **Weakness:** Loop curvature gradients and best-validation tracking have no deterministic seed isolation, so replaying a step can produce different curvature telemetry. The wubu_seq_forward_backward_loops, wubu_update_best_val hot path remains scalar with no runtime AVX2/AVX-512 dispatch or blocked reduction.
- **Fix:** Isolate loop RNG streams and store per-step curvature and gradient metrics with checkpointed best state. Add AVX2 and AVX-512 kernels behind runtime ISA dispatch, keep a scalar oracle, and block loops for cache reuse.
- **Metric target:** bit-identical replay for 100 steps and 0 best-checkpoint regressions; >= 2.0x throughput vs current scalar path on a representative 4M-element workload

### GAP-0186 (P1, original wave 3)

- **File:** `src/wubu_model.c`
- **Weakness:** Loop curvature gradients and best-validation tracking have no deterministic seed isolation, so replaying a step can produce different curvature telemetry. The wubu_seq_forward_backward_loops, wubu_update_best_val path repeatedly reads unpacked, unaligned buffers and allocates scratch per call, increasing cache misses and RSS.
- **Fix:** Isolate loop RNG streams and store per-step curvature and gradient metrics with checkpointed best state. Pack operands into 64-byte-aligned tiled buffers, hoist invariants, and use caller-provided bounded scratch.
- **Metric target:** bit-identical replay for 100 steps and 0 best-checkpoint regressions; >= 30% lower peak RSS and >= 1.5x cache efficiency on a 4096-token batch

## Required gates (run inside this worktree)

- `make clean && make -j4 all && make -j4 fast` (0 warnings, `-Werror`)
- `make -j4 test` (100% pass)
- `make -j4 san` (ASan + UBSan + LSan, 0 leaks, 0 UB)
- `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` (100% pass)
- `python3 scripts/wubu_gap_orchestrator.py --self-test`

Commit cleanly on your branch. Do not push. Do not rewrite history.
