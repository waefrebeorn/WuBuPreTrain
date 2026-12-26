# WuBu Swarm Wave Lane wave_07_lane_4

Wave: `wave_07`  |  Lane: 4  |  Priority mix: {"P0": 2, "P1": 8, "P2": 0}

## File locks (exclusive, conflict-free)

You may ONLY modify these paths:

- `src/wubu_ball_ssm.c`

Do NOT edit `Makefile`, `src/wubu_main.c`, `include/wubu_model.h`, or
`scripts/wubu_regression_eval.sh` unless that exact path is listed above.
Shared integration files are reserved for the lane that owns them in this wave;
cross-lane edits are the #1 cause of merge conflicts and are forbidden here.

## Gaps assigned to this lane

### GAP-0673 (P0, original wave 2)

- **File:** `src/wubu_ball_ssm.c`
- **Weakness:** The 1M-position context path is exercised only through one synthetic test and has no measured memory/latency curve or position-extrapolation diagnostics. There is no independent differential or brute-force oracle for wubu_ball_ssm_state_bytes, wubu_ball_ssm_parallel_scan, long-context extension path, so silent drift from the reference math is undetected.
- **Fix:** Add a context-length sweep with fixed memory accounting, RoPE scaling, and streaming-state drift metrics. Add finite-difference or brute-force reference tests for wubu_ball_ssm_state_bytes, wubu_ball_ssm_parallel_scan, long-context extension path over multiple seeds with tolerance assertions.
- **Metric target:** 1M-token sweep with <= 2 MiB recurrent state and <= 5% drift vs the 32k baseline; max relative error <= 1e-4 for numeric paths and exact match 100% for discrete paths

### GAP-0674 (P0, original wave 2)

- **File:** `src/wubu_ball_ssm.c`
- **Weakness:** The 1M-position context path is exercised only through one synthetic test and has no measured memory/latency curve or position-extrapolation diagnostics. No deterministic malformed-input fuzz or regression fixture is wired into the gate for wubu_ball_ssm_state_bytes, wubu_ball_ssm_parallel_scan, long-context extension path.
- **Fix:** Add a context-length sweep with fixed memory accounting, RoPE scaling, and streaming-state drift metrics. Add a deterministic fuzz corpus and fast regression fixture for wubu_ball_ssm_state_bytes, wubu_ball_ssm_parallel_scan, long-context extension path to scripts/wubu_regression_eval.sh.
- **Metric target:** 1M-token sweep with <= 2 MiB recurrent state and <= 5% drift vs the 32k baseline; fuzz and regression gate 100% pass in <= 2 s per suite with 0 leaks or sanitizer findings

### GAP-0245 (P1, original wave 3)

- **File:** `src/wubu_ball_ssm.c`
- **Weakness:** Recurrent and parallel scan paths share no parity test, and the parallel path lacks chunked associative composition for long sequences. The wubu_ball_ssm_step, wubu_ball_ssm_forward_recurrent, wubu_ball_ssm_parallel_scan hot path remains scalar with no runtime AVX2/AVX-512 dispatch or blocked reduction.
- **Fix:** Implement a chunked associative scan and require exact parity with the recurrent path. Add AVX2 and AVX-512 kernels behind runtime ISA dispatch, keep a scalar oracle, and block loops for cache reuse.
- **Metric target:** max state diff <= 1e-5 at T=65536 and >= 1.5x scan throughput; >= 2.0x throughput vs current scalar path on a representative 4M-element workload

### GAP-0246 (P1, original wave 3)

- **File:** `src/wubu_ball_ssm.c`
- **Weakness:** Recurrent and parallel scan paths share no parity test, and the parallel path lacks chunked associative composition for long sequences. The wubu_ball_ssm_step, wubu_ball_ssm_forward_recurrent, wubu_ball_ssm_parallel_scan path repeatedly reads unpacked, unaligned buffers and allocates scratch per call, increasing cache misses and RSS.
- **Fix:** Implement a chunked associative scan and require exact parity with the recurrent path. Pack operands into 64-byte-aligned tiled buffers, hoist invariants, and use caller-provided bounded scratch.
- **Metric target:** max state diff <= 1e-5 at T=65536 and >= 1.5x scan throughput; >= 30% lower peak RSS and >= 1.5x cache efficiency on a 4096-token batch

### GAP-0255 (P1, original wave 3)

- **File:** `src/wubu_ball_ssm.c`
- **Weakness:** DeltaNet and Householder updates expose no spectral-radius diagnostics or gated forget schedules for stable long context. The wubu_ball_ssm_deltanet_step, wubu_ball_ssm_householder_state, wubu_ball_ssm_hybrid_forward hot path remains scalar with no runtime AVX2/AVX-512 dispatch or blocked reduction.
- **Fix:** Add spectral-radius estimation, gated decay, and an explicit stable-hybrid fallback. Add AVX2 and AVX-512 kernels behind runtime ISA dispatch, keep a scalar oracle, and block loops for cache reuse.
- **Metric target:** spectral radius <= 1.0 with 0 divergence over a 1M-step stream; >= 2.0x throughput vs current scalar path on a representative 4M-element workload

### GAP-0256 (P1, original wave 3)

- **File:** `src/wubu_ball_ssm.c`
- **Weakness:** DeltaNet and Householder updates expose no spectral-radius diagnostics or gated forget schedules for stable long context. The wubu_ball_ssm_deltanet_step, wubu_ball_ssm_householder_state, wubu_ball_ssm_hybrid_forward path repeatedly reads unpacked, unaligned buffers and allocates scratch per call, increasing cache misses and RSS.
- **Fix:** Add spectral-radius estimation, gated decay, and an explicit stable-hybrid fallback. Pack operands into 64-byte-aligned tiled buffers, hoist invariants, and use caller-provided bounded scratch.
- **Metric target:** spectral radius <= 1.0 with 0 divergence over a 1M-step stream; >= 30% lower peak RSS and >= 1.5x cache efficiency on a 4096-token batch

### GAP-0675 (P1, original wave 3)

- **File:** `src/wubu_ball_ssm.c`
- **Weakness:** The 1M-position context path is exercised only through one synthetic test and has no measured memory/latency curve or position-extrapolation diagnostics. The wubu_ball_ssm_state_bytes, wubu_ball_ssm_parallel_scan, long-context extension path hot path remains scalar with no runtime AVX2/AVX-512 dispatch or blocked reduction.
- **Fix:** Add a context-length sweep with fixed memory accounting, RoPE scaling, and streaming-state drift metrics. Add AVX2 and AVX-512 kernels behind runtime ISA dispatch, keep a scalar oracle, and block loops for cache reuse.
- **Metric target:** 1M-token sweep with <= 2 MiB recurrent state and <= 5% drift vs the 32k baseline; >= 2.0x throughput vs current scalar path on a representative 4M-element workload

### GAP-0676 (P1, original wave 3)

- **File:** `src/wubu_ball_ssm.c`
- **Weakness:** The 1M-position context path is exercised only through one synthetic test and has no measured memory/latency curve or position-extrapolation diagnostics. The wubu_ball_ssm_state_bytes, wubu_ball_ssm_parallel_scan, long-context extension path path repeatedly reads unpacked, unaligned buffers and allocates scratch per call, increasing cache misses and RSS.
- **Fix:** Add a context-length sweep with fixed memory accounting, RoPE scaling, and streaming-state drift metrics. Pack operands into 64-byte-aligned tiled buffers, hoist invariants, and use caller-provided bounded scratch.
- **Metric target:** 1M-token sweep with <= 2 MiB recurrent state and <= 5% drift vs the 32k baseline; >= 30% lower peak RSS and >= 1.5x cache efficiency on a 4096-token batch

### GAP-0247 (P1, original wave 4)

- **File:** `src/wubu_ball_ssm.c`
- **Weakness:** Recurrent and parallel scan paths share no parity test, and the parallel path lacks chunked associative composition for long sequences. Only an f32 path exists for wubu_ball_ssm_step, wubu_ball_ssm_forward_recurrent, wubu_ball_ssm_parallel_scan; there is no error-bounded fp16/int8/ternary or compact-encoding variant for edge deployment.
- **Fix:** Implement a chunked associative scan and require exact parity with the recurrent path. Add quantized or compact variants with per-row scales and measure error against the f32 or canonical oracle.
- **Metric target:** max state diff <= 1e-5 at T=65536 and >= 1.5x scan throughput; <= 2% relative error, 100% bit-exact roundtrip, and >= 1.5x throughput at reduced bytes

### GAP-0248 (P1, original wave 4)

- **File:** `src/wubu_ball_ssm.c`
- **Weakness:** Recurrent and parallel scan paths share no parity test, and the parallel path lacks chunked associative composition for long sequences. Thresholds in wubu_ball_ssm_step, wubu_ball_ssm_forward_recurrent, wubu_ball_ssm_parallel_scan are literal constants with no WuBuConfig field, CLI parsing, or range validation.
- **Fix:** Implement a chunked associative scan and require exact parity with the recurrent path. Move every threshold into WuBuConfig, parse a CLI override, validate ranges, and include it in the config fingerprint.
- **Metric target:** max state diff <= 1e-5 at T=65536 and >= 1.5x scan throughput; 0 hardcoded thresholds in the audited path and 100% config/CLI roundtrip pass

## Required gates (run inside this worktree)

- `make clean && make -j4 all && make -j4 fast` (0 warnings, `-Werror`)
- `make -j4 test` (100% pass)
- `make -j4 san` (ASan + UBSan + LSan, 0 leaks, 0 UB)
- `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` (100% pass)
- `python3 scripts/wubu_gap_orchestrator.py --self-test`

Commit cleanly on your branch. Do not push. Do not rewrite history.
