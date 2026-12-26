# WuBu Swarm Wave Lane wave_06_lane_1

Wave: `wave_06`  |  Lane: 1  |  Priority mix: {"P0": 10, "P1": 0, "P2": 0}

## File locks (exclusive, conflict-free)

You may ONLY modify these paths:

- `src/wubu_ball_ssm.c`

Do NOT edit `Makefile`, `src/wubu_main.c`, `include/wubu_model.h`, or
`scripts/wubu_regression_eval.sh` unless that exact path is listed above.
Shared integration files are reserved for the lane that owns them in this wave;
cross-lane edits are the #1 cause of merge conflicts and are forbidden here.

## Gaps assigned to this lane

### GAP-0241 (P0, original wave 1)

- **File:** `src/wubu_ball_ssm.c`
- **Weakness:** Recurrent and parallel scan paths share no parity test, and the parallel path lacks chunked associative composition for long sequences. Boundary coverage for wubu_ball_ssm_step, wubu_ball_ssm_forward_recurrent, wubu_ball_ssm_parallel_scan is missing for empty, singleton, unaligned, non-multiple-width, and capacity-limit inputs.
- **Fix:** Implement a chunked associative scan and require exact parity with the recurrent path. Add explicit boundary cases and scalar fallbacks for each edge shape, returning deterministic error codes.
- **Metric target:** max state diff <= 1e-5 at T=65536 and >= 1.5x scan throughput; all 1,000 boundary and fuzz lengths handled with 0 memory faults and 100% pass

### GAP-0242 (P0, original wave 1)

- **File:** `src/wubu_ball_ssm.c`
- **Weakness:** Recurrent and parallel scan paths share no parity test, and the parallel path lacks chunked associative composition for long sequences. No finite-value, norm, or epsilon guard exists around wubu_ball_ssm_step, wubu_ball_ssm_forward_recurrent, wubu_ball_ssm_parallel_scan at curvature and scale extremes, so NaN/Inf can propagate silently.
- **Fix:** Implement a chunked associative scan and require exact parity with the recurrent path. Add finite checks, config-derived norm clamps, epsilon floors, and early structured errors.
- **Metric target:** max state diff <= 1e-5 at T=65536 and >= 1.5x scan throughput; 0 NaN/Inf over 10,000 randomized extreme-scale inputs and max_bn2 <= 0.999

### GAP-0251 (P0, original wave 1)

- **File:** `src/wubu_ball_ssm.c`
- **Weakness:** DeltaNet and Householder updates expose no spectral-radius diagnostics or gated forget schedules for stable long context. Boundary coverage for wubu_ball_ssm_deltanet_step, wubu_ball_ssm_householder_state, wubu_ball_ssm_hybrid_forward is missing for empty, singleton, unaligned, non-multiple-width, and capacity-limit inputs.
- **Fix:** Add spectral-radius estimation, gated decay, and an explicit stable-hybrid fallback. Add explicit boundary cases and scalar fallbacks for each edge shape, returning deterministic error codes.
- **Metric target:** spectral radius <= 1.0 with 0 divergence over a 1M-step stream; all 1,000 boundary and fuzz lengths handled with 0 memory faults and 100% pass

### GAP-0252 (P0, original wave 1)

- **File:** `src/wubu_ball_ssm.c`
- **Weakness:** DeltaNet and Householder updates expose no spectral-radius diagnostics or gated forget schedules for stable long context. No finite-value, norm, or epsilon guard exists around wubu_ball_ssm_deltanet_step, wubu_ball_ssm_householder_state, wubu_ball_ssm_hybrid_forward at curvature and scale extremes, so NaN/Inf can propagate silently.
- **Fix:** Add spectral-radius estimation, gated decay, and an explicit stable-hybrid fallback. Add finite checks, config-derived norm clamps, epsilon floors, and early structured errors.
- **Metric target:** spectral radius <= 1.0 with 0 divergence over a 1M-step stream; 0 NaN/Inf over 10,000 randomized extreme-scale inputs and max_bn2 <= 0.999

### GAP-0671 (P0, original wave 1)

- **File:** `src/wubu_ball_ssm.c`
- **Weakness:** The 1M-position context path is exercised only through one synthetic test and has no measured memory/latency curve or position-extrapolation diagnostics. Boundary coverage for wubu_ball_ssm_state_bytes, wubu_ball_ssm_parallel_scan, long-context extension path is missing for empty, singleton, unaligned, non-multiple-width, and capacity-limit inputs.
- **Fix:** Add a context-length sweep with fixed memory accounting, RoPE scaling, and streaming-state drift metrics. Add explicit boundary cases and scalar fallbacks for each edge shape, returning deterministic error codes.
- **Metric target:** 1M-token sweep with <= 2 MiB recurrent state and <= 5% drift vs the 32k baseline; all 1,000 boundary and fuzz lengths handled with 0 memory faults and 100% pass

### GAP-0672 (P0, original wave 1)

- **File:** `src/wubu_ball_ssm.c`
- **Weakness:** The 1M-position context path is exercised only through one synthetic test and has no measured memory/latency curve or position-extrapolation diagnostics. No finite-value, norm, or epsilon guard exists around wubu_ball_ssm_state_bytes, wubu_ball_ssm_parallel_scan, long-context extension path at curvature and scale extremes, so NaN/Inf can propagate silently.
- **Fix:** Add a context-length sweep with fixed memory accounting, RoPE scaling, and streaming-state drift metrics. Add finite checks, config-derived norm clamps, epsilon floors, and early structured errors.
- **Metric target:** 1M-token sweep with <= 2 MiB recurrent state and <= 5% drift vs the 32k baseline; 0 NaN/Inf over 10,000 randomized extreme-scale inputs and max_bn2 <= 0.999

### GAP-0243 (P0, original wave 2)

- **File:** `src/wubu_ball_ssm.c`
- **Weakness:** Recurrent and parallel scan paths share no parity test, and the parallel path lacks chunked associative composition for long sequences. There is no independent differential or brute-force oracle for wubu_ball_ssm_step, wubu_ball_ssm_forward_recurrent, wubu_ball_ssm_parallel_scan, so silent drift from the reference math is undetected.
- **Fix:** Implement a chunked associative scan and require exact parity with the recurrent path. Add finite-difference or brute-force reference tests for wubu_ball_ssm_step, wubu_ball_ssm_forward_recurrent, wubu_ball_ssm_parallel_scan over multiple seeds with tolerance assertions.
- **Metric target:** max state diff <= 1e-5 at T=65536 and >= 1.5x scan throughput; max relative error <= 1e-4 for numeric paths and exact match 100% for discrete paths

### GAP-0244 (P0, original wave 2)

- **File:** `src/wubu_ball_ssm.c`
- **Weakness:** Recurrent and parallel scan paths share no parity test, and the parallel path lacks chunked associative composition for long sequences. No deterministic malformed-input fuzz or regression fixture is wired into the gate for wubu_ball_ssm_step, wubu_ball_ssm_forward_recurrent, wubu_ball_ssm_parallel_scan.
- **Fix:** Implement a chunked associative scan and require exact parity with the recurrent path. Add a deterministic fuzz corpus and fast regression fixture for wubu_ball_ssm_step, wubu_ball_ssm_forward_recurrent, wubu_ball_ssm_parallel_scan to scripts/wubu_regression_eval.sh.
- **Metric target:** max state diff <= 1e-5 at T=65536 and >= 1.5x scan throughput; fuzz and regression gate 100% pass in <= 2 s per suite with 0 leaks or sanitizer findings

### GAP-0253 (P0, original wave 2)

- **File:** `src/wubu_ball_ssm.c`
- **Weakness:** DeltaNet and Householder updates expose no spectral-radius diagnostics or gated forget schedules for stable long context. There is no independent differential or brute-force oracle for wubu_ball_ssm_deltanet_step, wubu_ball_ssm_householder_state, wubu_ball_ssm_hybrid_forward, so silent drift from the reference math is undetected.
- **Fix:** Add spectral-radius estimation, gated decay, and an explicit stable-hybrid fallback. Add finite-difference or brute-force reference tests for wubu_ball_ssm_deltanet_step, wubu_ball_ssm_householder_state, wubu_ball_ssm_hybrid_forward over multiple seeds with tolerance assertions.
- **Metric target:** spectral radius <= 1.0 with 0 divergence over a 1M-step stream; max relative error <= 1e-4 for numeric paths and exact match 100% for discrete paths

### GAP-0254 (P0, original wave 2)

- **File:** `src/wubu_ball_ssm.c`
- **Weakness:** DeltaNet and Householder updates expose no spectral-radius diagnostics or gated forget schedules for stable long context. No deterministic malformed-input fuzz or regression fixture is wired into the gate for wubu_ball_ssm_deltanet_step, wubu_ball_ssm_householder_state, wubu_ball_ssm_hybrid_forward.
- **Fix:** Add spectral-radius estimation, gated decay, and an explicit stable-hybrid fallback. Add a deterministic fuzz corpus and fast regression fixture for wubu_ball_ssm_deltanet_step, wubu_ball_ssm_householder_state, wubu_ball_ssm_hybrid_forward to scripts/wubu_regression_eval.sh.
- **Metric target:** spectral radius <= 1.0 with 0 divergence over a 1M-step stream; fuzz and regression gate 100% pass in <= 2 s per suite with 0 leaks or sanitizer findings

## Required gates (run inside this worktree)

- `make clean && make -j4 all && make -j4 fast` (0 warnings, `-Werror`)
- `make -j4 test` (100% pass)
- `make -j4 san` (ASan + UBSan + LSan, 0 leaks, 0 UB)
- `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` (100% pass)
- `python3 scripts/wubu_gap_orchestrator.py --self-test`

Commit cleanly on your branch. Do not push. Do not rewrite history.
