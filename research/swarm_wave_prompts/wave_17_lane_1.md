# WuBu Swarm Wave Lane wave_17_lane_1

Wave: `wave_17`  |  Lane: 1  |  Priority mix: {"P0": 0, "P1": 4, "P2": 6}

## File locks (exclusive, conflict-free)

You may ONLY modify these paths:

- `src/wubu_ball_ssm.c`

Do NOT edit `Makefile`, `src/wubu_main.c`, `include/wubu_model.h`, or
`scripts/wubu_regression_eval.sh` unless that exact path is listed above.
Shared integration files are reserved for the lane that owns them in this wave;
cross-lane edits are the #1 cause of merge conflicts and are forbidden here.

## Gaps assigned to this lane

### GAP-0257 (P1, original wave 4)

- **File:** `src/wubu_ball_ssm.c`
- **Weakness:** DeltaNet and Householder updates expose no spectral-radius diagnostics or gated forget schedules for stable long context. Only an f32 path exists for wubu_ball_ssm_deltanet_step, wubu_ball_ssm_householder_state, wubu_ball_ssm_hybrid_forward; there is no error-bounded fp16/int8/ternary or compact-encoding variant for edge deployment.
- **Fix:** Add spectral-radius estimation, gated decay, and an explicit stable-hybrid fallback. Add quantized or compact variants with per-row scales and measure error against the f32 or canonical oracle.
- **Metric target:** spectral radius <= 1.0 with 0 divergence over a 1M-step stream; <= 2% relative error, 100% bit-exact roundtrip, and >= 1.5x throughput at reduced bytes

### GAP-0258 (P1, original wave 4)

- **File:** `src/wubu_ball_ssm.c`
- **Weakness:** DeltaNet and Householder updates expose no spectral-radius diagnostics or gated forget schedules for stable long context. Thresholds in wubu_ball_ssm_deltanet_step, wubu_ball_ssm_householder_state, wubu_ball_ssm_hybrid_forward are literal constants with no WuBuConfig field, CLI parsing, or range validation.
- **Fix:** Add spectral-radius estimation, gated decay, and an explicit stable-hybrid fallback. Move every threshold into WuBuConfig, parse a CLI override, validate ranges, and include it in the config fingerprint.
- **Metric target:** spectral radius <= 1.0 with 0 divergence over a 1M-step stream; 0 hardcoded thresholds in the audited path and 100% config/CLI roundtrip pass

### GAP-0677 (P1, original wave 4)

- **File:** `src/wubu_ball_ssm.c`
- **Weakness:** The 1M-position context path is exercised only through one synthetic test and has no measured memory/latency curve or position-extrapolation diagnostics. Only an f32 path exists for wubu_ball_ssm_state_bytes, wubu_ball_ssm_parallel_scan, long-context extension path; there is no error-bounded fp16/int8/ternary or compact-encoding variant for edge deployment.
- **Fix:** Add a context-length sweep with fixed memory accounting, RoPE scaling, and streaming-state drift metrics. Add quantized or compact variants with per-row scales and measure error against the f32 or canonical oracle.
- **Metric target:** 1M-token sweep with <= 2 MiB recurrent state and <= 5% drift vs the 32k baseline; <= 2% relative error, 100% bit-exact roundtrip, and >= 1.5x throughput at reduced bytes

### GAP-0678 (P1, original wave 4)

- **File:** `src/wubu_ball_ssm.c`
- **Weakness:** The 1M-position context path is exercised only through one synthetic test and has no measured memory/latency curve or position-extrapolation diagnostics. Thresholds in wubu_ball_ssm_state_bytes, wubu_ball_ssm_parallel_scan, long-context extension path are literal constants with no WuBuConfig field, CLI parsing, or range validation.
- **Fix:** Add a context-length sweep with fixed memory accounting, RoPE scaling, and streaming-state drift metrics. Move every threshold into WuBuConfig, parse a CLI override, validate ranges, and include it in the config fingerprint.
- **Metric target:** 1M-token sweep with <= 2 MiB recurrent state and <= 5% drift vs the 32k baseline; 0 hardcoded thresholds in the audited path and 100% config/CLI roundtrip pass

### GAP-0249 (P2, original wave 5)

- **File:** `src/wubu_ball_ssm.c`
- **Weakness:** Recurrent and parallel scan paths share no parity test, and the parallel path lacks chunked associative composition for long sequences. The wubu_ball_ssm_step, wubu_ball_ssm_forward_recurrent, wubu_ball_ssm_parallel_scan path emits no structured counters, so regressions in errors, cycles, or memory are invisible to scorecards.
- **Fix:** Implement a chunked associative scan and require exact parity with the recurrent path. Emit per-call counters, timing, and error totals into the scorecard/history JSONL with bounded cardinality.
- **Metric target:** max state diff <= 1e-5 at T=65536 and >= 1.5x scan throughput; 100% required JSON fields populated with <= 1% runtime overhead

### GAP-0250 (P2, original wave 5)

- **File:** `src/wubu_ball_ssm.c`
- **Weakness:** Recurrent and parallel scan paths share no parity test, and the parallel path lacks chunked associative composition for long sequences. State or configuration for wubu_ball_ssm_step, wubu_ball_ssm_forward_recurrent, wubu_ball_ssm_parallel_scan is not serialized and replay-verified, preventing reproducible resume.
- **Fix:** Implement a chunked associative scan and require exact parity with the recurrent path. Add a CRC-protected self-describing checkpoint section and replay identical inputs after reload.
- **Metric target:** max state diff <= 1e-5 at T=65536 and >= 1.5x scan throughput; 100% bit-exact state roundtrip and 100% corrupt-CRC rejection

### GAP-0259 (P2, original wave 5)

- **File:** `src/wubu_ball_ssm.c`
- **Weakness:** DeltaNet and Householder updates expose no spectral-radius diagnostics or gated forget schedules for stable long context. The wubu_ball_ssm_deltanet_step, wubu_ball_ssm_householder_state, wubu_ball_ssm_hybrid_forward path emits no structured counters, so regressions in errors, cycles, or memory are invisible to scorecards.
- **Fix:** Add spectral-radius estimation, gated decay, and an explicit stable-hybrid fallback. Emit per-call counters, timing, and error totals into the scorecard/history JSONL with bounded cardinality.
- **Metric target:** spectral radius <= 1.0 with 0 divergence over a 1M-step stream; 100% required JSON fields populated with <= 1% runtime overhead

### GAP-0260 (P2, original wave 5)

- **File:** `src/wubu_ball_ssm.c`
- **Weakness:** DeltaNet and Householder updates expose no spectral-radius diagnostics or gated forget schedules for stable long context. State or configuration for wubu_ball_ssm_deltanet_step, wubu_ball_ssm_householder_state, wubu_ball_ssm_hybrid_forward is not serialized and replay-verified, preventing reproducible resume.
- **Fix:** Add spectral-radius estimation, gated decay, and an explicit stable-hybrid fallback. Add a CRC-protected self-describing checkpoint section and replay identical inputs after reload.
- **Metric target:** spectral radius <= 1.0 with 0 divergence over a 1M-step stream; 100% bit-exact state roundtrip and 100% corrupt-CRC rejection

### GAP-0679 (P2, original wave 5)

- **File:** `src/wubu_ball_ssm.c`
- **Weakness:** The 1M-position context path is exercised only through one synthetic test and has no measured memory/latency curve or position-extrapolation diagnostics. The wubu_ball_ssm_state_bytes, wubu_ball_ssm_parallel_scan, long-context extension path path emits no structured counters, so regressions in errors, cycles, or memory are invisible to scorecards.
- **Fix:** Add a context-length sweep with fixed memory accounting, RoPE scaling, and streaming-state drift metrics. Emit per-call counters, timing, and error totals into the scorecard/history JSONL with bounded cardinality.
- **Metric target:** 1M-token sweep with <= 2 MiB recurrent state and <= 5% drift vs the 32k baseline; 100% required JSON fields populated with <= 1% runtime overhead

### GAP-0680 (P2, original wave 5)

- **File:** `src/wubu_ball_ssm.c`
- **Weakness:** The 1M-position context path is exercised only through one synthetic test and has no measured memory/latency curve or position-extrapolation diagnostics. State or configuration for wubu_ball_ssm_state_bytes, wubu_ball_ssm_parallel_scan, long-context extension path is not serialized and replay-verified, preventing reproducible resume.
- **Fix:** Add a context-length sweep with fixed memory accounting, RoPE scaling, and streaming-state drift metrics. Add a CRC-protected self-describing checkpoint section and replay identical inputs after reload.
- **Metric target:** 1M-token sweep with <= 2 MiB recurrent state and <= 5% drift vs the 32k baseline; 100% bit-exact state roundtrip and 100% corrupt-CRC rejection

## Required gates (run inside this worktree)

- `make clean && make -j4 all && make -j4 fast` (0 warnings, `-Werror`)
- `make -j4 test` (100% pass)
- `make -j4 san` (ASan + UBSan + LSan, 0 leaks, 0 UB)
- `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` (100% pass)
- `python3 scripts/wubu_gap_orchestrator.py --self-test`

Commit cleanly on your branch. Do not push. Do not rewrite history.
