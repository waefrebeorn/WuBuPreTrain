# WuBu Swarm Wave Lane wave_18_lane_2

Wave: `wave_18`  |  Lane: 2  |  Priority mix: {"P0": 0, "P1": 2, "P2": 8}

## File locks (exclusive, conflict-free)

You may ONLY modify these paths:

- `src/wubu_model.c`

Do NOT edit `Makefile`, `src/wubu_main.c`, `include/wubu_model.h`, or
`scripts/wubu_regression_eval.sh` unless that exact path is listed above.
Shared integration files are reserved for the lane that owns them in this wave;
cross-lane edits are the #1 cause of merge conflicts and are forbidden here.

## Gaps assigned to this lane

### GAP-0877 (P1, original wave 4)

- **File:** `src/wubu_model.c`
- **Weakness:** Checkpoint serialization is monolithic and does not include quantization metadata or streaming mmap tensor offsets. Only an f32 path exists for wubu_save, wubu_load, wubu_load_mmap, wubu_load_with_config; there is no error-bounded fp16/int8/ternary or compact-encoding variant for edge deployment.
- **Fix:** Add per-tensor mmap offsets, quantization descriptors, and CRC-verified section tables. Add quantized or compact variants with per-row scales and measure error against the f32 or canonical oracle.
- **Metric target:** <= 50 ms open-to-first-token on a 1 GB checkpoint and 100% CRC verification; <= 2% relative error, 100% bit-exact roundtrip, and >= 1.5x throughput at reduced bytes

### GAP-0878 (P1, original wave 4)

- **File:** `src/wubu_model.c`
- **Weakness:** Checkpoint serialization is monolithic and does not include quantization metadata or streaming mmap tensor offsets. Thresholds in wubu_save, wubu_load, wubu_load_mmap, wubu_load_with_config are literal constants with no WuBuConfig field, CLI parsing, or range validation.
- **Fix:** Add per-tensor mmap offsets, quantization descriptors, and CRC-verified section tables. Move every threshold into WuBuConfig, parse a CLI override, validate ranges, and include it in the config fingerprint.
- **Metric target:** <= 50 ms open-to-first-token on a 1 GB checkpoint and 100% CRC verification; 0 hardcoded thresholds in the audited path and 100% config/CLI roundtrip pass

### GAP-0099 (P2, original wave 5)

- **File:** `src/wubu_model.c`
- **Weakness:** The decoder hot loop performs per-layer float-to-double conversions and separate attention/FFN passes without fusing residual and norm traffic. The wubu_seq_forward_backward, wubu_seq_logits, wubu_seq_forward_backward_loops path emits no structured counters, so regressions in errors, cycles, or memory are invisible to scorecards.
- **Fix:** Hoist precision conversions out of the token loop and fuse residual plus RMSNorm plus matvec reads for hot shapes. Emit per-call counters, timing, and error totals into the scorecard/history JSONL with bounded cardinality.
- **Metric target:** >= 2.0M tok/s forward in the fast build and >= 1.3x end-to-end decode throughput; 100% required JSON fields populated with <= 1% runtime overhead

### GAP-0100 (P2, original wave 5)

- **File:** `src/wubu_model.c`
- **Weakness:** The decoder hot loop performs per-layer float-to-double conversions and separate attention/FFN passes without fusing residual and norm traffic. State or configuration for wubu_seq_forward_backward, wubu_seq_logits, wubu_seq_forward_backward_loops is not serialized and replay-verified, preventing reproducible resume.
- **Fix:** Hoist precision conversions out of the token loop and fuse residual plus RMSNorm plus matvec reads for hot shapes. Add a CRC-protected self-describing checkpoint section and replay identical inputs after reload.
- **Metric target:** >= 2.0M tok/s forward in the fast build and >= 1.3x end-to-end decode throughput; 100% bit-exact state roundtrip and 100% corrupt-CRC rejection

### GAP-0189 (P2, original wave 5)

- **File:** `src/wubu_model.c`
- **Weakness:** Loop curvature gradients and best-validation tracking have no deterministic seed isolation, so replaying a step can produce different curvature telemetry. The wubu_seq_forward_backward_loops, wubu_update_best_val path emits no structured counters, so regressions in errors, cycles, or memory are invisible to scorecards.
- **Fix:** Isolate loop RNG streams and store per-step curvature and gradient metrics with checkpointed best state. Emit per-call counters, timing, and error totals into the scorecard/history JSONL with bounded cardinality.
- **Metric target:** bit-identical replay for 100 steps and 0 best-checkpoint regressions; 100% required JSON fields populated with <= 1% runtime overhead

### GAP-0190 (P2, original wave 5)

- **File:** `src/wubu_model.c`
- **Weakness:** Loop curvature gradients and best-validation tracking have no deterministic seed isolation, so replaying a step can produce different curvature telemetry. State or configuration for wubu_seq_forward_backward_loops, wubu_update_best_val is not serialized and replay-verified, preventing reproducible resume.
- **Fix:** Isolate loop RNG streams and store per-step curvature and gradient metrics with checkpointed best state. Add a CRC-protected self-describing checkpoint section and replay identical inputs after reload.
- **Metric target:** bit-identical replay for 100 steps and 0 best-checkpoint regressions; 100% bit-exact state roundtrip and 100% corrupt-CRC rejection

### GAP-0589 (P2, original wave 5)

- **File:** `src/wubu_model.c`
- **Weakness:** Generation paths duplicate stop-token, seed, and cache handling, and streaming has no backpressure or cancellation contract. The wubu_generate, wubu_generate_stream, wubu_generate_speculative path emits no structured counters, so regressions in errors, cycles, or memory are invisible to scorecards.
- **Fix:** Unify decoding behind one state machine with cancellation tokens, bounded output queues, and consistent stop criteria. Emit per-call counters, timing, and error totals into the scorecard/history JSONL with bounded cardinality.
- **Metric target:** <= 2% overhead vs direct loop, 100% cancellation within 50 ms, and 0 leaks; 100% required JSON fields populated with <= 1% runtime overhead

### GAP-0590 (P2, original wave 5)

- **File:** `src/wubu_model.c`
- **Weakness:** Generation paths duplicate stop-token, seed, and cache handling, and streaming has no backpressure or cancellation contract. State or configuration for wubu_generate, wubu_generate_stream, wubu_generate_speculative is not serialized and replay-verified, preventing reproducible resume.
- **Fix:** Unify decoding behind one state machine with cancellation tokens, bounded output queues, and consistent stop criteria. Add a CRC-protected self-describing checkpoint section and replay identical inputs after reload.
- **Metric target:** <= 2% overhead vs direct loop, 100% cancellation within 50 ms, and 0 leaks; 100% bit-exact state roundtrip and 100% corrupt-CRC rejection

### GAP-0879 (P2, original wave 5)

- **File:** `src/wubu_model.c`
- **Weakness:** Checkpoint serialization is monolithic and does not include quantization metadata or streaming mmap tensor offsets. The wubu_save, wubu_load, wubu_load_mmap, wubu_load_with_config path emits no structured counters, so regressions in errors, cycles, or memory are invisible to scorecards.
- **Fix:** Add per-tensor mmap offsets, quantization descriptors, and CRC-verified section tables. Emit per-call counters, timing, and error totals into the scorecard/history JSONL with bounded cardinality.
- **Metric target:** <= 50 ms open-to-first-token on a 1 GB checkpoint and 100% CRC verification; 100% required JSON fields populated with <= 1% runtime overhead

### GAP-0880 (P2, original wave 5)

- **File:** `src/wubu_model.c`
- **Weakness:** Checkpoint serialization is monolithic and does not include quantization metadata or streaming mmap tensor offsets. State or configuration for wubu_save, wubu_load, wubu_load_mmap, wubu_load_with_config is not serialized and replay-verified, preventing reproducible resume.
- **Fix:** Add per-tensor mmap offsets, quantization descriptors, and CRC-verified section tables. Add a CRC-protected self-describing checkpoint section and replay identical inputs after reload.
- **Metric target:** <= 50 ms open-to-first-token on a 1 GB checkpoint and 100% CRC verification; 100% bit-exact state roundtrip and 100% corrupt-CRC rejection

## Required gates (run inside this worktree)

- `make clean && make -j4 all && make -j4 fast` (0 warnings, `-Werror`)
- `make -j4 test` (100% pass)
- `make -j4 san` (ASan + UBSan + LSan, 0 leaks, 0 UB)
- `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` (100% pass)
- `python3 scripts/wubu_gap_orchestrator.py --self-test`

Commit cleanly on your branch. Do not push. Do not rewrite history.
