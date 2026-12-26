# WuBu Swarm Wave Lane wave_18_lane_4

Wave: `wave_18`  |  Lane: 4  |  Priority mix: {"P0": 0, "P1": 2, "P2": 8}

## File locks (exclusive, conflict-free)

You may ONLY modify these paths:

- `src/wubu_opt.c`

Do NOT edit `Makefile`, `src/wubu_main.c`, `include/wubu_model.h`, or
`scripts/wubu_regression_eval.sh` unless that exact path is listed above.
Shared integration files are reserved for the lane that owns them in this wave;
cross-lane edits are the #1 cause of merge conflicts and are forbidden here.

## Gaps assigned to this lane

### GAP-0137 (P1, original wave 4)

- **File:** `src/wubu_opt.c`
- **Weakness:** Muon Io scaling and cautious masking run as separate full-matrix passes, and row normalization recomputes row RMS twice per step. Only an f32 path exists for wubu_cautious_mask_apply, wubu_normuon_row_normalize, wubu_muon_io_scale; there is no error-bounded fp16/int8/ternary or compact-encoding variant for edge deployment.
- **Fix:** Fuse masking, row normalization, and Io scaling into one cache-resident pass with a shared row statistic. Add quantized or compact variants with per-row scales and measure error against the f32 or canonical oracle.
- **Metric target:** >= 1.5x optimizer step throughput and bit-identical parameter updates vs reference; <= 2% relative error, 100% bit-exact roundtrip, and >= 1.5x throughput at reduced bytes

### GAP-0138 (P1, original wave 4)

- **File:** `src/wubu_opt.c`
- **Weakness:** Muon Io scaling and cautious masking run as separate full-matrix passes, and row normalization recomputes row RMS twice per step. Thresholds in wubu_cautious_mask_apply, wubu_normuon_row_normalize, wubu_muon_io_scale are literal constants with no WuBuConfig field, CLI parsing, or range validation.
- **Fix:** Fuse masking, row normalization, and Io scaling into one cache-resident pass with a shared row statistic. Move every threshold into WuBuConfig, parse a CLI override, validate ranges, and include it in the config fingerprint.
- **Metric target:** >= 1.5x optimizer step throughput and bit-identical parameter updates vs reference; 0 hardcoded thresholds in the audited path and 100% config/CLI roundtrip pass

### GAP-0109 (P2, original wave 5)

- **File:** `src/wubu_opt.c`
- **Weakness:** Holomorphic gradient accumulation stores a lossy q/r pair per element and clip logic recomputes tangent norms separately from the optimizer step. The wubu_holo_decompose, wubu_holo_reconstruct, wubu_hclip_tangent path emits no structured counters, so regressions in errors, cycles, or memory are invisible to scorecards.
- **Fix:** Accumulate compensated fixed-point residuals and fuse the tangent clip into the optimizer update. Emit per-call counters, timing, and error totals into the scorecard/history JSONL with bounded cardinality.
- **Metric target:** max gradient reconstruction error <= 1e-6 and clip overhead <= 2%; 100% required JSON fields populated with <= 1% runtime overhead

### GAP-0110 (P2, original wave 5)

- **File:** `src/wubu_opt.c`
- **Weakness:** Holomorphic gradient accumulation stores a lossy q/r pair per element and clip logic recomputes tangent norms separately from the optimizer step. State or configuration for wubu_holo_decompose, wubu_holo_reconstruct, wubu_hclip_tangent is not serialized and replay-verified, preventing reproducible resume.
- **Fix:** Accumulate compensated fixed-point residuals and fuse the tangent clip into the optimizer update. Add a CRC-protected self-describing checkpoint section and replay identical inputs after reload.
- **Metric target:** max gradient reconstruction error <= 1e-6 and clip overhead <= 2%; 100% bit-exact state roundtrip and 100% corrupt-CRC rejection

### GAP-0119 (P2, original wave 5)

- **File:** `src/wubu_opt.c`
- **Weakness:** Schedules have no per-parameter-group curvature scaling, and zclip uses one global scale that ignores the layer norm distribution. The wubu_lr_wsd, wubu_lr_warmup_cosine, wubu_zclip_scale path emits no structured counters, so regressions in errors, cycles, or memory are invisible to scorecards.
- **Fix:** Add per-group schedule composition and curvature-aware zclip with explicit warmup and decay contract tests. Emit per-call counters, timing, and error totals into the scorecard/history JSONL with bounded cardinality.
- **Metric target:** learning-rate continuity error <= 1e-12 at boundaries and 0 loss spikes over a 5k-step sweep; 100% required JSON fields populated with <= 1% runtime overhead

### GAP-0120 (P2, original wave 5)

- **File:** `src/wubu_opt.c`
- **Weakness:** Schedules have no per-parameter-group curvature scaling, and zclip uses one global scale that ignores the layer norm distribution. State or configuration for wubu_lr_wsd, wubu_lr_warmup_cosine, wubu_zclip_scale is not serialized and replay-verified, preventing reproducible resume.
- **Fix:** Add per-group schedule composition and curvature-aware zclip with explicit warmup and decay contract tests. Add a CRC-protected self-describing checkpoint section and replay identical inputs after reload.
- **Metric target:** learning-rate continuity error <= 1e-12 at boundaries and 0 loss spikes over a 5k-step sweep; 100% bit-exact state roundtrip and 100% corrupt-CRC rejection

### GAP-0129 (P2, original wave 5)

- **File:** `src/wubu_opt.c`
- **Weakness:** Newton-Schulz iteration count is estimated only from aspect ratio, with no orthogonality convergence check or fallback path. The wubu_newton_schulz5, wubu_ns_orient_gram_f64, wubu_newton_schulz_quintic_auto path emits no structured counters, so regressions in errors, cycles, or memory are invisible to scorecards.
- **Fix:** Measure orthogonality residual after each iteration, early-exit below tolerance, and fall back to quintic coefficients. Emit per-call counters, timing, and error totals into the scorecard/history JSONL with bounded cardinality.
- **Metric target:** orthogonality residual <= 1e-3 with mean iteration count <= 5; 100% required JSON fields populated with <= 1% runtime overhead

### GAP-0130 (P2, original wave 5)

- **File:** `src/wubu_opt.c`
- **Weakness:** Newton-Schulz iteration count is estimated only from aspect ratio, with no orthogonality convergence check or fallback path. State or configuration for wubu_newton_schulz5, wubu_ns_orient_gram_f64, wubu_newton_schulz_quintic_auto is not serialized and replay-verified, preventing reproducible resume.
- **Fix:** Measure orthogonality residual after each iteration, early-exit below tolerance, and fall back to quintic coefficients. Add a CRC-protected self-describing checkpoint section and replay identical inputs after reload.
- **Metric target:** orthogonality residual <= 1e-3 with mean iteration count <= 5; 100% bit-exact state roundtrip and 100% corrupt-CRC rejection

### GAP-0139 (P2, original wave 5)

- **File:** `src/wubu_opt.c`
- **Weakness:** Muon Io scaling and cautious masking run as separate full-matrix passes, and row normalization recomputes row RMS twice per step. The wubu_cautious_mask_apply, wubu_normuon_row_normalize, wubu_muon_io_scale path emits no structured counters, so regressions in errors, cycles, or memory are invisible to scorecards.
- **Fix:** Fuse masking, row normalization, and Io scaling into one cache-resident pass with a shared row statistic. Emit per-call counters, timing, and error totals into the scorecard/history JSONL with bounded cardinality.
- **Metric target:** >= 1.5x optimizer step throughput and bit-identical parameter updates vs reference; 100% required JSON fields populated with <= 1% runtime overhead

### GAP-0140 (P2, original wave 5)

- **File:** `src/wubu_opt.c`
- **Weakness:** Muon Io scaling and cautious masking run as separate full-matrix passes, and row normalization recomputes row RMS twice per step. State or configuration for wubu_cautious_mask_apply, wubu_normuon_row_normalize, wubu_muon_io_scale is not serialized and replay-verified, preventing reproducible resume.
- **Fix:** Fuse masking, row normalization, and Io scaling into one cache-resident pass with a shared row statistic. Add a CRC-protected self-describing checkpoint section and replay identical inputs after reload.
- **Metric target:** >= 1.5x optimizer step throughput and bit-identical parameter updates vs reference; 100% bit-exact state roundtrip and 100% corrupt-CRC rejection

## Required gates (run inside this worktree)

- `make clean && make -j4 all && make -j4 fast` (0 warnings, `-Werror`)
- `make -j4 test` (100% pass)
- `make -j4 san` (ASan + UBSan + LSan, 0 leaks, 0 UB)
- `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` (100% pass)
- `python3 scripts/wubu_gap_orchestrator.py --self-test`

Commit cleanly on your branch. Do not push. Do not rewrite history.
