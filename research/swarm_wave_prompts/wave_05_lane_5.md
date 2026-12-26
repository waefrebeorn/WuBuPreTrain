# WuBu Swarm Wave Lane wave_05_lane_5

Wave: `wave_05`  |  Lane: 5  |  Priority mix: {"P0": 10, "P1": 0, "P2": 0}

## File locks (exclusive, conflict-free)

You may ONLY modify these paths:

- `src/wubu_opt.c`

Do NOT edit `Makefile`, `src/wubu_main.c`, `include/wubu_model.h`, or
`scripts/wubu_regression_eval.sh` unless that exact path is listed above.
Shared integration files are reserved for the lane that owns them in this wave;
cross-lane edits are the #1 cause of merge conflicts and are forbidden here.

## Gaps assigned to this lane

### GAP-0101 (P0, original wave 1)

- **File:** `src/wubu_opt.c`
- **Weakness:** Holomorphic gradient accumulation stores a lossy q/r pair per element and clip logic recomputes tangent norms separately from the optimizer step. Boundary coverage for wubu_holo_decompose, wubu_holo_reconstruct, wubu_hclip_tangent is missing for empty, singleton, unaligned, non-multiple-width, and capacity-limit inputs.
- **Fix:** Accumulate compensated fixed-point residuals and fuse the tangent clip into the optimizer update. Add explicit boundary cases and scalar fallbacks for each edge shape, returning deterministic error codes.
- **Metric target:** max gradient reconstruction error <= 1e-6 and clip overhead <= 2%; all 1,000 boundary and fuzz lengths handled with 0 memory faults and 100% pass

### GAP-0102 (P0, original wave 1)

- **File:** `src/wubu_opt.c`
- **Weakness:** Holomorphic gradient accumulation stores a lossy q/r pair per element and clip logic recomputes tangent norms separately from the optimizer step. No finite-value, norm, or epsilon guard exists around wubu_holo_decompose, wubu_holo_reconstruct, wubu_hclip_tangent at curvature and scale extremes, so NaN/Inf can propagate silently.
- **Fix:** Accumulate compensated fixed-point residuals and fuse the tangent clip into the optimizer update. Add finite checks, config-derived norm clamps, epsilon floors, and early structured errors.
- **Metric target:** max gradient reconstruction error <= 1e-6 and clip overhead <= 2%; 0 NaN/Inf over 10,000 randomized extreme-scale inputs and max_bn2 <= 0.999

### GAP-0111 (P0, original wave 1)

- **File:** `src/wubu_opt.c`
- **Weakness:** Schedules have no per-parameter-group curvature scaling, and zclip uses one global scale that ignores the layer norm distribution. Boundary coverage for wubu_lr_wsd, wubu_lr_warmup_cosine, wubu_zclip_scale is missing for empty, singleton, unaligned, non-multiple-width, and capacity-limit inputs.
- **Fix:** Add per-group schedule composition and curvature-aware zclip with explicit warmup and decay contract tests. Add explicit boundary cases and scalar fallbacks for each edge shape, returning deterministic error codes.
- **Metric target:** learning-rate continuity error <= 1e-12 at boundaries and 0 loss spikes over a 5k-step sweep; all 1,000 boundary and fuzz lengths handled with 0 memory faults and 100% pass

### GAP-0112 (P0, original wave 1)

- **File:** `src/wubu_opt.c`
- **Weakness:** Schedules have no per-parameter-group curvature scaling, and zclip uses one global scale that ignores the layer norm distribution. No finite-value, norm, or epsilon guard exists around wubu_lr_wsd, wubu_lr_warmup_cosine, wubu_zclip_scale at curvature and scale extremes, so NaN/Inf can propagate silently.
- **Fix:** Add per-group schedule composition and curvature-aware zclip with explicit warmup and decay contract tests. Add finite checks, config-derived norm clamps, epsilon floors, and early structured errors.
- **Metric target:** learning-rate continuity error <= 1e-12 at boundaries and 0 loss spikes over a 5k-step sweep; 0 NaN/Inf over 10,000 randomized extreme-scale inputs and max_bn2 <= 0.999

### GAP-0121 (P0, original wave 1)

- **File:** `src/wubu_opt.c`
- **Weakness:** Newton-Schulz iteration count is estimated only from aspect ratio, with no orthogonality convergence check or fallback path. Boundary coverage for wubu_newton_schulz5, wubu_ns_orient_gram_f64, wubu_newton_schulz_quintic_auto is missing for empty, singleton, unaligned, non-multiple-width, and capacity-limit inputs.
- **Fix:** Measure orthogonality residual after each iteration, early-exit below tolerance, and fall back to quintic coefficients. Add explicit boundary cases and scalar fallbacks for each edge shape, returning deterministic error codes.
- **Metric target:** orthogonality residual <= 1e-3 with mean iteration count <= 5; all 1,000 boundary and fuzz lengths handled with 0 memory faults and 100% pass

### GAP-0122 (P0, original wave 1)

- **File:** `src/wubu_opt.c`
- **Weakness:** Newton-Schulz iteration count is estimated only from aspect ratio, with no orthogonality convergence check or fallback path. No finite-value, norm, or epsilon guard exists around wubu_newton_schulz5, wubu_ns_orient_gram_f64, wubu_newton_schulz_quintic_auto at curvature and scale extremes, so NaN/Inf can propagate silently.
- **Fix:** Measure orthogonality residual after each iteration, early-exit below tolerance, and fall back to quintic coefficients. Add finite checks, config-derived norm clamps, epsilon floors, and early structured errors.
- **Metric target:** orthogonality residual <= 1e-3 with mean iteration count <= 5; 0 NaN/Inf over 10,000 randomized extreme-scale inputs and max_bn2 <= 0.999

### GAP-0131 (P0, original wave 1)

- **File:** `src/wubu_opt.c`
- **Weakness:** Muon Io scaling and cautious masking run as separate full-matrix passes, and row normalization recomputes row RMS twice per step. Boundary coverage for wubu_cautious_mask_apply, wubu_normuon_row_normalize, wubu_muon_io_scale is missing for empty, singleton, unaligned, non-multiple-width, and capacity-limit inputs.
- **Fix:** Fuse masking, row normalization, and Io scaling into one cache-resident pass with a shared row statistic. Add explicit boundary cases and scalar fallbacks for each edge shape, returning deterministic error codes.
- **Metric target:** >= 1.5x optimizer step throughput and bit-identical parameter updates vs reference; all 1,000 boundary and fuzz lengths handled with 0 memory faults and 100% pass

### GAP-0132 (P0, original wave 1)

- **File:** `src/wubu_opt.c`
- **Weakness:** Muon Io scaling and cautious masking run as separate full-matrix passes, and row normalization recomputes row RMS twice per step. No finite-value, norm, or epsilon guard exists around wubu_cautious_mask_apply, wubu_normuon_row_normalize, wubu_muon_io_scale at curvature and scale extremes, so NaN/Inf can propagate silently.
- **Fix:** Fuse masking, row normalization, and Io scaling into one cache-resident pass with a shared row statistic. Add finite checks, config-derived norm clamps, epsilon floors, and early structured errors.
- **Metric target:** >= 1.5x optimizer step throughput and bit-identical parameter updates vs reference; 0 NaN/Inf over 10,000 randomized extreme-scale inputs and max_bn2 <= 0.999

### GAP-0103 (P0, original wave 2)

- **File:** `src/wubu_opt.c`
- **Weakness:** Holomorphic gradient accumulation stores a lossy q/r pair per element and clip logic recomputes tangent norms separately from the optimizer step. There is no independent differential or brute-force oracle for wubu_holo_decompose, wubu_holo_reconstruct, wubu_hclip_tangent, so silent drift from the reference math is undetected.
- **Fix:** Accumulate compensated fixed-point residuals and fuse the tangent clip into the optimizer update. Add finite-difference or brute-force reference tests for wubu_holo_decompose, wubu_holo_reconstruct, wubu_hclip_tangent over multiple seeds with tolerance assertions.
- **Metric target:** max gradient reconstruction error <= 1e-6 and clip overhead <= 2%; max relative error <= 1e-4 for numeric paths and exact match 100% for discrete paths

### GAP-0104 (P0, original wave 2)

- **File:** `src/wubu_opt.c`
- **Weakness:** Holomorphic gradient accumulation stores a lossy q/r pair per element and clip logic recomputes tangent norms separately from the optimizer step. No deterministic malformed-input fuzz or regression fixture is wired into the gate for wubu_holo_decompose, wubu_holo_reconstruct, wubu_hclip_tangent.
- **Fix:** Accumulate compensated fixed-point residuals and fuse the tangent clip into the optimizer update. Add a deterministic fuzz corpus and fast regression fixture for wubu_holo_decompose, wubu_holo_reconstruct, wubu_hclip_tangent to scripts/wubu_regression_eval.sh.
- **Metric target:** max gradient reconstruction error <= 1e-6 and clip overhead <= 2%; fuzz and regression gate 100% pass in <= 2 s per suite with 0 leaks or sanitizer findings

## Required gates (run inside this worktree)

- `make clean && make -j4 all && make -j4 fast` (0 warnings, `-Werror`)
- `make -j4 test` (100% pass)
- `make -j4 san` (ASan + UBSan + LSan, 0 leaks, 0 UB)
- `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` (100% pass)
- `python3 scripts/wubu_gap_orchestrator.py --self-test`

Commit cleanly on your branch. Do not push. Do not rewrite history.
