# WuBu Swarm Wave Lane wave_06_lane_5

Wave: `wave_06`  |  Lane: 5  |  Priority mix: {"P0": 6, "P1": 4, "P2": 0}

## File locks (exclusive, conflict-free)

You may ONLY modify these paths:

- `src/wubu_opt.c`

Do NOT edit `Makefile`, `src/wubu_main.c`, `include/wubu_model.h`, or
`scripts/wubu_regression_eval.sh` unless that exact path is listed above.
Shared integration files are reserved for the lane that owns them in this wave;
cross-lane edits are the #1 cause of merge conflicts and are forbidden here.

## Gaps assigned to this lane

### GAP-0113 (P0, original wave 2)

- **File:** `src/wubu_opt.c`
- **Weakness:** Schedules have no per-parameter-group curvature scaling, and zclip uses one global scale that ignores the layer norm distribution. There is no independent differential or brute-force oracle for wubu_lr_wsd, wubu_lr_warmup_cosine, wubu_zclip_scale, so silent drift from the reference math is undetected.
- **Fix:** Add per-group schedule composition and curvature-aware zclip with explicit warmup and decay contract tests. Add finite-difference or brute-force reference tests for wubu_lr_wsd, wubu_lr_warmup_cosine, wubu_zclip_scale over multiple seeds with tolerance assertions.
- **Metric target:** learning-rate continuity error <= 1e-12 at boundaries and 0 loss spikes over a 5k-step sweep; max relative error <= 1e-4 for numeric paths and exact match 100% for discrete paths

### GAP-0114 (P0, original wave 2)

- **File:** `src/wubu_opt.c`
- **Weakness:** Schedules have no per-parameter-group curvature scaling, and zclip uses one global scale that ignores the layer norm distribution. No deterministic malformed-input fuzz or regression fixture is wired into the gate for wubu_lr_wsd, wubu_lr_warmup_cosine, wubu_zclip_scale.
- **Fix:** Add per-group schedule composition and curvature-aware zclip with explicit warmup and decay contract tests. Add a deterministic fuzz corpus and fast regression fixture for wubu_lr_wsd, wubu_lr_warmup_cosine, wubu_zclip_scale to scripts/wubu_regression_eval.sh.
- **Metric target:** learning-rate continuity error <= 1e-12 at boundaries and 0 loss spikes over a 5k-step sweep; fuzz and regression gate 100% pass in <= 2 s per suite with 0 leaks or sanitizer findings

### GAP-0123 (P0, original wave 2)

- **File:** `src/wubu_opt.c`
- **Weakness:** Newton-Schulz iteration count is estimated only from aspect ratio, with no orthogonality convergence check or fallback path. There is no independent differential or brute-force oracle for wubu_newton_schulz5, wubu_ns_orient_gram_f64, wubu_newton_schulz_quintic_auto, so silent drift from the reference math is undetected.
- **Fix:** Measure orthogonality residual after each iteration, early-exit below tolerance, and fall back to quintic coefficients. Add finite-difference or brute-force reference tests for wubu_newton_schulz5, wubu_ns_orient_gram_f64, wubu_newton_schulz_quintic_auto over multiple seeds with tolerance assertions.
- **Metric target:** orthogonality residual <= 1e-3 with mean iteration count <= 5; max relative error <= 1e-4 for numeric paths and exact match 100% for discrete paths

### GAP-0124 (P0, original wave 2)

- **File:** `src/wubu_opt.c`
- **Weakness:** Newton-Schulz iteration count is estimated only from aspect ratio, with no orthogonality convergence check or fallback path. No deterministic malformed-input fuzz or regression fixture is wired into the gate for wubu_newton_schulz5, wubu_ns_orient_gram_f64, wubu_newton_schulz_quintic_auto.
- **Fix:** Measure orthogonality residual after each iteration, early-exit below tolerance, and fall back to quintic coefficients. Add a deterministic fuzz corpus and fast regression fixture for wubu_newton_schulz5, wubu_ns_orient_gram_f64, wubu_newton_schulz_quintic_auto to scripts/wubu_regression_eval.sh.
- **Metric target:** orthogonality residual <= 1e-3 with mean iteration count <= 5; fuzz and regression gate 100% pass in <= 2 s per suite with 0 leaks or sanitizer findings

### GAP-0133 (P0, original wave 2)

- **File:** `src/wubu_opt.c`
- **Weakness:** Muon Io scaling and cautious masking run as separate full-matrix passes, and row normalization recomputes row RMS twice per step. There is no independent differential or brute-force oracle for wubu_cautious_mask_apply, wubu_normuon_row_normalize, wubu_muon_io_scale, so silent drift from the reference math is undetected.
- **Fix:** Fuse masking, row normalization, and Io scaling into one cache-resident pass with a shared row statistic. Add finite-difference or brute-force reference tests for wubu_cautious_mask_apply, wubu_normuon_row_normalize, wubu_muon_io_scale over multiple seeds with tolerance assertions.
- **Metric target:** >= 1.5x optimizer step throughput and bit-identical parameter updates vs reference; max relative error <= 1e-4 for numeric paths and exact match 100% for discrete paths

### GAP-0134 (P0, original wave 2)

- **File:** `src/wubu_opt.c`
- **Weakness:** Muon Io scaling and cautious masking run as separate full-matrix passes, and row normalization recomputes row RMS twice per step. No deterministic malformed-input fuzz or regression fixture is wired into the gate for wubu_cautious_mask_apply, wubu_normuon_row_normalize, wubu_muon_io_scale.
- **Fix:** Fuse masking, row normalization, and Io scaling into one cache-resident pass with a shared row statistic. Add a deterministic fuzz corpus and fast regression fixture for wubu_cautious_mask_apply, wubu_normuon_row_normalize, wubu_muon_io_scale to scripts/wubu_regression_eval.sh.
- **Metric target:** >= 1.5x optimizer step throughput and bit-identical parameter updates vs reference; fuzz and regression gate 100% pass in <= 2 s per suite with 0 leaks or sanitizer findings

### GAP-0105 (P1, original wave 3)

- **File:** `src/wubu_opt.c`
- **Weakness:** Holomorphic gradient accumulation stores a lossy q/r pair per element and clip logic recomputes tangent norms separately from the optimizer step. The wubu_holo_decompose, wubu_holo_reconstruct, wubu_hclip_tangent hot path remains scalar with no runtime AVX2/AVX-512 dispatch or blocked reduction.
- **Fix:** Accumulate compensated fixed-point residuals and fuse the tangent clip into the optimizer update. Add AVX2 and AVX-512 kernels behind runtime ISA dispatch, keep a scalar oracle, and block loops for cache reuse.
- **Metric target:** max gradient reconstruction error <= 1e-6 and clip overhead <= 2%; >= 2.0x throughput vs current scalar path on a representative 4M-element workload

### GAP-0106 (P1, original wave 3)

- **File:** `src/wubu_opt.c`
- **Weakness:** Holomorphic gradient accumulation stores a lossy q/r pair per element and clip logic recomputes tangent norms separately from the optimizer step. The wubu_holo_decompose, wubu_holo_reconstruct, wubu_hclip_tangent path repeatedly reads unpacked, unaligned buffers and allocates scratch per call, increasing cache misses and RSS.
- **Fix:** Accumulate compensated fixed-point residuals and fuse the tangent clip into the optimizer update. Pack operands into 64-byte-aligned tiled buffers, hoist invariants, and use caller-provided bounded scratch.
- **Metric target:** max gradient reconstruction error <= 1e-6 and clip overhead <= 2%; >= 30% lower peak RSS and >= 1.5x cache efficiency on a 4096-token batch

### GAP-0115 (P1, original wave 3)

- **File:** `src/wubu_opt.c`
- **Weakness:** Schedules have no per-parameter-group curvature scaling, and zclip uses one global scale that ignores the layer norm distribution. The wubu_lr_wsd, wubu_lr_warmup_cosine, wubu_zclip_scale hot path remains scalar with no runtime AVX2/AVX-512 dispatch or blocked reduction.
- **Fix:** Add per-group schedule composition and curvature-aware zclip with explicit warmup and decay contract tests. Add AVX2 and AVX-512 kernels behind runtime ISA dispatch, keep a scalar oracle, and block loops for cache reuse.
- **Metric target:** learning-rate continuity error <= 1e-12 at boundaries and 0 loss spikes over a 5k-step sweep; >= 2.0x throughput vs current scalar path on a representative 4M-element workload

### GAP-0116 (P1, original wave 3)

- **File:** `src/wubu_opt.c`
- **Weakness:** Schedules have no per-parameter-group curvature scaling, and zclip uses one global scale that ignores the layer norm distribution. The wubu_lr_wsd, wubu_lr_warmup_cosine, wubu_zclip_scale path repeatedly reads unpacked, unaligned buffers and allocates scratch per call, increasing cache misses and RSS.
- **Fix:** Add per-group schedule composition and curvature-aware zclip with explicit warmup and decay contract tests. Pack operands into 64-byte-aligned tiled buffers, hoist invariants, and use caller-provided bounded scratch.
- **Metric target:** learning-rate continuity error <= 1e-12 at boundaries and 0 loss spikes over a 5k-step sweep; >= 30% lower peak RSS and >= 1.5x cache efficiency on a 4096-token batch

## Required gates (run inside this worktree)

- `make clean && make -j4 all && make -j4 fast` (0 warnings, `-Werror`)
- `make -j4 test` (100% pass)
- `make -j4 san` (ASan + UBSan + LSan, 0 leaks, 0 UB)
- `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` (100% pass)
- `python3 scripts/wubu_gap_orchestrator.py --self-test`

Commit cleanly on your branch. Do not push. Do not rewrite history.
