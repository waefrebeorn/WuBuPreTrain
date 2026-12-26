# WuBu Swarm Wave Lane wave_16_lane_3

Wave: `wave_16`  |  Lane: 3  |  Priority mix: {"P0": 0, "P1": 10, "P2": 0}

## File locks (exclusive, conflict-free)

You may ONLY modify these paths:

- `src/wubu_opt.c`

Do NOT edit `Makefile`, `src/wubu_main.c`, `include/wubu_model.h`, or
`scripts/wubu_regression_eval.sh` unless that exact path is listed above.
Shared integration files are reserved for the lane that owns them in this wave;
cross-lane edits are the #1 cause of merge conflicts and are forbidden here.

## Gaps assigned to this lane

### GAP-0125 (P1, original wave 3)

- **File:** `src/wubu_opt.c`
- **Weakness:** Newton-Schulz iteration count is estimated only from aspect ratio, with no orthogonality convergence check or fallback path. The wubu_newton_schulz5, wubu_ns_orient_gram_f64, wubu_newton_schulz_quintic_auto hot path remains scalar with no runtime AVX2/AVX-512 dispatch or blocked reduction.
- **Fix:** Measure orthogonality residual after each iteration, early-exit below tolerance, and fall back to quintic coefficients. Add AVX2 and AVX-512 kernels behind runtime ISA dispatch, keep a scalar oracle, and block loops for cache reuse.
- **Metric target:** orthogonality residual <= 1e-3 with mean iteration count <= 5; >= 2.0x throughput vs current scalar path on a representative 4M-element workload

### GAP-0126 (P1, original wave 3)

- **File:** `src/wubu_opt.c`
- **Weakness:** Newton-Schulz iteration count is estimated only from aspect ratio, with no orthogonality convergence check or fallback path. The wubu_newton_schulz5, wubu_ns_orient_gram_f64, wubu_newton_schulz_quintic_auto path repeatedly reads unpacked, unaligned buffers and allocates scratch per call, increasing cache misses and RSS.
- **Fix:** Measure orthogonality residual after each iteration, early-exit below tolerance, and fall back to quintic coefficients. Pack operands into 64-byte-aligned tiled buffers, hoist invariants, and use caller-provided bounded scratch.
- **Metric target:** orthogonality residual <= 1e-3 with mean iteration count <= 5; >= 30% lower peak RSS and >= 1.5x cache efficiency on a 4096-token batch

### GAP-0135 (P1, original wave 3)

- **File:** `src/wubu_opt.c`
- **Weakness:** Muon Io scaling and cautious masking run as separate full-matrix passes, and row normalization recomputes row RMS twice per step. The wubu_cautious_mask_apply, wubu_normuon_row_normalize, wubu_muon_io_scale hot path remains scalar with no runtime AVX2/AVX-512 dispatch or blocked reduction.
- **Fix:** Fuse masking, row normalization, and Io scaling into one cache-resident pass with a shared row statistic. Add AVX2 and AVX-512 kernels behind runtime ISA dispatch, keep a scalar oracle, and block loops for cache reuse.
- **Metric target:** >= 1.5x optimizer step throughput and bit-identical parameter updates vs reference; >= 2.0x throughput vs current scalar path on a representative 4M-element workload

### GAP-0136 (P1, original wave 3)

- **File:** `src/wubu_opt.c`
- **Weakness:** Muon Io scaling and cautious masking run as separate full-matrix passes, and row normalization recomputes row RMS twice per step. The wubu_cautious_mask_apply, wubu_normuon_row_normalize, wubu_muon_io_scale path repeatedly reads unpacked, unaligned buffers and allocates scratch per call, increasing cache misses and RSS.
- **Fix:** Fuse masking, row normalization, and Io scaling into one cache-resident pass with a shared row statistic. Pack operands into 64-byte-aligned tiled buffers, hoist invariants, and use caller-provided bounded scratch.
- **Metric target:** >= 1.5x optimizer step throughput and bit-identical parameter updates vs reference; >= 30% lower peak RSS and >= 1.5x cache efficiency on a 4096-token batch

### GAP-0107 (P1, original wave 4)

- **File:** `src/wubu_opt.c`
- **Weakness:** Holomorphic gradient accumulation stores a lossy q/r pair per element and clip logic recomputes tangent norms separately from the optimizer step. Only an f32 path exists for wubu_holo_decompose, wubu_holo_reconstruct, wubu_hclip_tangent; there is no error-bounded fp16/int8/ternary or compact-encoding variant for edge deployment.
- **Fix:** Accumulate compensated fixed-point residuals and fuse the tangent clip into the optimizer update. Add quantized or compact variants with per-row scales and measure error against the f32 or canonical oracle.
- **Metric target:** max gradient reconstruction error <= 1e-6 and clip overhead <= 2%; <= 2% relative error, 100% bit-exact roundtrip, and >= 1.5x throughput at reduced bytes

### GAP-0108 (P1, original wave 4)

- **File:** `src/wubu_opt.c`
- **Weakness:** Holomorphic gradient accumulation stores a lossy q/r pair per element and clip logic recomputes tangent norms separately from the optimizer step. Thresholds in wubu_holo_decompose, wubu_holo_reconstruct, wubu_hclip_tangent are literal constants with no WuBuConfig field, CLI parsing, or range validation.
- **Fix:** Accumulate compensated fixed-point residuals and fuse the tangent clip into the optimizer update. Move every threshold into WuBuConfig, parse a CLI override, validate ranges, and include it in the config fingerprint.
- **Metric target:** max gradient reconstruction error <= 1e-6 and clip overhead <= 2%; 0 hardcoded thresholds in the audited path and 100% config/CLI roundtrip pass

### GAP-0117 (P1, original wave 4)

- **File:** `src/wubu_opt.c`
- **Weakness:** Schedules have no per-parameter-group curvature scaling, and zclip uses one global scale that ignores the layer norm distribution. Only an f32 path exists for wubu_lr_wsd, wubu_lr_warmup_cosine, wubu_zclip_scale; there is no error-bounded fp16/int8/ternary or compact-encoding variant for edge deployment.
- **Fix:** Add per-group schedule composition and curvature-aware zclip with explicit warmup and decay contract tests. Add quantized or compact variants with per-row scales and measure error against the f32 or canonical oracle.
- **Metric target:** learning-rate continuity error <= 1e-12 at boundaries and 0 loss spikes over a 5k-step sweep; <= 2% relative error, 100% bit-exact roundtrip, and >= 1.5x throughput at reduced bytes

### GAP-0118 (P1, original wave 4)

- **File:** `src/wubu_opt.c`
- **Weakness:** Schedules have no per-parameter-group curvature scaling, and zclip uses one global scale that ignores the layer norm distribution. Thresholds in wubu_lr_wsd, wubu_lr_warmup_cosine, wubu_zclip_scale are literal constants with no WuBuConfig field, CLI parsing, or range validation.
- **Fix:** Add per-group schedule composition and curvature-aware zclip with explicit warmup and decay contract tests. Move every threshold into WuBuConfig, parse a CLI override, validate ranges, and include it in the config fingerprint.
- **Metric target:** learning-rate continuity error <= 1e-12 at boundaries and 0 loss spikes over a 5k-step sweep; 0 hardcoded thresholds in the audited path and 100% config/CLI roundtrip pass

### GAP-0127 (P1, original wave 4)

- **File:** `src/wubu_opt.c`
- **Weakness:** Newton-Schulz iteration count is estimated only from aspect ratio, with no orthogonality convergence check or fallback path. Only an f32 path exists for wubu_newton_schulz5, wubu_ns_orient_gram_f64, wubu_newton_schulz_quintic_auto; there is no error-bounded fp16/int8/ternary or compact-encoding variant for edge deployment.
- **Fix:** Measure orthogonality residual after each iteration, early-exit below tolerance, and fall back to quintic coefficients. Add quantized or compact variants with per-row scales and measure error against the f32 or canonical oracle.
- **Metric target:** orthogonality residual <= 1e-3 with mean iteration count <= 5; <= 2% relative error, 100% bit-exact roundtrip, and >= 1.5x throughput at reduced bytes

### GAP-0128 (P1, original wave 4)

- **File:** `src/wubu_opt.c`
- **Weakness:** Newton-Schulz iteration count is estimated only from aspect ratio, with no orthogonality convergence check or fallback path. Thresholds in wubu_newton_schulz5, wubu_ns_orient_gram_f64, wubu_newton_schulz_quintic_auto are literal constants with no WuBuConfig field, CLI parsing, or range validation.
- **Fix:** Measure orthogonality residual after each iteration, early-exit below tolerance, and fall back to quintic coefficients. Move every threshold into WuBuConfig, parse a CLI override, validate ranges, and include it in the config fingerprint.
- **Metric target:** orthogonality residual <= 1e-3 with mean iteration count <= 5; 0 hardcoded thresholds in the audited path and 100% config/CLI roundtrip pass

## Required gates (run inside this worktree)

- `make clean && make -j4 all && make -j4 fast` (0 warnings, `-Werror`)
- `make -j4 test` (100% pass)
- `make -j4 san` (ASan + UBSan + LSan, 0 leaks, 0 UB)
- `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` (100% pass)
- `python3 scripts/wubu_gap_orchestrator.py --self-test`

Commit cleanly on your branch. Do not push. Do not rewrite history.
