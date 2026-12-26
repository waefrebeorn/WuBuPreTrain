# WuBu Swarm Wave Lane wave_11_lane_3

Wave: `wave_11`  |  Lane: 3  |  Priority mix: {"P0": 4, "P1": 4, "P2": 2}

## File locks (exclusive, conflict-free)

You may ONLY modify these paths:

- `src/wubu_omni_systems.c`

Do NOT edit `Makefile`, `src/wubu_main.c`, `include/wubu_model.h`, or
`scripts/wubu_regression_eval.sh` unless that exact path is listed above.
Shared integration files are reserved for the lane that owns them in this wave;
cross-lane edits are the #1 cause of merge conflicts and are forbidden here.

## Gaps assigned to this lane

### GAP-0771 (P0, original wave 1)

- **File:** `src/wubu_omni_systems.c`
- **Weakness:** Vision and audio utility kernels are scalar reference implementations and lack vectorized batch processing and NHWC layout. Boundary coverage for wubu_sys_kernel_patchify_rgb, wubu_sys_kernel_depthwise_conv2d, wubu_sys_tubelet_project_f32, wubu_sys_fft_radix2 is missing for empty, singleton, unaligned, non-multiple-width, and capacity-limit inputs.
- **Fix:** Promote them to batched SIMD kernels with NHWC layout and NHWC/NCHW conversion helpers. Add explicit boundary cases and scalar fallbacks for each edge shape, returning deterministic error codes.
- **Metric target:** >= 2x depthwise-conv throughput and >= 4x patchify throughput; all 1,000 boundary and fuzz lengths handled with 0 memory faults and 100% pass

### GAP-0772 (P0, original wave 1)

- **File:** `src/wubu_omni_systems.c`
- **Weakness:** Vision and audio utility kernels are scalar reference implementations and lack vectorized batch processing and NHWC layout. No finite-value, norm, or epsilon guard exists around wubu_sys_kernel_patchify_rgb, wubu_sys_kernel_depthwise_conv2d, wubu_sys_tubelet_project_f32, wubu_sys_fft_radix2 at curvature and scale extremes, so NaN/Inf can propagate silently.
- **Fix:** Promote them to batched SIMD kernels with NHWC layout and NHWC/NCHW conversion helpers. Add finite checks, config-derived norm clamps, epsilon floors, and early structured errors.
- **Metric target:** >= 2x depthwise-conv throughput and >= 4x patchify throughput; 0 NaN/Inf over 10,000 randomized extreme-scale inputs and max_bn2 <= 0.999

### GAP-0773 (P0, original wave 2)

- **File:** `src/wubu_omni_systems.c`
- **Weakness:** Vision and audio utility kernels are scalar reference implementations and lack vectorized batch processing and NHWC layout. There is no independent differential or brute-force oracle for wubu_sys_kernel_patchify_rgb, wubu_sys_kernel_depthwise_conv2d, wubu_sys_tubelet_project_f32, wubu_sys_fft_radix2, so silent drift from the reference math is undetected.
- **Fix:** Promote them to batched SIMD kernels with NHWC layout and NHWC/NCHW conversion helpers. Add finite-difference or brute-force reference tests for wubu_sys_kernel_patchify_rgb, wubu_sys_kernel_depthwise_conv2d, wubu_sys_tubelet_project_f32, wubu_sys_fft_radix2 over multiple seeds with tolerance assertions.
- **Metric target:** >= 2x depthwise-conv throughput and >= 4x patchify throughput; max relative error <= 1e-4 for numeric paths and exact match 100% for discrete paths

### GAP-0774 (P0, original wave 2)

- **File:** `src/wubu_omni_systems.c`
- **Weakness:** Vision and audio utility kernels are scalar reference implementations and lack vectorized batch processing and NHWC layout. No deterministic malformed-input fuzz or regression fixture is wired into the gate for wubu_sys_kernel_patchify_rgb, wubu_sys_kernel_depthwise_conv2d, wubu_sys_tubelet_project_f32, wubu_sys_fft_radix2.
- **Fix:** Promote them to batched SIMD kernels with NHWC layout and NHWC/NCHW conversion helpers. Add a deterministic fuzz corpus and fast regression fixture for wubu_sys_kernel_patchify_rgb, wubu_sys_kernel_depthwise_conv2d, wubu_sys_tubelet_project_f32, wubu_sys_fft_radix2 to scripts/wubu_regression_eval.sh.
- **Metric target:** >= 2x depthwise-conv throughput and >= 4x patchify throughput; fuzz and regression gate 100% pass in <= 2 s per suite with 0 leaks or sanitizer findings

### GAP-0775 (P1, original wave 3)

- **File:** `src/wubu_omni_systems.c`
- **Weakness:** Vision and audio utility kernels are scalar reference implementations and lack vectorized batch processing and NHWC layout. The wubu_sys_kernel_patchify_rgb, wubu_sys_kernel_depthwise_conv2d, wubu_sys_tubelet_project_f32, wubu_sys_fft_radix2 hot path remains scalar with no runtime AVX2/AVX-512 dispatch or blocked reduction.
- **Fix:** Promote them to batched SIMD kernels with NHWC layout and NHWC/NCHW conversion helpers. Add AVX2 and AVX-512 kernels behind runtime ISA dispatch, keep a scalar oracle, and block loops for cache reuse.
- **Metric target:** >= 2x depthwise-conv throughput and >= 4x patchify throughput; >= 2.0x throughput vs current scalar path on a representative 4M-element workload

### GAP-0776 (P1, original wave 3)

- **File:** `src/wubu_omni_systems.c`
- **Weakness:** Vision and audio utility kernels are scalar reference implementations and lack vectorized batch processing and NHWC layout. The wubu_sys_kernel_patchify_rgb, wubu_sys_kernel_depthwise_conv2d, wubu_sys_tubelet_project_f32, wubu_sys_fft_radix2 path repeatedly reads unpacked, unaligned buffers and allocates scratch per call, increasing cache misses and RSS.
- **Fix:** Promote them to batched SIMD kernels with NHWC layout and NHWC/NCHW conversion helpers. Pack operands into 64-byte-aligned tiled buffers, hoist invariants, and use caller-provided bounded scratch.
- **Metric target:** >= 2x depthwise-conv throughput and >= 4x patchify throughput; >= 30% lower peak RSS and >= 1.5x cache efficiency on a 4096-token batch

### GAP-0777 (P1, original wave 4)

- **File:** `src/wubu_omni_systems.c`
- **Weakness:** Vision and audio utility kernels are scalar reference implementations and lack vectorized batch processing and NHWC layout. Only an f32 path exists for wubu_sys_kernel_patchify_rgb, wubu_sys_kernel_depthwise_conv2d, wubu_sys_tubelet_project_f32, wubu_sys_fft_radix2; there is no error-bounded fp16/int8/ternary or compact-encoding variant for edge deployment.
- **Fix:** Promote them to batched SIMD kernels with NHWC layout and NHWC/NCHW conversion helpers. Add quantized or compact variants with per-row scales and measure error against the f32 or canonical oracle.
- **Metric target:** >= 2x depthwise-conv throughput and >= 4x patchify throughput; <= 2% relative error, 100% bit-exact roundtrip, and >= 1.5x throughput at reduced bytes

### GAP-0778 (P1, original wave 4)

- **File:** `src/wubu_omni_systems.c`
- **Weakness:** Vision and audio utility kernels are scalar reference implementations and lack vectorized batch processing and NHWC layout. Thresholds in wubu_sys_kernel_patchify_rgb, wubu_sys_kernel_depthwise_conv2d, wubu_sys_tubelet_project_f32, wubu_sys_fft_radix2 are literal constants with no WuBuConfig field, CLI parsing, or range validation.
- **Fix:** Promote them to batched SIMD kernels with NHWC layout and NHWC/NCHW conversion helpers. Move every threshold into WuBuConfig, parse a CLI override, validate ranges, and include it in the config fingerprint.
- **Metric target:** >= 2x depthwise-conv throughput and >= 4x patchify throughput; 0 hardcoded thresholds in the audited path and 100% config/CLI roundtrip pass

### GAP-0779 (P2, original wave 5)

- **File:** `src/wubu_omni_systems.c`
- **Weakness:** Vision and audio utility kernels are scalar reference implementations and lack vectorized batch processing and NHWC layout. The wubu_sys_kernel_patchify_rgb, wubu_sys_kernel_depthwise_conv2d, wubu_sys_tubelet_project_f32, wubu_sys_fft_radix2 path emits no structured counters, so regressions in errors, cycles, or memory are invisible to scorecards.
- **Fix:** Promote them to batched SIMD kernels with NHWC layout and NHWC/NCHW conversion helpers. Emit per-call counters, timing, and error totals into the scorecard/history JSONL with bounded cardinality.
- **Metric target:** >= 2x depthwise-conv throughput and >= 4x patchify throughput; 100% required JSON fields populated with <= 1% runtime overhead

### GAP-0780 (P2, original wave 5)

- **File:** `src/wubu_omni_systems.c`
- **Weakness:** Vision and audio utility kernels are scalar reference implementations and lack vectorized batch processing and NHWC layout. State or configuration for wubu_sys_kernel_patchify_rgb, wubu_sys_kernel_depthwise_conv2d, wubu_sys_tubelet_project_f32, wubu_sys_fft_radix2 is not serialized and replay-verified, preventing reproducible resume.
- **Fix:** Promote them to batched SIMD kernels with NHWC layout and NHWC/NCHW conversion helpers. Add a CRC-protected self-describing checkpoint section and replay identical inputs after reload.
- **Metric target:** >= 2x depthwise-conv throughput and >= 4x patchify throughput; 100% bit-exact state roundtrip and 100% corrupt-CRC rejection

## Required gates (run inside this worktree)

- `make clean && make -j4 all && make -j4 fast` (0 warnings, `-Werror`)
- `make -j4 test` (100% pass)
- `make -j4 san` (ASan + UBSan + LSan, 0 leaks, 0 UB)
- `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` (100% pass)
- `python3 scripts/wubu_gap_orchestrator.py --self-test`

Commit cleanly on your branch. Do not push. Do not rewrite history.
