# WuBu Swarm Wave Lane wave_02_lane_1

Wave: `wave_02`  |  Lane: 1  |  Priority mix: {"P0": 10, "P1": 0, "P2": 0}

## File locks (exclusive, conflict-free)

You may ONLY modify these paths:

- `src/wubu_omni.c`
- `src/wubu_omni_unify.c`

Do NOT edit `Makefile`, `src/wubu_main.c`, `include/wubu_model.h`, or
`scripts/wubu_regression_eval.sh` unless that exact path is listed above.
Shared integration files are reserved for the lane that owns them in this wave;
cross-lane edits are the #1 cause of merge conflicts and are forbidden here.

## Gaps assigned to this lane

### GAP-0741 (P0, original wave 1)

- **File:** `src/wubu_omni.c`
- **Weakness:** FSQ codebooks are configured per call with no learned codebook occupancy diagnostics or code-temperature annealing. Boundary coverage for wubu_omni_fsq_encode, wubu_omni_fsq_decode, wubu_omni_fsq_backward_ste is missing for empty, singleton, unaligned, non-multiple-width, and capacity-limit inputs.
- **Fix:** Add occupancy telemetry, codebook reseeding, and annealed straight-through gradients. Add explicit boundary cases and scalar fallbacks for each edge shape, returning deterministic error codes.
- **Metric target:** >= 90% codebook utilization and 0 dead code indices after 1k steps; all 1,000 boundary and fuzz lengths handled with 0 memory faults and 100% pass

### GAP-0742 (P0, original wave 1)

- **File:** `src/wubu_omni.c`
- **Weakness:** FSQ codebooks are configured per call with no learned codebook occupancy diagnostics or code-temperature annealing. No finite-value, norm, or epsilon guard exists around wubu_omni_fsq_encode, wubu_omni_fsq_decode, wubu_omni_fsq_backward_ste at curvature and scale extremes, so NaN/Inf can propagate silently.
- **Fix:** Add occupancy telemetry, codebook reseeding, and annealed straight-through gradients. Add finite checks, config-derived norm clamps, epsilon floors, and early structured errors.
- **Metric target:** >= 90% codebook utilization and 0 dead code indices after 1k steps; 0 NaN/Inf over 10,000 randomized extreme-scale inputs and max_bn2 <= 0.999

### GAP-0751 (P0, original wave 1)

- **File:** `src/wubu_omni.c, src/wubu_omni_unify.c`
- **Weakness:** Audio-in-RGB encoding and Zephyr phase loss are separate paths with different time alignment and no end-to-end roundtrip SNR gate. Boundary coverage for wubu_omni_audio_rgb_encode, wubu_omni_audio_rgb_decode, wubu_zephyr_phase_loss_grad is missing for empty, singleton, unaligned, non-multiple-width, and capacity-limit inputs.
- **Fix:** Unify the RGB audio container and phase loss behind one codec contract with roundtrip fidelity gates. Add explicit boundary cases and scalar fallbacks for each edge shape, returning deterministic error codes.
- **Metric target:** roundtrip SNR >= 35 dB and 100% byte-exact container headers; all 1,000 boundary and fuzz lengths handled with 0 memory faults and 100% pass

### GAP-0752 (P0, original wave 1)

- **File:** `src/wubu_omni.c, src/wubu_omni_unify.c`
- **Weakness:** Audio-in-RGB encoding and Zephyr phase loss are separate paths with different time alignment and no end-to-end roundtrip SNR gate. No finite-value, norm, or epsilon guard exists around wubu_omni_audio_rgb_encode, wubu_omni_audio_rgb_decode, wubu_zephyr_phase_loss_grad at curvature and scale extremes, so NaN/Inf can propagate silently.
- **Fix:** Unify the RGB audio container and phase loss behind one codec contract with roundtrip fidelity gates. Add finite checks, config-derived norm clamps, epsilon floors, and early structured errors.
- **Metric target:** roundtrip SNR >= 35 dB and 100% byte-exact container headers; 0 NaN/Inf over 10,000 randomized extreme-scale inputs and max_bn2 <= 0.999

### GAP-0761 (P0, original wave 1)

- **File:** `src/wubu_omni_unify.c`
- **Weakness:** Omni fidelity gates test synthetic probes only and do not cover real-time audio-video alignment, calibration, or cross-modal retrieval recall. Boundary coverage for wubu_omni_audio_fidelity_gate, wubu_omni_visual_fidelity_probe, wubu_omni_mmi_eval, wubu_omni_grounding_gate is missing for empty, singleton, unaligned, non-multiple-width, and capacity-limit inputs.
- **Fix:** Add timestamp-alignment, retrieval-recall, and calibrated-confidence metrics over recorded multimodal fixtures. Add explicit boundary cases and scalar fallbacks for each edge shape, returning deterministic error codes.
- **Metric target:** retrieval recall@5 >= 0.9 and audio-video timestamp error <= 40 ms; all 1,000 boundary and fuzz lengths handled with 0 memory faults and 100% pass

### GAP-0762 (P0, original wave 1)

- **File:** `src/wubu_omni_unify.c`
- **Weakness:** Omni fidelity gates test synthetic probes only and do not cover real-time audio-video alignment, calibration, or cross-modal retrieval recall. No finite-value, norm, or epsilon guard exists around wubu_omni_audio_fidelity_gate, wubu_omni_visual_fidelity_probe, wubu_omni_mmi_eval, wubu_omni_grounding_gate at curvature and scale extremes, so NaN/Inf can propagate silently.
- **Fix:** Add timestamp-alignment, retrieval-recall, and calibrated-confidence metrics over recorded multimodal fixtures. Add finite checks, config-derived norm clamps, epsilon floors, and early structured errors.
- **Metric target:** retrieval recall@5 >= 0.9 and audio-video timestamp error <= 40 ms; 0 NaN/Inf over 10,000 randomized extreme-scale inputs and max_bn2 <= 0.999

### GAP-0293 (P0, original wave 2)

- **File:** `src/wubu_omni.c`
- **Weakness:** Ball-spin attention caches assume a fixed spin count and have no per-token gating or variable-length cache invalidation. There is no independent differential or brute-force oracle for wubu_omni_ball_spin_forward, wubu_omni_ball_spin_backward, wubu_omni_ball_spin_cache_init, so silent drift from the reference math is undetected.
- **Fix:** Add per-spin gating, variable-length cache invalidation, and masked backward support. Add finite-difference or brute-force reference tests for wubu_omni_ball_spin_forward, wubu_omni_ball_spin_backward, wubu_omni_ball_spin_cache_init over multiple seeds with tolerance assertions.
- **Metric target:** <= 1e-4 gradient parity on variable spin counts and >= 1.3x long-context throughput; max relative error <= 1e-4 for numeric paths and exact match 100% for discrete paths

### GAP-0294 (P0, original wave 2)

- **File:** `src/wubu_omni.c`
- **Weakness:** Ball-spin attention caches assume a fixed spin count and have no per-token gating or variable-length cache invalidation. No deterministic malformed-input fuzz or regression fixture is wired into the gate for wubu_omni_ball_spin_forward, wubu_omni_ball_spin_backward, wubu_omni_ball_spin_cache_init.
- **Fix:** Add per-spin gating, variable-length cache invalidation, and masked backward support. Add a deterministic fuzz corpus and fast regression fixture for wubu_omni_ball_spin_forward, wubu_omni_ball_spin_backward, wubu_omni_ball_spin_cache_init to scripts/wubu_regression_eval.sh.
- **Metric target:** <= 1e-4 gradient parity on variable spin counts and >= 1.3x long-context throughput; fuzz and regression gate 100% pass in <= 2 s per suite with 0 leaks or sanitizer findings

### GAP-0703 (P0, original wave 2)

- **File:** `src/wubu_omni.c`
- **Weakness:** Zephyr audio and image codec uses a scalar radix-2 FFT and per-pixel loops with no SIMD or non-power-of-two handling. There is no independent differential or brute-force oracle for wubu_zephyr_fft, wubu_zephyr_encode_rgb, wubu_zephyr_decode_rgb, so silent drift from the reference math is undetected.
- **Fix:** Add a vectorized radix-2/4 FFT, aligned pixel transforms, and an explicit non-power-of-two fallback. Add finite-difference or brute-force reference tests for wubu_zephyr_fft, wubu_zephyr_encode_rgb, wubu_zephyr_decode_rgb over multiple seeds with tolerance assertions.
- **Metric target:** >= 2x encode/decode throughput and SNR >= 40 dB at equal bitrate; max relative error <= 1e-4 for numeric paths and exact match 100% for discrete paths

### GAP-0704 (P0, original wave 2)

- **File:** `src/wubu_omni.c`
- **Weakness:** Zephyr audio and image codec uses a scalar radix-2 FFT and per-pixel loops with no SIMD or non-power-of-two handling. No deterministic malformed-input fuzz or regression fixture is wired into the gate for wubu_zephyr_fft, wubu_zephyr_encode_rgb, wubu_zephyr_decode_rgb.
- **Fix:** Add a vectorized radix-2/4 FFT, aligned pixel transforms, and an explicit non-power-of-two fallback. Add a deterministic fuzz corpus and fast regression fixture for wubu_zephyr_fft, wubu_zephyr_encode_rgb, wubu_zephyr_decode_rgb to scripts/wubu_regression_eval.sh.
- **Metric target:** >= 2x encode/decode throughput and SNR >= 40 dB at equal bitrate; fuzz and regression gate 100% pass in <= 2 s per suite with 0 leaks or sanitizer findings

## Required gates (run inside this worktree)

- `make clean && make -j4 all && make -j4 fast` (0 warnings, `-Werror`)
- `make -j4 test` (100% pass)
- `make -j4 san` (ASan + UBSan + LSan, 0 leaks, 0 UB)
- `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` (100% pass)
- `python3 scripts/wubu_gap_orchestrator.py --self-test`

Commit cleanly on your branch. Do not push. Do not rewrite history.
