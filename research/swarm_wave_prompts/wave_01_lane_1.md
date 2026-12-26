# WuBu Swarm Wave Lane wave_01_lane_1

Wave: `wave_01`  |  Lane: 1  |  Priority mix: {"P0": 10, "P1": 0, "P2": 0}

## File locks (exclusive, conflict-free)

You may ONLY modify these paths:

- `src/wubu_omni.c`
- `src/wubu_omni_unify.c`

Do NOT edit `Makefile`, `src/wubu_main.c`, `include/wubu_model.h`, or
`scripts/wubu_regression_eval.sh` unless that exact path is listed above.
Shared integration files are reserved for the lane that owns them in this wave;
cross-lane edits are the #1 cause of merge conflicts and are forbidden here.

## Gaps assigned to this lane

### GAP-0291 (P0, original wave 1)

- **File:** `src/wubu_omni.c`
- **Weakness:** Ball-spin attention caches assume a fixed spin count and have no per-token gating or variable-length cache invalidation. Boundary coverage for wubu_omni_ball_spin_forward, wubu_omni_ball_spin_backward, wubu_omni_ball_spin_cache_init is missing for empty, singleton, unaligned, non-multiple-width, and capacity-limit inputs.
- **Fix:** Add per-spin gating, variable-length cache invalidation, and masked backward support. Add explicit boundary cases and scalar fallbacks for each edge shape, returning deterministic error codes.
- **Metric target:** <= 1e-4 gradient parity on variable spin counts and >= 1.3x long-context throughput; all 1,000 boundary and fuzz lengths handled with 0 memory faults and 100% pass

### GAP-0292 (P0, original wave 1)

- **File:** `src/wubu_omni.c`
- **Weakness:** Ball-spin attention caches assume a fixed spin count and have no per-token gating or variable-length cache invalidation. No finite-value, norm, or epsilon guard exists around wubu_omni_ball_spin_forward, wubu_omni_ball_spin_backward, wubu_omni_ball_spin_cache_init at curvature and scale extremes, so NaN/Inf can propagate silently.
- **Fix:** Add per-spin gating, variable-length cache invalidation, and masked backward support. Add finite checks, config-derived norm clamps, epsilon floors, and early structured errors.
- **Metric target:** <= 1e-4 gradient parity on variable spin counts and >= 1.3x long-context throughput; 0 NaN/Inf over 10,000 randomized extreme-scale inputs and max_bn2 <= 0.999

### GAP-0701 (P0, original wave 1)

- **File:** `src/wubu_omni.c`
- **Weakness:** Zephyr audio and image codec uses a scalar radix-2 FFT and per-pixel loops with no SIMD or non-power-of-two handling. Boundary coverage for wubu_zephyr_fft, wubu_zephyr_encode_rgb, wubu_zephyr_decode_rgb is missing for empty, singleton, unaligned, non-multiple-width, and capacity-limit inputs.
- **Fix:** Add a vectorized radix-2/4 FFT, aligned pixel transforms, and an explicit non-power-of-two fallback. Add explicit boundary cases and scalar fallbacks for each edge shape, returning deterministic error codes.
- **Metric target:** >= 2x encode/decode throughput and SNR >= 40 dB at equal bitrate; all 1,000 boundary and fuzz lengths handled with 0 memory faults and 100% pass

### GAP-0702 (P0, original wave 1)

- **File:** `src/wubu_omni.c`
- **Weakness:** Zephyr audio and image codec uses a scalar radix-2 FFT and per-pixel loops with no SIMD or non-power-of-two handling. No finite-value, norm, or epsilon guard exists around wubu_zephyr_fft, wubu_zephyr_encode_rgb, wubu_zephyr_decode_rgb at curvature and scale extremes, so NaN/Inf can propagate silently.
- **Fix:** Add a vectorized radix-2/4 FFT, aligned pixel transforms, and an explicit non-power-of-two fallback. Add finite checks, config-derived norm clamps, epsilon floors, and early structured errors.
- **Metric target:** >= 2x encode/decode throughput and SNR >= 40 dB at equal bitrate; 0 NaN/Inf over 10,000 randomized extreme-scale inputs and max_bn2 <= 0.999

### GAP-0711 (P0, original wave 1)

- **File:** `src/wubu_omni.c`
- **Weakness:** RGB patchification assumes fixed 16x16 tiles and does not support arbitrary aspect ratios, dynamic resolution, or 2D positional embeddings. Boundary coverage for wubu_omni_patchify_rgb, wubu_vision_zephyr_stem_forward, wubu_omni_rgb_to_poincare is missing for empty, singleton, unaligned, non-multiple-width, and capacity-limit inputs.
- **Fix:** Add aspect-preserving dynamic tiling, bicubic fallback, and 2D patch position encoding with masks. Add explicit boundary cases and scalar fallbacks for each edge shape, returning deterministic error codes.
- **Metric target:** supports H and W from 32 to 4096 with 100% patch coverage and <= 2% feature drift; all 1,000 boundary and fuzz lengths handled with 0 memory faults and 100% pass

### GAP-0712 (P0, original wave 1)

- **File:** `src/wubu_omni.c`
- **Weakness:** RGB patchification assumes fixed 16x16 tiles and does not support arbitrary aspect ratios, dynamic resolution, or 2D positional embeddings. No finite-value, norm, or epsilon guard exists around wubu_omni_patchify_rgb, wubu_vision_zephyr_stem_forward, wubu_omni_rgb_to_poincare at curvature and scale extremes, so NaN/Inf can propagate silently.
- **Fix:** Add aspect-preserving dynamic tiling, bicubic fallback, and 2D patch position encoding with masks. Add finite checks, config-derived norm clamps, epsilon floors, and early structured errors.
- **Metric target:** supports H and W from 32 to 4096 with 100% patch coverage and <= 2% feature drift; 0 NaN/Inf over 10,000 randomized extreme-scale inputs and max_bn2 <= 0.999

### GAP-0721 (P0, original wave 1)

- **File:** `src/wubu_omni.c`
- **Weakness:** TM-RoPE applies one timestamp scale across modalities and lacks separate audio/video clocks, discontinuity masks, and exact packed-stream backward. Boundary coverage for wubu_omni_tmrope_apply, wubu_omni_tmrope_backward, wubu_omni_pack_streams is missing for empty, singleton, unaligned, non-multiple-width, and capacity-limit inputs.
- **Fix:** Add per-modality time bases, monotonicity and stream-boundary masks, and packed backward parity tests. Add explicit boundary cases and scalar fallbacks for each edge shape, returning deterministic error codes.
- **Metric target:** max gradient relative error <= 1e-4 and 0 cross-modality position leakage; all 1,000 boundary and fuzz lengths handled with 0 memory faults and 100% pass

### GAP-0722 (P0, original wave 1)

- **File:** `src/wubu_omni.c`
- **Weakness:** TM-RoPE applies one timestamp scale across modalities and lacks separate audio/video clocks, discontinuity masks, and exact packed-stream backward. No finite-value, norm, or epsilon guard exists around wubu_omni_tmrope_apply, wubu_omni_tmrope_backward, wubu_omni_pack_streams at curvature and scale extremes, so NaN/Inf can propagate silently.
- **Fix:** Add per-modality time bases, monotonicity and stream-boundary masks, and packed backward parity tests. Add finite checks, config-derived norm clamps, epsilon floors, and early structured errors.
- **Metric target:** max gradient relative error <= 1e-4 and 0 cross-modality position leakage; 0 NaN/Inf over 10,000 randomized extreme-scale inputs and max_bn2 <= 0.999

### GAP-0731 (P0, original wave 1)

- **File:** `src/wubu_omni.c`
- **Weakness:** Video state keeps every frame latent in memory and gains only from a simple RGB delta, with no keyframe policy or temporal compression. Boundary coverage for wubu_omni_movie_push_frame, wubu_omni_movie_decode_frame, wubu_omni_video_keyframe_delta is missing for empty, singleton, unaligned, non-multiple-width, and capacity-limit inputs.
- **Fix:** Add keyframe selection, latent delta coding, and a bounded ring-buffer state. Add explicit boundary cases and scalar fallbacks for each edge shape, returning deterministic error codes.
- **Metric target:** >= 4x video memory reduction and <= 1% frame reconstruction error; all 1,000 boundary and fuzz lengths handled with 0 memory faults and 100% pass

### GAP-0732 (P0, original wave 1)

- **File:** `src/wubu_omni.c`
- **Weakness:** Video state keeps every frame latent in memory and gains only from a simple RGB delta, with no keyframe policy or temporal compression. No finite-value, norm, or epsilon guard exists around wubu_omni_movie_push_frame, wubu_omni_movie_decode_frame, wubu_omni_video_keyframe_delta at curvature and scale extremes, so NaN/Inf can propagate silently.
- **Fix:** Add keyframe selection, latent delta coding, and a bounded ring-buffer state. Add finite checks, config-derived norm clamps, epsilon floors, and early structured errors.
- **Metric target:** >= 4x video memory reduction and <= 1% frame reconstruction error; 0 NaN/Inf over 10,000 randomized extreme-scale inputs and max_bn2 <= 0.999

## Required gates (run inside this worktree)

- `make clean && make -j4 all && make -j4 fast` (0 warnings, `-Werror`)
- `make -j4 test` (100% pass)
- `make -j4 san` (ASan + UBSan + LSan, 0 leaks, 0 UB)
- `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` (100% pass)
- `python3 scripts/wubu_gap_orchestrator.py --self-test`

Commit cleanly on your branch. Do not push. Do not rewrite history.
