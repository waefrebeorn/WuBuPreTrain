# WuBu Swarm Wave Lane wave_14_lane_3

Wave: `wave_14`  |  Lane: 3  |  Priority mix: {"P0": 0, "P1": 10, "P2": 0}

## File locks (exclusive, conflict-free)

You may ONLY modify these paths:

- `src/wubu_omni.c`
- `src/wubu_omni_unify.c`

Do NOT edit `Makefile`, `src/wubu_main.c`, `include/wubu_model.h`, or
`scripts/wubu_regression_eval.sh` unless that exact path is listed above.
Shared integration files are reserved for the lane that owns them in this wave;
cross-lane edits are the #1 cause of merge conflicts and are forbidden here.

## Gaps assigned to this lane

### GAP-0707 (P1, original wave 4)

- **File:** `src/wubu_omni.c`
- **Weakness:** Zephyr audio and image codec uses a scalar radix-2 FFT and per-pixel loops with no SIMD or non-power-of-two handling. Only an f32 path exists for wubu_zephyr_fft, wubu_zephyr_encode_rgb, wubu_zephyr_decode_rgb; there is no error-bounded fp16/int8/ternary or compact-encoding variant for edge deployment.
- **Fix:** Add a vectorized radix-2/4 FFT, aligned pixel transforms, and an explicit non-power-of-two fallback. Add quantized or compact variants with per-row scales and measure error against the f32 or canonical oracle.
- **Metric target:** >= 2x encode/decode throughput and SNR >= 40 dB at equal bitrate; <= 2% relative error, 100% bit-exact roundtrip, and >= 1.5x throughput at reduced bytes

### GAP-0708 (P1, original wave 4)

- **File:** `src/wubu_omni.c`
- **Weakness:** Zephyr audio and image codec uses a scalar radix-2 FFT and per-pixel loops with no SIMD or non-power-of-two handling. Thresholds in wubu_zephyr_fft, wubu_zephyr_encode_rgb, wubu_zephyr_decode_rgb are literal constants with no WuBuConfig field, CLI parsing, or range validation.
- **Fix:** Add a vectorized radix-2/4 FFT, aligned pixel transforms, and an explicit non-power-of-two fallback. Move every threshold into WuBuConfig, parse a CLI override, validate ranges, and include it in the config fingerprint.
- **Metric target:** >= 2x encode/decode throughput and SNR >= 40 dB at equal bitrate; 0 hardcoded thresholds in the audited path and 100% config/CLI roundtrip pass

### GAP-0717 (P1, original wave 4)

- **File:** `src/wubu_omni.c`
- **Weakness:** RGB patchification assumes fixed 16x16 tiles and does not support arbitrary aspect ratios, dynamic resolution, or 2D positional embeddings. Only an f32 path exists for wubu_omni_patchify_rgb, wubu_vision_zephyr_stem_forward, wubu_omni_rgb_to_poincare; there is no error-bounded fp16/int8/ternary or compact-encoding variant for edge deployment.
- **Fix:** Add aspect-preserving dynamic tiling, bicubic fallback, and 2D patch position encoding with masks. Add quantized or compact variants with per-row scales and measure error against the f32 or canonical oracle.
- **Metric target:** supports H and W from 32 to 4096 with 100% patch coverage and <= 2% feature drift; <= 2% relative error, 100% bit-exact roundtrip, and >= 1.5x throughput at reduced bytes

### GAP-0718 (P1, original wave 4)

- **File:** `src/wubu_omni.c`
- **Weakness:** RGB patchification assumes fixed 16x16 tiles and does not support arbitrary aspect ratios, dynamic resolution, or 2D positional embeddings. Thresholds in wubu_omni_patchify_rgb, wubu_vision_zephyr_stem_forward, wubu_omni_rgb_to_poincare are literal constants with no WuBuConfig field, CLI parsing, or range validation.
- **Fix:** Add aspect-preserving dynamic tiling, bicubic fallback, and 2D patch position encoding with masks. Move every threshold into WuBuConfig, parse a CLI override, validate ranges, and include it in the config fingerprint.
- **Metric target:** supports H and W from 32 to 4096 with 100% patch coverage and <= 2% feature drift; 0 hardcoded thresholds in the audited path and 100% config/CLI roundtrip pass

### GAP-0727 (P1, original wave 4)

- **File:** `src/wubu_omni.c`
- **Weakness:** TM-RoPE applies one timestamp scale across modalities and lacks separate audio/video clocks, discontinuity masks, and exact packed-stream backward. Only an f32 path exists for wubu_omni_tmrope_apply, wubu_omni_tmrope_backward, wubu_omni_pack_streams; there is no error-bounded fp16/int8/ternary or compact-encoding variant for edge deployment.
- **Fix:** Add per-modality time bases, monotonicity and stream-boundary masks, and packed backward parity tests. Add quantized or compact variants with per-row scales and measure error against the f32 or canonical oracle.
- **Metric target:** max gradient relative error <= 1e-4 and 0 cross-modality position leakage; <= 2% relative error, 100% bit-exact roundtrip, and >= 1.5x throughput at reduced bytes

### GAP-0728 (P1, original wave 4)

- **File:** `src/wubu_omni.c`
- **Weakness:** TM-RoPE applies one timestamp scale across modalities and lacks separate audio/video clocks, discontinuity masks, and exact packed-stream backward. Thresholds in wubu_omni_tmrope_apply, wubu_omni_tmrope_backward, wubu_omni_pack_streams are literal constants with no WuBuConfig field, CLI parsing, or range validation.
- **Fix:** Add per-modality time bases, monotonicity and stream-boundary masks, and packed backward parity tests. Move every threshold into WuBuConfig, parse a CLI override, validate ranges, and include it in the config fingerprint.
- **Metric target:** max gradient relative error <= 1e-4 and 0 cross-modality position leakage; 0 hardcoded thresholds in the audited path and 100% config/CLI roundtrip pass

### GAP-0737 (P1, original wave 4)

- **File:** `src/wubu_omni.c`
- **Weakness:** Video state keeps every frame latent in memory and gains only from a simple RGB delta, with no keyframe policy or temporal compression. Only an f32 path exists for wubu_omni_movie_push_frame, wubu_omni_movie_decode_frame, wubu_omni_video_keyframe_delta; there is no error-bounded fp16/int8/ternary or compact-encoding variant for edge deployment.
- **Fix:** Add keyframe selection, latent delta coding, and a bounded ring-buffer state. Add quantized or compact variants with per-row scales and measure error against the f32 or canonical oracle.
- **Metric target:** >= 4x video memory reduction and <= 1% frame reconstruction error; <= 2% relative error, 100% bit-exact roundtrip, and >= 1.5x throughput at reduced bytes

### GAP-0738 (P1, original wave 4)

- **File:** `src/wubu_omni.c`
- **Weakness:** Video state keeps every frame latent in memory and gains only from a simple RGB delta, with no keyframe policy or temporal compression. Thresholds in wubu_omni_movie_push_frame, wubu_omni_movie_decode_frame, wubu_omni_video_keyframe_delta are literal constants with no WuBuConfig field, CLI parsing, or range validation.
- **Fix:** Add keyframe selection, latent delta coding, and a bounded ring-buffer state. Move every threshold into WuBuConfig, parse a CLI override, validate ranges, and include it in the config fingerprint.
- **Metric target:** >= 4x video memory reduction and <= 1% frame reconstruction error; 0 hardcoded thresholds in the audited path and 100% config/CLI roundtrip pass

### GAP-0747 (P1, original wave 4)

- **File:** `src/wubu_omni.c`
- **Weakness:** FSQ codebooks are configured per call with no learned codebook occupancy diagnostics or code-temperature annealing. Only an f32 path exists for wubu_omni_fsq_encode, wubu_omni_fsq_decode, wubu_omni_fsq_backward_ste; there is no error-bounded fp16/int8/ternary or compact-encoding variant for edge deployment.
- **Fix:** Add occupancy telemetry, codebook reseeding, and annealed straight-through gradients. Add quantized or compact variants with per-row scales and measure error against the f32 or canonical oracle.
- **Metric target:** >= 90% codebook utilization and 0 dead code indices after 1k steps; <= 2% relative error, 100% bit-exact roundtrip, and >= 1.5x throughput at reduced bytes

### GAP-0748 (P1, original wave 4)

- **File:** `src/wubu_omni.c`
- **Weakness:** FSQ codebooks are configured per call with no learned codebook occupancy diagnostics or code-temperature annealing. Thresholds in wubu_omni_fsq_encode, wubu_omni_fsq_decode, wubu_omni_fsq_backward_ste are literal constants with no WuBuConfig field, CLI parsing, or range validation.
- **Fix:** Add occupancy telemetry, codebook reseeding, and annealed straight-through gradients. Move every threshold into WuBuConfig, parse a CLI override, validate ranges, and include it in the config fingerprint.
- **Metric target:** >= 90% codebook utilization and 0 dead code indices after 1k steps; 0 hardcoded thresholds in the audited path and 100% config/CLI roundtrip pass

## Required gates (run inside this worktree)

- `make clean && make -j4 all && make -j4 fast` (0 warnings, `-Werror`)
- `make -j4 test` (100% pass)
- `make -j4 san` (ASan + UBSan + LSan, 0 leaks, 0 UB)
- `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` (100% pass)
- `python3 scripts/wubu_gap_orchestrator.py --self-test`

Commit cleanly on your branch. Do not push. Do not rewrite history.
