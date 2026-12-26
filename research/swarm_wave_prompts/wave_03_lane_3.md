# WuBu Swarm Wave Lane wave_03_lane_3

Wave: `wave_03`  |  Lane: 3  |  Priority mix: {"P0": 10, "P1": 0, "P2": 0}

## File locks (exclusive, conflict-free)

You may ONLY modify these paths:

- `src/wubu_omni.c`
- `src/wubu_omni_unify.c`

Do NOT edit `Makefile`, `src/wubu_main.c`, `include/wubu_model.h`, or
`scripts/wubu_regression_eval.sh` unless that exact path is listed above.
Shared integration files are reserved for the lane that owns them in this wave;
cross-lane edits are the #1 cause of merge conflicts and are forbidden here.

## Gaps assigned to this lane

### GAP-0713 (P0, original wave 2)

- **File:** `src/wubu_omni.c`
- **Weakness:** RGB patchification assumes fixed 16x16 tiles and does not support arbitrary aspect ratios, dynamic resolution, or 2D positional embeddings. There is no independent differential or brute-force oracle for wubu_omni_patchify_rgb, wubu_vision_zephyr_stem_forward, wubu_omni_rgb_to_poincare, so silent drift from the reference math is undetected.
- **Fix:** Add aspect-preserving dynamic tiling, bicubic fallback, and 2D patch position encoding with masks. Add finite-difference or brute-force reference tests for wubu_omni_patchify_rgb, wubu_vision_zephyr_stem_forward, wubu_omni_rgb_to_poincare over multiple seeds with tolerance assertions.
- **Metric target:** supports H and W from 32 to 4096 with 100% patch coverage and <= 2% feature drift; max relative error <= 1e-4 for numeric paths and exact match 100% for discrete paths

### GAP-0714 (P0, original wave 2)

- **File:** `src/wubu_omni.c`
- **Weakness:** RGB patchification assumes fixed 16x16 tiles and does not support arbitrary aspect ratios, dynamic resolution, or 2D positional embeddings. No deterministic malformed-input fuzz or regression fixture is wired into the gate for wubu_omni_patchify_rgb, wubu_vision_zephyr_stem_forward, wubu_omni_rgb_to_poincare.
- **Fix:** Add aspect-preserving dynamic tiling, bicubic fallback, and 2D patch position encoding with masks. Add a deterministic fuzz corpus and fast regression fixture for wubu_omni_patchify_rgb, wubu_vision_zephyr_stem_forward, wubu_omni_rgb_to_poincare to scripts/wubu_regression_eval.sh.
- **Metric target:** supports H and W from 32 to 4096 with 100% patch coverage and <= 2% feature drift; fuzz and regression gate 100% pass in <= 2 s per suite with 0 leaks or sanitizer findings

### GAP-0723 (P0, original wave 2)

- **File:** `src/wubu_omni.c`
- **Weakness:** TM-RoPE applies one timestamp scale across modalities and lacks separate audio/video clocks, discontinuity masks, and exact packed-stream backward. There is no independent differential or brute-force oracle for wubu_omni_tmrope_apply, wubu_omni_tmrope_backward, wubu_omni_pack_streams, so silent drift from the reference math is undetected.
- **Fix:** Add per-modality time bases, monotonicity and stream-boundary masks, and packed backward parity tests. Add finite-difference or brute-force reference tests for wubu_omni_tmrope_apply, wubu_omni_tmrope_backward, wubu_omni_pack_streams over multiple seeds with tolerance assertions.
- **Metric target:** max gradient relative error <= 1e-4 and 0 cross-modality position leakage; max relative error <= 1e-4 for numeric paths and exact match 100% for discrete paths

### GAP-0724 (P0, original wave 2)

- **File:** `src/wubu_omni.c`
- **Weakness:** TM-RoPE applies one timestamp scale across modalities and lacks separate audio/video clocks, discontinuity masks, and exact packed-stream backward. No deterministic malformed-input fuzz or regression fixture is wired into the gate for wubu_omni_tmrope_apply, wubu_omni_tmrope_backward, wubu_omni_pack_streams.
- **Fix:** Add per-modality time bases, monotonicity and stream-boundary masks, and packed backward parity tests. Add a deterministic fuzz corpus and fast regression fixture for wubu_omni_tmrope_apply, wubu_omni_tmrope_backward, wubu_omni_pack_streams to scripts/wubu_regression_eval.sh.
- **Metric target:** max gradient relative error <= 1e-4 and 0 cross-modality position leakage; fuzz and regression gate 100% pass in <= 2 s per suite with 0 leaks or sanitizer findings

### GAP-0733 (P0, original wave 2)

- **File:** `src/wubu_omni.c`
- **Weakness:** Video state keeps every frame latent in memory and gains only from a simple RGB delta, with no keyframe policy or temporal compression. There is no independent differential or brute-force oracle for wubu_omni_movie_push_frame, wubu_omni_movie_decode_frame, wubu_omni_video_keyframe_delta, so silent drift from the reference math is undetected.
- **Fix:** Add keyframe selection, latent delta coding, and a bounded ring-buffer state. Add finite-difference or brute-force reference tests for wubu_omni_movie_push_frame, wubu_omni_movie_decode_frame, wubu_omni_video_keyframe_delta over multiple seeds with tolerance assertions.
- **Metric target:** >= 4x video memory reduction and <= 1% frame reconstruction error; max relative error <= 1e-4 for numeric paths and exact match 100% for discrete paths

### GAP-0734 (P0, original wave 2)

- **File:** `src/wubu_omni.c`
- **Weakness:** Video state keeps every frame latent in memory and gains only from a simple RGB delta, with no keyframe policy or temporal compression. No deterministic malformed-input fuzz or regression fixture is wired into the gate for wubu_omni_movie_push_frame, wubu_omni_movie_decode_frame, wubu_omni_video_keyframe_delta.
- **Fix:** Add keyframe selection, latent delta coding, and a bounded ring-buffer state. Add a deterministic fuzz corpus and fast regression fixture for wubu_omni_movie_push_frame, wubu_omni_movie_decode_frame, wubu_omni_video_keyframe_delta to scripts/wubu_regression_eval.sh.
- **Metric target:** >= 4x video memory reduction and <= 1% frame reconstruction error; fuzz and regression gate 100% pass in <= 2 s per suite with 0 leaks or sanitizer findings

### GAP-0743 (P0, original wave 2)

- **File:** `src/wubu_omni.c`
- **Weakness:** FSQ codebooks are configured per call with no learned codebook occupancy diagnostics or code-temperature annealing. There is no independent differential or brute-force oracle for wubu_omni_fsq_encode, wubu_omni_fsq_decode, wubu_omni_fsq_backward_ste, so silent drift from the reference math is undetected.
- **Fix:** Add occupancy telemetry, codebook reseeding, and annealed straight-through gradients. Add finite-difference or brute-force reference tests for wubu_omni_fsq_encode, wubu_omni_fsq_decode, wubu_omni_fsq_backward_ste over multiple seeds with tolerance assertions.
- **Metric target:** >= 90% codebook utilization and 0 dead code indices after 1k steps; max relative error <= 1e-4 for numeric paths and exact match 100% for discrete paths

### GAP-0744 (P0, original wave 2)

- **File:** `src/wubu_omni.c`
- **Weakness:** FSQ codebooks are configured per call with no learned codebook occupancy diagnostics or code-temperature annealing. No deterministic malformed-input fuzz or regression fixture is wired into the gate for wubu_omni_fsq_encode, wubu_omni_fsq_decode, wubu_omni_fsq_backward_ste.
- **Fix:** Add occupancy telemetry, codebook reseeding, and annealed straight-through gradients. Add a deterministic fuzz corpus and fast regression fixture for wubu_omni_fsq_encode, wubu_omni_fsq_decode, wubu_omni_fsq_backward_ste to scripts/wubu_regression_eval.sh.
- **Metric target:** >= 90% codebook utilization and 0 dead code indices after 1k steps; fuzz and regression gate 100% pass in <= 2 s per suite with 0 leaks or sanitizer findings

### GAP-0753 (P0, original wave 2)

- **File:** `src/wubu_omni.c, src/wubu_omni_unify.c`
- **Weakness:** Audio-in-RGB encoding and Zephyr phase loss are separate paths with different time alignment and no end-to-end roundtrip SNR gate. There is no independent differential or brute-force oracle for wubu_omni_audio_rgb_encode, wubu_omni_audio_rgb_decode, wubu_zephyr_phase_loss_grad, so silent drift from the reference math is undetected.
- **Fix:** Unify the RGB audio container and phase loss behind one codec contract with roundtrip fidelity gates. Add finite-difference or brute-force reference tests for wubu_omni_audio_rgb_encode, wubu_omni_audio_rgb_decode, wubu_zephyr_phase_loss_grad over multiple seeds with tolerance assertions.
- **Metric target:** roundtrip SNR >= 35 dB and 100% byte-exact container headers; max relative error <= 1e-4 for numeric paths and exact match 100% for discrete paths

### GAP-0754 (P0, original wave 2)

- **File:** `src/wubu_omni.c, src/wubu_omni_unify.c`
- **Weakness:** Audio-in-RGB encoding and Zephyr phase loss are separate paths with different time alignment and no end-to-end roundtrip SNR gate. No deterministic malformed-input fuzz or regression fixture is wired into the gate for wubu_omni_audio_rgb_encode, wubu_omni_audio_rgb_decode, wubu_zephyr_phase_loss_grad.
- **Fix:** Unify the RGB audio container and phase loss behind one codec contract with roundtrip fidelity gates. Add a deterministic fuzz corpus and fast regression fixture for wubu_omni_audio_rgb_encode, wubu_omni_audio_rgb_decode, wubu_zephyr_phase_loss_grad to scripts/wubu_regression_eval.sh.
- **Metric target:** roundtrip SNR >= 35 dB and 100% byte-exact container headers; fuzz and regression gate 100% pass in <= 2 s per suite with 0 leaks or sanitizer findings

## Required gates (run inside this worktree)

- `make clean && make -j4 all && make -j4 fast` (0 warnings, `-Werror`)
- `make -j4 test` (100% pass)
- `make -j4 san` (ASan + UBSan + LSan, 0 leaks, 0 UB)
- `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` (100% pass)
- `python3 scripts/wubu_gap_orchestrator.py --self-test`

Commit cleanly on your branch. Do not push. Do not rewrite history.
