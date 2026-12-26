# WuBu Swarm Wave Lane wave_16_lane_2

Wave: `wave_16`  |  Lane: 2  |  Priority mix: {"P0": 0, "P1": 4, "P2": 6}

## File locks (exclusive, conflict-free)

You may ONLY modify these paths:

- `src/wubu_omni.c`
- `src/wubu_omni_unify.c`

Do NOT edit `Makefile`, `src/wubu_main.c`, `include/wubu_model.h`, or
`scripts/wubu_regression_eval.sh` unless that exact path is listed above.
Shared integration files are reserved for the lane that owns them in this wave;
cross-lane edits are the #1 cause of merge conflicts and are forbidden here.

## Gaps assigned to this lane

### GAP-0757 (P1, original wave 4)

- **File:** `src/wubu_omni.c, src/wubu_omni_unify.c`
- **Weakness:** Audio-in-RGB encoding and Zephyr phase loss are separate paths with different time alignment and no end-to-end roundtrip SNR gate. Only an f32 path exists for wubu_omni_audio_rgb_encode, wubu_omni_audio_rgb_decode, wubu_zephyr_phase_loss_grad; there is no error-bounded fp16/int8/ternary or compact-encoding variant for edge deployment.
- **Fix:** Unify the RGB audio container and phase loss behind one codec contract with roundtrip fidelity gates. Add quantized or compact variants with per-row scales and measure error against the f32 or canonical oracle.
- **Metric target:** roundtrip SNR >= 35 dB and 100% byte-exact container headers; <= 2% relative error, 100% bit-exact roundtrip, and >= 1.5x throughput at reduced bytes

### GAP-0758 (P1, original wave 4)

- **File:** `src/wubu_omni.c, src/wubu_omni_unify.c`
- **Weakness:** Audio-in-RGB encoding and Zephyr phase loss are separate paths with different time alignment and no end-to-end roundtrip SNR gate. Thresholds in wubu_omni_audio_rgb_encode, wubu_omni_audio_rgb_decode, wubu_zephyr_phase_loss_grad are literal constants with no WuBuConfig field, CLI parsing, or range validation.
- **Fix:** Unify the RGB audio container and phase loss behind one codec contract with roundtrip fidelity gates. Move every threshold into WuBuConfig, parse a CLI override, validate ranges, and include it in the config fingerprint.
- **Metric target:** roundtrip SNR >= 35 dB and 100% byte-exact container headers; 0 hardcoded thresholds in the audited path and 100% config/CLI roundtrip pass

### GAP-0767 (P1, original wave 4)

- **File:** `src/wubu_omni_unify.c`
- **Weakness:** Omni fidelity gates test synthetic probes only and do not cover real-time audio-video alignment, calibration, or cross-modal retrieval recall. Only an f32 path exists for wubu_omni_audio_fidelity_gate, wubu_omni_visual_fidelity_probe, wubu_omni_mmi_eval, wubu_omni_grounding_gate; there is no error-bounded fp16/int8/ternary or compact-encoding variant for edge deployment.
- **Fix:** Add timestamp-alignment, retrieval-recall, and calibrated-confidence metrics over recorded multimodal fixtures. Add quantized or compact variants with per-row scales and measure error against the f32 or canonical oracle.
- **Metric target:** retrieval recall@5 >= 0.9 and audio-video timestamp error <= 40 ms; <= 2% relative error, 100% bit-exact roundtrip, and >= 1.5x throughput at reduced bytes

### GAP-0768 (P1, original wave 4)

- **File:** `src/wubu_omni_unify.c`
- **Weakness:** Omni fidelity gates test synthetic probes only and do not cover real-time audio-video alignment, calibration, or cross-modal retrieval recall. Thresholds in wubu_omni_audio_fidelity_gate, wubu_omni_visual_fidelity_probe, wubu_omni_mmi_eval, wubu_omni_grounding_gate are literal constants with no WuBuConfig field, CLI parsing, or range validation.
- **Fix:** Add timestamp-alignment, retrieval-recall, and calibrated-confidence metrics over recorded multimodal fixtures. Move every threshold into WuBuConfig, parse a CLI override, validate ranges, and include it in the config fingerprint.
- **Metric target:** retrieval recall@5 >= 0.9 and audio-video timestamp error <= 40 ms; 0 hardcoded thresholds in the audited path and 100% config/CLI roundtrip pass

### GAP-0299 (P2, original wave 5)

- **File:** `src/wubu_omni.c`
- **Weakness:** Ball-spin attention caches assume a fixed spin count and have no per-token gating or variable-length cache invalidation. The wubu_omni_ball_spin_forward, wubu_omni_ball_spin_backward, wubu_omni_ball_spin_cache_init path emits no structured counters, so regressions in errors, cycles, or memory are invisible to scorecards.
- **Fix:** Add per-spin gating, variable-length cache invalidation, and masked backward support. Emit per-call counters, timing, and error totals into the scorecard/history JSONL with bounded cardinality.
- **Metric target:** <= 1e-4 gradient parity on variable spin counts and >= 1.3x long-context throughput; 100% required JSON fields populated with <= 1% runtime overhead

### GAP-0300 (P2, original wave 5)

- **File:** `src/wubu_omni.c`
- **Weakness:** Ball-spin attention caches assume a fixed spin count and have no per-token gating or variable-length cache invalidation. State or configuration for wubu_omni_ball_spin_forward, wubu_omni_ball_spin_backward, wubu_omni_ball_spin_cache_init is not serialized and replay-verified, preventing reproducible resume.
- **Fix:** Add per-spin gating, variable-length cache invalidation, and masked backward support. Add a CRC-protected self-describing checkpoint section and replay identical inputs after reload.
- **Metric target:** <= 1e-4 gradient parity on variable spin counts and >= 1.3x long-context throughput; 100% bit-exact state roundtrip and 100% corrupt-CRC rejection

### GAP-0709 (P2, original wave 5)

- **File:** `src/wubu_omni.c`
- **Weakness:** Zephyr audio and image codec uses a scalar radix-2 FFT and per-pixel loops with no SIMD or non-power-of-two handling. The wubu_zephyr_fft, wubu_zephyr_encode_rgb, wubu_zephyr_decode_rgb path emits no structured counters, so regressions in errors, cycles, or memory are invisible to scorecards.
- **Fix:** Add a vectorized radix-2/4 FFT, aligned pixel transforms, and an explicit non-power-of-two fallback. Emit per-call counters, timing, and error totals into the scorecard/history JSONL with bounded cardinality.
- **Metric target:** >= 2x encode/decode throughput and SNR >= 40 dB at equal bitrate; 100% required JSON fields populated with <= 1% runtime overhead

### GAP-0710 (P2, original wave 5)

- **File:** `src/wubu_omni.c`
- **Weakness:** Zephyr audio and image codec uses a scalar radix-2 FFT and per-pixel loops with no SIMD or non-power-of-two handling. State or configuration for wubu_zephyr_fft, wubu_zephyr_encode_rgb, wubu_zephyr_decode_rgb is not serialized and replay-verified, preventing reproducible resume.
- **Fix:** Add a vectorized radix-2/4 FFT, aligned pixel transforms, and an explicit non-power-of-two fallback. Add a CRC-protected self-describing checkpoint section and replay identical inputs after reload.
- **Metric target:** >= 2x encode/decode throughput and SNR >= 40 dB at equal bitrate; 100% bit-exact state roundtrip and 100% corrupt-CRC rejection

### GAP-0719 (P2, original wave 5)

- **File:** `src/wubu_omni.c`
- **Weakness:** RGB patchification assumes fixed 16x16 tiles and does not support arbitrary aspect ratios, dynamic resolution, or 2D positional embeddings. The wubu_omni_patchify_rgb, wubu_vision_zephyr_stem_forward, wubu_omni_rgb_to_poincare path emits no structured counters, so regressions in errors, cycles, or memory are invisible to scorecards.
- **Fix:** Add aspect-preserving dynamic tiling, bicubic fallback, and 2D patch position encoding with masks. Emit per-call counters, timing, and error totals into the scorecard/history JSONL with bounded cardinality.
- **Metric target:** supports H and W from 32 to 4096 with 100% patch coverage and <= 2% feature drift; 100% required JSON fields populated with <= 1% runtime overhead

### GAP-0720 (P2, original wave 5)

- **File:** `src/wubu_omni.c`
- **Weakness:** RGB patchification assumes fixed 16x16 tiles and does not support arbitrary aspect ratios, dynamic resolution, or 2D positional embeddings. State or configuration for wubu_omni_patchify_rgb, wubu_vision_zephyr_stem_forward, wubu_omni_rgb_to_poincare is not serialized and replay-verified, preventing reproducible resume.
- **Fix:** Add aspect-preserving dynamic tiling, bicubic fallback, and 2D patch position encoding with masks. Add a CRC-protected self-describing checkpoint section and replay identical inputs after reload.
- **Metric target:** supports H and W from 32 to 4096 with 100% patch coverage and <= 2% feature drift; 100% bit-exact state roundtrip and 100% corrupt-CRC rejection

## Required gates (run inside this worktree)

- `make clean && make -j4 all && make -j4 fast` (0 warnings, `-Werror`)
- `make -j4 test` (100% pass)
- `make -j4 san` (ASan + UBSan + LSan, 0 leaks, 0 UB)
- `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` (100% pass)
- `python3 scripts/wubu_gap_orchestrator.py --self-test`

Commit cleanly on your branch. Do not push. Do not rewrite history.
