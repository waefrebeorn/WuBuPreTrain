# WuBu Swarm Wave Lane wave_20_lane_5

Wave: `wave_20`  |  Lane: 5  |  Priority mix: {"P0": 0, "P1": 0, "P2": 10}

## File locks (exclusive, conflict-free)

You may ONLY modify these paths:

- `src/wubu_omni.c`
- `src/wubu_omni_unify.c`

Do NOT edit `Makefile`, `src/wubu_main.c`, `include/wubu_model.h`, or
`scripts/wubu_regression_eval.sh` unless that exact path is listed above.
Shared integration files are reserved for the lane that owns them in this wave;
cross-lane edits are the #1 cause of merge conflicts and are forbidden here.

## Gaps assigned to this lane

### GAP-0729 (P2, original wave 5)

- **File:** `src/wubu_omni.c`
- **Weakness:** TM-RoPE applies one timestamp scale across modalities and lacks separate audio/video clocks, discontinuity masks, and exact packed-stream backward. The wubu_omni_tmrope_apply, wubu_omni_tmrope_backward, wubu_omni_pack_streams path emits no structured counters, so regressions in errors, cycles, or memory are invisible to scorecards.
- **Fix:** Add per-modality time bases, monotonicity and stream-boundary masks, and packed backward parity tests. Emit per-call counters, timing, and error totals into the scorecard/history JSONL with bounded cardinality.
- **Metric target:** max gradient relative error <= 1e-4 and 0 cross-modality position leakage; 100% required JSON fields populated with <= 1% runtime overhead

### GAP-0730 (P2, original wave 5)

- **File:** `src/wubu_omni.c`
- **Weakness:** TM-RoPE applies one timestamp scale across modalities and lacks separate audio/video clocks, discontinuity masks, and exact packed-stream backward. State or configuration for wubu_omni_tmrope_apply, wubu_omni_tmrope_backward, wubu_omni_pack_streams is not serialized and replay-verified, preventing reproducible resume.
- **Fix:** Add per-modality time bases, monotonicity and stream-boundary masks, and packed backward parity tests. Add a CRC-protected self-describing checkpoint section and replay identical inputs after reload.
- **Metric target:** max gradient relative error <= 1e-4 and 0 cross-modality position leakage; 100% bit-exact state roundtrip and 100% corrupt-CRC rejection

### GAP-0739 (P2, original wave 5)

- **File:** `src/wubu_omni.c`
- **Weakness:** Video state keeps every frame latent in memory and gains only from a simple RGB delta, with no keyframe policy or temporal compression. The wubu_omni_movie_push_frame, wubu_omni_movie_decode_frame, wubu_omni_video_keyframe_delta path emits no structured counters, so regressions in errors, cycles, or memory are invisible to scorecards.
- **Fix:** Add keyframe selection, latent delta coding, and a bounded ring-buffer state. Emit per-call counters, timing, and error totals into the scorecard/history JSONL with bounded cardinality.
- **Metric target:** >= 4x video memory reduction and <= 1% frame reconstruction error; 100% required JSON fields populated with <= 1% runtime overhead

### GAP-0740 (P2, original wave 5)

- **File:** `src/wubu_omni.c`
- **Weakness:** Video state keeps every frame latent in memory and gains only from a simple RGB delta, with no keyframe policy or temporal compression. State or configuration for wubu_omni_movie_push_frame, wubu_omni_movie_decode_frame, wubu_omni_video_keyframe_delta is not serialized and replay-verified, preventing reproducible resume.
- **Fix:** Add keyframe selection, latent delta coding, and a bounded ring-buffer state. Add a CRC-protected self-describing checkpoint section and replay identical inputs after reload.
- **Metric target:** >= 4x video memory reduction and <= 1% frame reconstruction error; 100% bit-exact state roundtrip and 100% corrupt-CRC rejection

### GAP-0749 (P2, original wave 5)

- **File:** `src/wubu_omni.c`
- **Weakness:** FSQ codebooks are configured per call with no learned codebook occupancy diagnostics or code-temperature annealing. The wubu_omni_fsq_encode, wubu_omni_fsq_decode, wubu_omni_fsq_backward_ste path emits no structured counters, so regressions in errors, cycles, or memory are invisible to scorecards.
- **Fix:** Add occupancy telemetry, codebook reseeding, and annealed straight-through gradients. Emit per-call counters, timing, and error totals into the scorecard/history JSONL with bounded cardinality.
- **Metric target:** >= 90% codebook utilization and 0 dead code indices after 1k steps; 100% required JSON fields populated with <= 1% runtime overhead

### GAP-0750 (P2, original wave 5)

- **File:** `src/wubu_omni.c`
- **Weakness:** FSQ codebooks are configured per call with no learned codebook occupancy diagnostics or code-temperature annealing. State or configuration for wubu_omni_fsq_encode, wubu_omni_fsq_decode, wubu_omni_fsq_backward_ste is not serialized and replay-verified, preventing reproducible resume.
- **Fix:** Add occupancy telemetry, codebook reseeding, and annealed straight-through gradients. Add a CRC-protected self-describing checkpoint section and replay identical inputs after reload.
- **Metric target:** >= 90% codebook utilization and 0 dead code indices after 1k steps; 100% bit-exact state roundtrip and 100% corrupt-CRC rejection

### GAP-0759 (P2, original wave 5)

- **File:** `src/wubu_omni.c, src/wubu_omni_unify.c`
- **Weakness:** Audio-in-RGB encoding and Zephyr phase loss are separate paths with different time alignment and no end-to-end roundtrip SNR gate. The wubu_omni_audio_rgb_encode, wubu_omni_audio_rgb_decode, wubu_zephyr_phase_loss_grad path emits no structured counters, so regressions in errors, cycles, or memory are invisible to scorecards.
- **Fix:** Unify the RGB audio container and phase loss behind one codec contract with roundtrip fidelity gates. Emit per-call counters, timing, and error totals into the scorecard/history JSONL with bounded cardinality.
- **Metric target:** roundtrip SNR >= 35 dB and 100% byte-exact container headers; 100% required JSON fields populated with <= 1% runtime overhead

### GAP-0760 (P2, original wave 5)

- **File:** `src/wubu_omni.c, src/wubu_omni_unify.c`
- **Weakness:** Audio-in-RGB encoding and Zephyr phase loss are separate paths with different time alignment and no end-to-end roundtrip SNR gate. State or configuration for wubu_omni_audio_rgb_encode, wubu_omni_audio_rgb_decode, wubu_zephyr_phase_loss_grad is not serialized and replay-verified, preventing reproducible resume.
- **Fix:** Unify the RGB audio container and phase loss behind one codec contract with roundtrip fidelity gates. Add a CRC-protected self-describing checkpoint section and replay identical inputs after reload.
- **Metric target:** roundtrip SNR >= 35 dB and 100% byte-exact container headers; 100% bit-exact state roundtrip and 100% corrupt-CRC rejection

### GAP-0769 (P2, original wave 5)

- **File:** `src/wubu_omni_unify.c`
- **Weakness:** Omni fidelity gates test synthetic probes only and do not cover real-time audio-video alignment, calibration, or cross-modal retrieval recall. The wubu_omni_audio_fidelity_gate, wubu_omni_visual_fidelity_probe, wubu_omni_mmi_eval, wubu_omni_grounding_gate path emits no structured counters, so regressions in errors, cycles, or memory are invisible to scorecards.
- **Fix:** Add timestamp-alignment, retrieval-recall, and calibrated-confidence metrics over recorded multimodal fixtures. Emit per-call counters, timing, and error totals into the scorecard/history JSONL with bounded cardinality.
- **Metric target:** retrieval recall@5 >= 0.9 and audio-video timestamp error <= 40 ms; 100% required JSON fields populated with <= 1% runtime overhead

### GAP-0770 (P2, original wave 5)

- **File:** `src/wubu_omni_unify.c`
- **Weakness:** Omni fidelity gates test synthetic probes only and do not cover real-time audio-video alignment, calibration, or cross-modal retrieval recall. State or configuration for wubu_omni_audio_fidelity_gate, wubu_omni_visual_fidelity_probe, wubu_omni_mmi_eval, wubu_omni_grounding_gate is not serialized and replay-verified, preventing reproducible resume.
- **Fix:** Add timestamp-alignment, retrieval-recall, and calibrated-confidence metrics over recorded multimodal fixtures. Add a CRC-protected self-describing checkpoint section and replay identical inputs after reload.
- **Metric target:** retrieval recall@5 >= 0.9 and audio-video timestamp error <= 40 ms; 100% bit-exact state roundtrip and 100% corrupt-CRC rejection

## Required gates (run inside this worktree)

- `make clean && make -j4 all && make -j4 fast` (0 warnings, `-Werror`)
- `make -j4 test` (100% pass)
- `make -j4 san` (ASan + UBSan + LSan, 0 leaks, 0 UB)
- `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` (100% pass)
- `python3 scripts/wubu_gap_orchestrator.py --self-test`

Commit cleanly on your branch. Do not push. Do not rewrite history.
