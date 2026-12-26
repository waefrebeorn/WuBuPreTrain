# WuBu Swarm Wave Lane wave_13_lane_1

Wave: `wave_13`  |  Lane: 1  |  Priority mix: {"P0": 0, "P1": 10, "P2": 0}

## File locks (exclusive, conflict-free)

You may ONLY modify these paths:

- `src/wubu_omni.c`
- `src/wubu_omni_unify.c`

Do NOT edit `Makefile`, `src/wubu_main.c`, `include/wubu_model.h`, or
`scripts/wubu_regression_eval.sh` unless that exact path is listed above.
Shared integration files are reserved for the lane that owns them in this wave;
cross-lane edits are the #1 cause of merge conflicts and are forbidden here.

## Gaps assigned to this lane

### GAP-0735 (P1, original wave 3)

- **File:** `src/wubu_omni.c`
- **Weakness:** Video state keeps every frame latent in memory and gains only from a simple RGB delta, with no keyframe policy or temporal compression. The wubu_omni_movie_push_frame, wubu_omni_movie_decode_frame, wubu_omni_video_keyframe_delta hot path remains scalar with no runtime AVX2/AVX-512 dispatch or blocked reduction.
- **Fix:** Add keyframe selection, latent delta coding, and a bounded ring-buffer state. Add AVX2 and AVX-512 kernels behind runtime ISA dispatch, keep a scalar oracle, and block loops for cache reuse.
- **Metric target:** >= 4x video memory reduction and <= 1% frame reconstruction error; >= 2.0x throughput vs current scalar path on a representative 4M-element workload

### GAP-0736 (P1, original wave 3)

- **File:** `src/wubu_omni.c`
- **Weakness:** Video state keeps every frame latent in memory and gains only from a simple RGB delta, with no keyframe policy or temporal compression. The wubu_omni_movie_push_frame, wubu_omni_movie_decode_frame, wubu_omni_video_keyframe_delta path repeatedly reads unpacked, unaligned buffers and allocates scratch per call, increasing cache misses and RSS.
- **Fix:** Add keyframe selection, latent delta coding, and a bounded ring-buffer state. Pack operands into 64-byte-aligned tiled buffers, hoist invariants, and use caller-provided bounded scratch.
- **Metric target:** >= 4x video memory reduction and <= 1% frame reconstruction error; >= 30% lower peak RSS and >= 1.5x cache efficiency on a 4096-token batch

### GAP-0745 (P1, original wave 3)

- **File:** `src/wubu_omni.c`
- **Weakness:** FSQ codebooks are configured per call with no learned codebook occupancy diagnostics or code-temperature annealing. The wubu_omni_fsq_encode, wubu_omni_fsq_decode, wubu_omni_fsq_backward_ste hot path remains scalar with no runtime AVX2/AVX-512 dispatch or blocked reduction.
- **Fix:** Add occupancy telemetry, codebook reseeding, and annealed straight-through gradients. Add AVX2 and AVX-512 kernels behind runtime ISA dispatch, keep a scalar oracle, and block loops for cache reuse.
- **Metric target:** >= 90% codebook utilization and 0 dead code indices after 1k steps; >= 2.0x throughput vs current scalar path on a representative 4M-element workload

### GAP-0746 (P1, original wave 3)

- **File:** `src/wubu_omni.c`
- **Weakness:** FSQ codebooks are configured per call with no learned codebook occupancy diagnostics or code-temperature annealing. The wubu_omni_fsq_encode, wubu_omni_fsq_decode, wubu_omni_fsq_backward_ste path repeatedly reads unpacked, unaligned buffers and allocates scratch per call, increasing cache misses and RSS.
- **Fix:** Add occupancy telemetry, codebook reseeding, and annealed straight-through gradients. Pack operands into 64-byte-aligned tiled buffers, hoist invariants, and use caller-provided bounded scratch.
- **Metric target:** >= 90% codebook utilization and 0 dead code indices after 1k steps; >= 30% lower peak RSS and >= 1.5x cache efficiency on a 4096-token batch

### GAP-0755 (P1, original wave 3)

- **File:** `src/wubu_omni.c, src/wubu_omni_unify.c`
- **Weakness:** Audio-in-RGB encoding and Zephyr phase loss are separate paths with different time alignment and no end-to-end roundtrip SNR gate. The wubu_omni_audio_rgb_encode, wubu_omni_audio_rgb_decode, wubu_zephyr_phase_loss_grad hot path remains scalar with no runtime AVX2/AVX-512 dispatch or blocked reduction.
- **Fix:** Unify the RGB audio container and phase loss behind one codec contract with roundtrip fidelity gates. Add AVX2 and AVX-512 kernels behind runtime ISA dispatch, keep a scalar oracle, and block loops for cache reuse.
- **Metric target:** roundtrip SNR >= 35 dB and 100% byte-exact container headers; >= 2.0x throughput vs current scalar path on a representative 4M-element workload

### GAP-0756 (P1, original wave 3)

- **File:** `src/wubu_omni.c, src/wubu_omni_unify.c`
- **Weakness:** Audio-in-RGB encoding and Zephyr phase loss are separate paths with different time alignment and no end-to-end roundtrip SNR gate. The wubu_omni_audio_rgb_encode, wubu_omni_audio_rgb_decode, wubu_zephyr_phase_loss_grad path repeatedly reads unpacked, unaligned buffers and allocates scratch per call, increasing cache misses and RSS.
- **Fix:** Unify the RGB audio container and phase loss behind one codec contract with roundtrip fidelity gates. Pack operands into 64-byte-aligned tiled buffers, hoist invariants, and use caller-provided bounded scratch.
- **Metric target:** roundtrip SNR >= 35 dB and 100% byte-exact container headers; >= 30% lower peak RSS and >= 1.5x cache efficiency on a 4096-token batch

### GAP-0765 (P1, original wave 3)

- **File:** `src/wubu_omni_unify.c`
- **Weakness:** Omni fidelity gates test synthetic probes only and do not cover real-time audio-video alignment, calibration, or cross-modal retrieval recall. The wubu_omni_audio_fidelity_gate, wubu_omni_visual_fidelity_probe, wubu_omni_mmi_eval, wubu_omni_grounding_gate hot path remains scalar with no runtime AVX2/AVX-512 dispatch or blocked reduction.
- **Fix:** Add timestamp-alignment, retrieval-recall, and calibrated-confidence metrics over recorded multimodal fixtures. Add AVX2 and AVX-512 kernels behind runtime ISA dispatch, keep a scalar oracle, and block loops for cache reuse.
- **Metric target:** retrieval recall@5 >= 0.9 and audio-video timestamp error <= 40 ms; >= 2.0x throughput vs current scalar path on a representative 4M-element workload

### GAP-0766 (P1, original wave 3)

- **File:** `src/wubu_omni_unify.c`
- **Weakness:** Omni fidelity gates test synthetic probes only and do not cover real-time audio-video alignment, calibration, or cross-modal retrieval recall. The wubu_omni_audio_fidelity_gate, wubu_omni_visual_fidelity_probe, wubu_omni_mmi_eval, wubu_omni_grounding_gate path repeatedly reads unpacked, unaligned buffers and allocates scratch per call, increasing cache misses and RSS.
- **Fix:** Add timestamp-alignment, retrieval-recall, and calibrated-confidence metrics over recorded multimodal fixtures. Pack operands into 64-byte-aligned tiled buffers, hoist invariants, and use caller-provided bounded scratch.
- **Metric target:** retrieval recall@5 >= 0.9 and audio-video timestamp error <= 40 ms; >= 30% lower peak RSS and >= 1.5x cache efficiency on a 4096-token batch

### GAP-0297 (P1, original wave 4)

- **File:** `src/wubu_omni.c`
- **Weakness:** Ball-spin attention caches assume a fixed spin count and have no per-token gating or variable-length cache invalidation. Only an f32 path exists for wubu_omni_ball_spin_forward, wubu_omni_ball_spin_backward, wubu_omni_ball_spin_cache_init; there is no error-bounded fp16/int8/ternary or compact-encoding variant for edge deployment.
- **Fix:** Add per-spin gating, variable-length cache invalidation, and masked backward support. Add quantized or compact variants with per-row scales and measure error against the f32 or canonical oracle.
- **Metric target:** <= 1e-4 gradient parity on variable spin counts and >= 1.3x long-context throughput; <= 2% relative error, 100% bit-exact roundtrip, and >= 1.5x throughput at reduced bytes

### GAP-0298 (P1, original wave 4)

- **File:** `src/wubu_omni.c`
- **Weakness:** Ball-spin attention caches assume a fixed spin count and have no per-token gating or variable-length cache invalidation. Thresholds in wubu_omni_ball_spin_forward, wubu_omni_ball_spin_backward, wubu_omni_ball_spin_cache_init are literal constants with no WuBuConfig field, CLI parsing, or range validation.
- **Fix:** Add per-spin gating, variable-length cache invalidation, and masked backward support. Move every threshold into WuBuConfig, parse a CLI override, validate ranges, and include it in the config fingerprint.
- **Metric target:** <= 1e-4 gradient parity on variable spin counts and >= 1.3x long-context throughput; 0 hardcoded thresholds in the audited path and 100% config/CLI roundtrip pass

## Required gates (run inside this worktree)

- `make clean && make -j4 all && make -j4 fast` (0 warnings, `-Werror`)
- `make -j4 test` (100% pass)
- `make -j4 san` (ASan + UBSan + LSan, 0 leaks, 0 UB)
- `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` (100% pass)
- `python3 scripts/wubu_gap_orchestrator.py --self-test`

Commit cleanly on your branch. Do not push. Do not rewrite history.
