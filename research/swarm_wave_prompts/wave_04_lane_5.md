# WuBu Swarm Wave Lane wave_04_lane_5

Wave: `wave_04`  |  Lane: 5  |  Priority mix: {"P0": 2, "P1": 8, "P2": 0}

## File locks (exclusive, conflict-free)

You may ONLY modify these paths:

- `src/wubu_omni.c`
- `src/wubu_omni_unify.c`

Do NOT edit `Makefile`, `src/wubu_main.c`, `include/wubu_model.h`, or
`scripts/wubu_regression_eval.sh` unless that exact path is listed above.
Shared integration files are reserved for the lane that owns them in this wave;
cross-lane edits are the #1 cause of merge conflicts and are forbidden here.

## Gaps assigned to this lane

### GAP-0763 (P0, original wave 2)

- **File:** `src/wubu_omni_unify.c`
- **Weakness:** Omni fidelity gates test synthetic probes only and do not cover real-time audio-video alignment, calibration, or cross-modal retrieval recall. There is no independent differential or brute-force oracle for wubu_omni_audio_fidelity_gate, wubu_omni_visual_fidelity_probe, wubu_omni_mmi_eval, wubu_omni_grounding_gate, so silent drift from the reference math is undetected.
- **Fix:** Add timestamp-alignment, retrieval-recall, and calibrated-confidence metrics over recorded multimodal fixtures. Add finite-difference or brute-force reference tests for wubu_omni_audio_fidelity_gate, wubu_omni_visual_fidelity_probe, wubu_omni_mmi_eval, wubu_omni_grounding_gate over multiple seeds with tolerance assertions.
- **Metric target:** retrieval recall@5 >= 0.9 and audio-video timestamp error <= 40 ms; max relative error <= 1e-4 for numeric paths and exact match 100% for discrete paths

### GAP-0764 (P0, original wave 2)

- **File:** `src/wubu_omni_unify.c`
- **Weakness:** Omni fidelity gates test synthetic probes only and do not cover real-time audio-video alignment, calibration, or cross-modal retrieval recall. No deterministic malformed-input fuzz or regression fixture is wired into the gate for wubu_omni_audio_fidelity_gate, wubu_omni_visual_fidelity_probe, wubu_omni_mmi_eval, wubu_omni_grounding_gate.
- **Fix:** Add timestamp-alignment, retrieval-recall, and calibrated-confidence metrics over recorded multimodal fixtures. Add a deterministic fuzz corpus and fast regression fixture for wubu_omni_audio_fidelity_gate, wubu_omni_visual_fidelity_probe, wubu_omni_mmi_eval, wubu_omni_grounding_gate to scripts/wubu_regression_eval.sh.
- **Metric target:** retrieval recall@5 >= 0.9 and audio-video timestamp error <= 40 ms; fuzz and regression gate 100% pass in <= 2 s per suite with 0 leaks or sanitizer findings

### GAP-0295 (P1, original wave 3)

- **File:** `src/wubu_omni.c`
- **Weakness:** Ball-spin attention caches assume a fixed spin count and have no per-token gating or variable-length cache invalidation. The wubu_omni_ball_spin_forward, wubu_omni_ball_spin_backward, wubu_omni_ball_spin_cache_init hot path remains scalar with no runtime AVX2/AVX-512 dispatch or blocked reduction.
- **Fix:** Add per-spin gating, variable-length cache invalidation, and masked backward support. Add AVX2 and AVX-512 kernels behind runtime ISA dispatch, keep a scalar oracle, and block loops for cache reuse.
- **Metric target:** <= 1e-4 gradient parity on variable spin counts and >= 1.3x long-context throughput; >= 2.0x throughput vs current scalar path on a representative 4M-element workload

### GAP-0296 (P1, original wave 3)

- **File:** `src/wubu_omni.c`
- **Weakness:** Ball-spin attention caches assume a fixed spin count and have no per-token gating or variable-length cache invalidation. The wubu_omni_ball_spin_forward, wubu_omni_ball_spin_backward, wubu_omni_ball_spin_cache_init path repeatedly reads unpacked, unaligned buffers and allocates scratch per call, increasing cache misses and RSS.
- **Fix:** Add per-spin gating, variable-length cache invalidation, and masked backward support. Pack operands into 64-byte-aligned tiled buffers, hoist invariants, and use caller-provided bounded scratch.
- **Metric target:** <= 1e-4 gradient parity on variable spin counts and >= 1.3x long-context throughput; >= 30% lower peak RSS and >= 1.5x cache efficiency on a 4096-token batch

### GAP-0705 (P1, original wave 3)

- **File:** `src/wubu_omni.c`
- **Weakness:** Zephyr audio and image codec uses a scalar radix-2 FFT and per-pixel loops with no SIMD or non-power-of-two handling. The wubu_zephyr_fft, wubu_zephyr_encode_rgb, wubu_zephyr_decode_rgb hot path remains scalar with no runtime AVX2/AVX-512 dispatch or blocked reduction.
- **Fix:** Add a vectorized radix-2/4 FFT, aligned pixel transforms, and an explicit non-power-of-two fallback. Add AVX2 and AVX-512 kernels behind runtime ISA dispatch, keep a scalar oracle, and block loops for cache reuse.
- **Metric target:** >= 2x encode/decode throughput and SNR >= 40 dB at equal bitrate; >= 2.0x throughput vs current scalar path on a representative 4M-element workload

### GAP-0706 (P1, original wave 3)

- **File:** `src/wubu_omni.c`
- **Weakness:** Zephyr audio and image codec uses a scalar radix-2 FFT and per-pixel loops with no SIMD or non-power-of-two handling. The wubu_zephyr_fft, wubu_zephyr_encode_rgb, wubu_zephyr_decode_rgb path repeatedly reads unpacked, unaligned buffers and allocates scratch per call, increasing cache misses and RSS.
- **Fix:** Add a vectorized radix-2/4 FFT, aligned pixel transforms, and an explicit non-power-of-two fallback. Pack operands into 64-byte-aligned tiled buffers, hoist invariants, and use caller-provided bounded scratch.
- **Metric target:** >= 2x encode/decode throughput and SNR >= 40 dB at equal bitrate; >= 30% lower peak RSS and >= 1.5x cache efficiency on a 4096-token batch

### GAP-0715 (P1, original wave 3)

- **File:** `src/wubu_omni.c`
- **Weakness:** RGB patchification assumes fixed 16x16 tiles and does not support arbitrary aspect ratios, dynamic resolution, or 2D positional embeddings. The wubu_omni_patchify_rgb, wubu_vision_zephyr_stem_forward, wubu_omni_rgb_to_poincare hot path remains scalar with no runtime AVX2/AVX-512 dispatch or blocked reduction.
- **Fix:** Add aspect-preserving dynamic tiling, bicubic fallback, and 2D patch position encoding with masks. Add AVX2 and AVX-512 kernels behind runtime ISA dispatch, keep a scalar oracle, and block loops for cache reuse.
- **Metric target:** supports H and W from 32 to 4096 with 100% patch coverage and <= 2% feature drift; >= 2.0x throughput vs current scalar path on a representative 4M-element workload

### GAP-0716 (P1, original wave 3)

- **File:** `src/wubu_omni.c`
- **Weakness:** RGB patchification assumes fixed 16x16 tiles and does not support arbitrary aspect ratios, dynamic resolution, or 2D positional embeddings. The wubu_omni_patchify_rgb, wubu_vision_zephyr_stem_forward, wubu_omni_rgb_to_poincare path repeatedly reads unpacked, unaligned buffers and allocates scratch per call, increasing cache misses and RSS.
- **Fix:** Add aspect-preserving dynamic tiling, bicubic fallback, and 2D patch position encoding with masks. Pack operands into 64-byte-aligned tiled buffers, hoist invariants, and use caller-provided bounded scratch.
- **Metric target:** supports H and W from 32 to 4096 with 100% patch coverage and <= 2% feature drift; >= 30% lower peak RSS and >= 1.5x cache efficiency on a 4096-token batch

### GAP-0725 (P1, original wave 3)

- **File:** `src/wubu_omni.c`
- **Weakness:** TM-RoPE applies one timestamp scale across modalities and lacks separate audio/video clocks, discontinuity masks, and exact packed-stream backward. The wubu_omni_tmrope_apply, wubu_omni_tmrope_backward, wubu_omni_pack_streams hot path remains scalar with no runtime AVX2/AVX-512 dispatch or blocked reduction.
- **Fix:** Add per-modality time bases, monotonicity and stream-boundary masks, and packed backward parity tests. Add AVX2 and AVX-512 kernels behind runtime ISA dispatch, keep a scalar oracle, and block loops for cache reuse.
- **Metric target:** max gradient relative error <= 1e-4 and 0 cross-modality position leakage; >= 2.0x throughput vs current scalar path on a representative 4M-element workload

### GAP-0726 (P1, original wave 3)

- **File:** `src/wubu_omni.c`
- **Weakness:** TM-RoPE applies one timestamp scale across modalities and lacks separate audio/video clocks, discontinuity masks, and exact packed-stream backward. The wubu_omni_tmrope_apply, wubu_omni_tmrope_backward, wubu_omni_pack_streams path repeatedly reads unpacked, unaligned buffers and allocates scratch per call, increasing cache misses and RSS.
- **Fix:** Add per-modality time bases, monotonicity and stream-boundary masks, and packed backward parity tests. Pack operands into 64-byte-aligned tiled buffers, hoist invariants, and use caller-provided bounded scratch.
- **Metric target:** max gradient relative error <= 1e-4 and 0 cross-modality position leakage; >= 30% lower peak RSS and >= 1.5x cache efficiency on a 4096-token batch

## Required gates (run inside this worktree)

- `make clean && make -j4 all && make -j4 fast` (0 warnings, `-Werror`)
- `make -j4 test` (100% pass)
- `make -j4 san` (ASan + UBSan + LSan, 0 leaks, 0 UB)
- `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` (100% pass)
- `python3 scripts/wubu_gap_orchestrator.py --self-test`

Commit cleanly on your branch. Do not push. Do not rewrite history.
