# Wave 8B Omni Systems

Self-contained Omni multimodal systems, memory, streaming, serving, kernel,
safety, and evaluation upgrades.

New files only (no existing source, header, Makefile, or script was modified):

- `include/wubu_omni_systems.h` — public C11 API and runtime configuration
- `src/wubu_omni_systems.c` — implementation (libc + libm only)
- `tests/test_omni_systems.c` — deterministic focused test suite
- `docs/WAVE8B_OMNI_SYSTEMS.md` — this document

Timeless naming is used throughout. No version-coded filenames, symbols,
structs, or macros were introduced. Every threshold, frequency, curvature,
beta, ratio, budget, bin count, and metric stabilizer lives in a caller-owned
config struct; the `*_default_cfg` helpers only provide editable defaults.

## Exact gaps closed (20 / 20)

Selected gaps were checked against `research/OMNI_WUBU_135_GAPS.jsonl` and
`research/swarm_2500/wave6a_omni_implemented.json`. Already-closed IDs
(OMNI-109/110/111/112/114 and OMNI-121/122/125/126/128/129) were skipped.

| ID | Upgrade | Public API | Test |
|---|---|---|---|
| OMNI-099 | Deterministic synthetic OCR, bar/line chart, diagram, and code-screenshot renderer with exact JSON ground truth | `wubu_sys_synth_doc_default_cfg`, `wubu_sys_synth_doc_generate` | `test_omni_099_synth_doc` |
| OMNI-100 | Procedural harmonic/chord/chirp/rhythm audio generator plus Goertzel band probe | `wubu_sys_synth_audio_default_cfg`, `wubu_sys_synth_audio_generate`, `wubu_sys_audio_goertzel_energy` | `test_omni_100_synth_audio` |
| OMNI-101 | Deterministic multimodal shard cursor, checksummed record, and fsync + rename atomic resume | `wubu_sys_cursor_*` | `test_omni_101_cursor` |
| OMNI-102 | Golden-subdivision poster tile layout, exact offsets, and validated tile unpack visitor | `wubu_sys_gaad_layout`, `wubu_sys_gaad_unpack` | `test_omni_102_gaad` |
| OMNI-103 | Cross-modal caption/entropy, SNR, VAD, silence, and clipping quality filter | `wubu_sys_alignment_quality_default_cfg`, `wubu_sys_alignment_quality_eval` | `test_omni_103_alignment` |
| OMNI-104 | Bounded-RAM FIFO prefetch queue with byte budget, slot cap, watermarks, and backpressure accounting | `wubu_sys_prefetch_*` | `test_omni_104_prefetch` |
| OMNI-105 | Exact, perceptual 8x8 DCT-style, and acoustic block fingerprints plus train/val overlap detection | `wubu_sys_fingerprint_*`, `wubu_sys_contamination_check` | `test_omni_105_contamination` |
| OMNI-106 | 2D RGB patchify/unpatchify, pixel-unshuffle, and depthwise Conv2D kernels | `wubu_sys_kernel_patchify_rgb`, `wubu_sys_kernel_unpatchify_rgb`, `wubu_sys_kernel_pixel_unshuffle_rgb`, `wubu_sys_kernel_depthwise_conv2d` | `test_omni_106_vision_kernels` |
| OMNI-107 | Radix-2 FFT, Hann window, and 3-plane complex-domain bilinear resize | `wubu_sys_fft_radix2`, `wubu_sys_hann_window`, `wubu_sys_complex_resize` | `test_omni_107_fft` |
| OMNI-108 | Inter-frame SAD motion probe and 3D spatiotemporal tubelet mean projection | `wubu_sys_frame_sad_u8`, `wubu_sys_tubelet_project_f32` | `test_omni_108_tubelets` |
| OMNI-113 | Heterogeneous decode/compute/stream worker scheduler with cost-aware load balancing | `wubu_sys_swarm_schedule` | `test_omni_113_swarm` |
| OMNI-115 | Fused tangent lift + 3D TMRoPE + Poincare `exp_0` with scalar reference parity | `wubu_sys_tmrope_apply`, `wubu_sys_poincare_exp_zero`, `wubu_sys_fused_tmrope_exp_zero` | `test_omni_115_fused_manifold` |
| OMNI-116 | Selective sparse backward through frozen modules with early-exit and gradient stats | `wubu_sys_sparse_backward` | `test_omni_116_sparse_backward` |
| OMNI-117 | Checksummed streaming session state snapshot (recurrent state, keyframes, audio tail) | `wubu_sys_stream_state_*` | `test_omni_117_state_snapshot` |
| OMNI-118 | Optional Vulkan offload dispatch hook with deterministic CPU reference fallback | `wubu_sys_offload_*` | `test_omni_118_offload` |
| OMNI-119 | Per-modality live telemetry accumulator and JSON sitrep with macro loss and operating point | `wubu_sys_telemetry_*` | `test_omni_119_telemetry` |
| OMNI-120 | Deterministic malformed PNG, WAV, and Zephyr-tile header/payload probes | `wubu_sys_media_probe_*` | `test_omni_120_media_probes` |
| OMNI-123 | Modality Maturity Index ablation-gain evaluation for simultaneous modality fusion | `wubu_sys_mmi_eval` | `test_omni_123_mmi` |
| OMNI-124 | PSNR, global grayscale SSIM, chroma-histogram EMD, and block-DCT image/video roundtrip codec | `wubu_sys_psnr`, `wubu_sys_ssim_gray`, `wubu_sys_chroma_hist_emd`, `wubu_sys_visual_*`, `wubu_sys_video_*` | `test_omni_124_visual_metrics` |
| OMNI-127 | Continuous action-chunk quantizer/decoder with configurable per-dimension ranges and bins | `wubu_sys_action_chunk_*` | `test_omni_127_action_chunks` |

## TMRoPE frequency-slice fix

`wubu_sys_tmrope_apply()` previously restarted the RoPE frequency exponent at
index 0 for each of the temporal, height, and width sections. With the default
64-dim head this collapsed 32 rotary pairs onto 16 unique frequency bands (16
duplicate pairs) and deviated from the standard M-RoPE/TMRoPE layout, where
each section takes a contiguous slice of the full rotary half-dimension
(`theta_base^(-2*pair/head_dim)` with a global `pair` index). The fix uses the
global pair index; frequencies now strictly decrease across all 32 pairs, and
the existing fused tangent/TMRoPE/exp_0 path keeps its scalar parity.

- Before: 32 pairs -> 16 unique frequencies (16 duplicates); max angle error
  `1.746 rad` against the M-RoPE reference on the head_dim=8 fixture; max
  normalized frequency error `0.99` on the default 64-dim head.
- After: 32 pairs -> 32 unique frequencies (0 duplicates); max angle error
  `0.0`; max normalized frequency error `1.11e-16`; `33/33` assertions in
  `tests/test_omni_systems_tmrope.c` pass.
- Contract references: Keras `MultimodalRotaryEmbedding` docs
  (<https://keras.io/keras_hub/api/modeling_layers/multimodal_rotary_embedding>)
  and vLLM M-RoPE frequency-continuity notes
  (<https://docs.vllm.ai/en/stable/api/vllm/model_executor/layers/rotary_embedding/mrope/>).

## Before / after measurement

- Before: `include/wubu_omni_systems.h`, `src/wubu_omni_systems.c`, and
  `tests/test_omni_systems.c` did not exist; 0 of these 20 OMNI gaps had a
  dedicated implementation or test assertion in this module.
- After: 20/20 new OMNI IDs implemented and covered by **305 assertions**:
  305 passed, 0 failed, 0 compiler warnings, 0 sanitizer findings, 0 leaks.

## Measured test metrics

Optimized command:

```bash
gcc -std=c11 -O2 -Wall -Wextra -Werror -Iinclude \
  src/wubu_omni_systems.c tests/test_omni_systems.c -lm \
  -o /tmp/test_omni_systems
/tmp/test_omni_systems
```

Optimized result: `pass=305 fail=0 total=305`.

Sanitizer command:

```bash
gcc -std=c11 -fsanitize=address,undefined,leak -g -Wall -Wextra -Werror \
  -Iinclude src/wubu_omni_systems.c tests/test_omni_systems.c -lm \
  -o /tmp/test_omni_systems_san
ASAN_OPTIONS=detect_leaks=1:abort_on_error=1 \
UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 \
  /tmp/test_omni_systems_san
```

Sanitizer result: `pass=305 fail=0 total=305`, 0 leaks, 0 UB, 0 ASan errors.

Representative measured values:

- OMNI-099: 4,146 non-background pixels; deterministic digest
  `5aa8deb2e58edcf4`; all five document kinds render distinctly
- OMNI-100: RMS `0.509902`, peak `0.909212`, 440 Hz energy `0.090000` vs
  660 Hz energy `0.000000`
- OMNI-101: cursor `row=40`, `tokens=900`; checksum rejects corruption;
  atomic save/load round-trips
- OMNI-102: `24` tiles covering `64,000` pixels / `192,000` bytes exactly
- OMNI-103: clean SNR `30.520 dB`, VAD `0.945`; noise SNR `-7.746 dB`;
  filename, URL, silence, and clipping cases rejected
- OMNI-104: backpressure event count `1`, peak usage `14` bytes against a
  `16`-byte budget; FIFO and watermark resume verified
- OMNI-105: near-duplicate perceptual Hamming distance `0`, overlap matches
  `1`; disjoint image rejected
- OMNI-106: `4` patches round-trip exactly; 3x3 sum kernel output `45.000`
- OMNI-107: Hann mid-sample `0.950484`; FFT round-trip error `< 1e-11`;
  resize constant planes preserved and corners exact (`4.000`)
- OMNI-108: frame SAD `5`; tubelet means `(6.500, 8.500)`
- OMNI-113: makespan `10`; decode tasks distributed across decode workers
  `(0, 1)`
- OMNI-115: fused operating point `chi=0.529102`; TMRoPE norm error
  `1.11e-16`; fused output matches scalar reference within `1e-12`
- OMNI-116: 2 trainable modules backpropagated; frozen module skipped with
  early exit; final gradient norm `2.236068`
- OMNI-117: checksummed snapshot size `136` bytes at step `99`; corruption
  and truncation rejected
- OMNI-118: Vulkan hook dispatch count `1`; CPU fallback path verified
- OMNI-119: macro loss `0.650000`, mean operating point `0.600000`,
  JSON report `320` bytes
- OMNI-120: PNG `16x8`, WAV `48000 Hz / 2ch`, Zephyr tile `2x2`; zero
  dimensions and truncation rejected for all containers
- OMNI-123: maturity gain `0.500000` for full fusion; text-shortcut probe
  produced negative gain and was rejected
- OMNI-124: structured 64x64 image roundtrip PSNR `52.407 dB`, SSIM
  `0.999863`; structured 4-frame video mean PSNR `52.400 dB`, minimum SSIM
  `0.999863`; deliberate corruption drops image PSNR to `14.099 dB` / SSIM
  `0.910173` and video PSNR to `14.121 dB` / SSIM `0.909045`; corrupt
  bitstreams are checksum-rejected; identical image gives infinite PSNR,
  SSIM `1.0`, EMD `0.0`
- OMNI-127: worst quantization error `0.007843`, matching half-bin bound
  `0.007843`; invalid bins and mismatched counts rejected

## Live wiring

`./wubu_fast --omni-systems` now runs `wubu_omni_canvas_codec_roundtrip` on
its synthetic RGB document and prints `canvas_codec_db` / `canvas_rc`; a codec
failure fails the mode. This keeps the canvas contract reachable from the
production entrypoint for Gate AL's wiring audit.
