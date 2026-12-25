# Wave 9A Omni Unify

Unified end-to-end Omni-on-Poincare pipeline built as one self-contained C11
layer on top of the existing Omni primitives (text RGB triplets, WuBuZephyr
audio-image tiles, VBI/HBI video canvases, GUI/embodiment actions, tool/sensor
framing, hyperbolic retrieval) plus per-modality telemetry, calibration,
safety hygiene, provenance, multimodal slop detection, latency probes and a
live streaming inference harness.

New files only -- no existing source, header, Makefile, script or test was
modified:

- `include/wubu_omni_unify.h` -- public C11 API and runtime config
- `src/wubu_omni_unify.c` -- implementation (libc + libm only)
- `tests/test_omni_unify.c` -- deterministic test suite
- `docs/WAVE9A_OMNI_UNIFY.md` -- this document

Timeless naming and zero baked manifold constants. Every curvature, threshold,
schedule ratio, window, bin count, latency budget and dimension lives in
`WuBuOmniUnifyCfg` (or is passed explicitly by the caller). All defaults are
supplied by `wubu_omni_unify_default_cfg()` and tests override them.

## Exact gaps closed (OMNI-119 .. OMNI-135)

| ID | Upgrade | Public API | Test |
|---|---|---|---|
| OMNI-119 | Per-modality live telemetry (loss/BPC/tok/s + operating point) with JSON and sitrep line | `wubu_omni_telemetry_reset/observe/json/write_json/sitrep_line` | `test_omni_119_telemetry` |
| OMNI-120 | Deterministic malformed-media fuzz probes and suite (PNG, ZS header, zero-dim, WAV) | `wubu_omni_fuzz_probe`, `wubu_omni_fuzz_suite` | `test_omni_120_fuzz` |
| OMNI-121 | Pure-stdlib Omni scorecard probes with Wilson 95% CIs | `wubu_omni_wilson_ci95`, `wubu_omni_score_probe_*` | `test_omni_121_scorecard` |
| OMNI-122 | WuBuZephyr audio fidelity & phase-coherence gate | `wubu_omni_audio_fidelity_gate` | `test_omni_122_audio` |
| OMNI-123 | Modality Maturity Index (paired modality-ablation probes) | `wubu_omni_mmi_eval` | `test_omni_123_mmi` |
| OMNI-124 | Visual PSNR / SSIM / color-hist EMD + spatial-composition layout probe | `wubu_omni_psnr`, `wubu_omni_ssim`, `wubu_omni_color_hist_emd`, `wubu_omni_visual_fidelity_probe`, `wubu_omni_visual_layout_probe` | `test_omni_124_visual` |
| OMNI-125 | Cross-modal hyperbolic retrieval & taxonomy entailment gate | `wubu_omni_retrieval_gate` | `test_omni_125_retrieval` |
| OMNI-126 | GUI / desktop action token-stream round-trip | `wubu_omni_gui_action_roundtrip` | `test_omni_126_gui` |
| OMNI-127 | Continuous H-step motor action-chunking head with FD-verified gradients | `wubu_omni_action_chunk_*` | `test_omni_127_action_chunk` |
| OMNI-128 | Structured tool-call / code-exec / sensor framing + checksummed `sensor_ts` envelope | `wubu_omni_tool_frame_roundtrip`, `wubu_omni_sensor_ts_*` | `test_omni_128_tool_sensor` |
| OMNI-129 | Cross-modal hallucination & counterfactual-swap grounding gate | `wubu_omni_grounding_gate` | `test_omni_129_grounding` |
| OMNI-130 | Real-time full-duplex latency / RTF harness (TTFA p50/p95, audio RT, video FPS, barge-in) | `wubu_omni_latency_bench` | `test_omni_130_latency` |
| OMNI-131 | Multimodal prompt-injection & typographic-attack hygiene boundary | `wubu_omni_untrusted_wrap`, `wubu_omni_untrusted_scan`, `wubu_omni_typographic_injection_score` | `test_omni_131_hygiene` |
| OMNI-132 | Multimodal PII, secret-in-screenshot & license allowlist filter | `wubu_omni_pii_scan`, `wubu_omni_license_allowed` | `test_omni_132_pii` |
| OMNI-133 | Generated-media provenance: PNG `tEXt` chunk + Zephyr 16px `ZS` header flag | `wubu_omni_provenance_png_*`, `wubu_omni_provenance_zephyr_*` | `test_omni_133_provenance` |
| OMNI-134 | Multimodal 8-gram / column-cosine / action-loop slop detector | `wubu_omni_slop_eval` | `test_omni_134_slop` |
| OMNI-135 | End-to-end pure-C11 Omni smoke suite + live streaming inference harness | `wubu_omni_unify_smoke`, `wubu_omni_live_*` | `test_omni_135_smoke_and_live` |

All 17 gaps are closed: **17/17**.

## Before / after measurement

- Before: OMNI-119 .. OMNI-135 had no unified self-contained pipeline; the
  integrated text + RGB + Zephyr audio + VBI/HBI video + action + safety +
  telemetry + latency + live-streaming path had 0 dedicated assertions.
- After: 17/17 IDs implemented in 4 new files and covered by **198
  assertions**, 198 pass, 0 fail, 0 warnings, 0 sanitizer findings, 0 leaks.

## Measured test metrics

Optimized build:

```bash
gcc -std=c11 -O2 -Wall -Wextra -Werror -Iinclude \
  tests/test_omni_unify.c src/wubu_omni_unify.c \
  obj/std/src/wubu_omni.o obj/std/src/wubu_register.o \
  obj/std/src/wubu_plato_key.o obj/std/src/wubu_space.o \
  obj/std/src/wubu_hive.o obj/std/src/wubu_opt.o \
  obj/std/src/wubu_tiling.o obj/std/src/wubu_pretrain.o \
  obj/std/src/wubu_bench.o obj/std/src/wubu_ball_attn.o \
  obj/std/src/wubu_kvfs.o obj/std/src/wubu_kvfs_pager.o \
  obj/std/src/wubu_model.o -lm -lpthread -o /tmp/test_omni_unify
/tmp/test_omni_unify
```

Result: `pass=198 fail=0 total=198`.

Representative measured values:

- OMNI-120: fuzz suite `11/11` malformed-media probes rejected cleanly.
- OMNI-121: Wilson CI95 `0.096168` at `n=100, p=0.5`; `0.349961` at `n=4`.
- OMNI-122: clean SNR `120.00 dB`, noisy SNR `-3.01 dB`, clean phase
  coherence `1.0000`; tight threshold flips the gate.
- OMNI-123: MMI `0.6250`, cross-modal gain over text-only `0.7250`.
- OMNI-124: perturbed PSNR `13.9904 dB`, SSIM `0.8071`, hist EMD `1.2305`;
  identical images hit PSNR `120 dB` / SSIM `1.0`; layout probe counts
  left/right objects `(1, 1)`.
- OMNI-125: aligned R@1 `1.0000`, MRR `1.0000`, entailment `1.0000`; shuffled
  gold lowers R@1.
- OMNI-127: finite-difference gradient errors `2.56e-07` (feature),
  `7.30e-09` (weight), `2.14e-09` (bias), all `< 1e-6`.
- OMNI-130: TTFA p50 `0.379 ms`, p95 `0.388 ms`, audio round-trip
  `0.848 ms`, video ingest `744727.3 FPS`, barge-in `0.000 ms`.
- OMNI-131: typographic overlap `1.0000` on injection, `0.0000` on unrelated.
- OMNI-134: repeated-token entropy `0.0000`, varied-token entropy `5.6029`,
  stuck Zephyr column cosine `1.000000`, action loop length `6`.
- OMNI-135: high-precision 16-bit PCM RGB-framed multi-tone/chirp round-trip
  SNR `93.63 dB` (`>= 40.0 dB` hard gate, checksum-rejected corruption);
  smoke suite `15/15` subsystems pass.

Sanitizer build (`ASan + UBSan + LSan`):

```bash
gcc -std=c11 -D_POSIX_C_SOURCE=200809L -Wall -Wextra -Werror -Iinclude \
  -O1 -g -fsanitize=address,undefined,leak \
  tests/test_omni_unify.c src/wubu_omni_unify.c \
  obj/san/src/wubu_plato_key.o obj/san/src/wubu_register.o \
  obj/san/src/wubu_tiling.o obj/san/src/wubu_space.o \
  obj/san/src/wubu_hive.o obj/san/src/wubu_opt.o \
  obj/san/src/wubu_pretrain.o obj/san/src/wubu_bench.o \
  obj/san/src/wubu_ball_attn.o obj/san/src/wubu_omni.o \
  obj/san/src/wubu_kvfs.o obj/san/src/wubu_kvfs_pager.o \
  obj/san/src/wubu_model.o -lm -lpthread -o /tmp/test_omni_unify_san
ASAN_OPTIONS=detect_leaks=1:abort_on_error=1 \
UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 \
  /tmp/test_omni_unify_san
```

Result: `pass=198 fail=0 total=198`, 0 leaks, 0 UB, 0 ASan errors.

## Repository gates

- `make clean && make -j4 all && make -j4 fast`: pass, 0 warnings.
- `make -j4 test`: pass.
- `make -j4 san`: pass (0 leaks, 0 UB).
- `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh`: `15 passed, 0 failed`.
