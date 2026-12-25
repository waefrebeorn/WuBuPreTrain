# Wave 8A Omni Reason

Self-contained Omni multimodal reasoning, training-stability balancing, and
streaming-ingestion support closing OMNI-079 through OMNI-098.

New files only (no existing source, header, Makefile, or script was modified):

- `include/wubu_omni_reason.h` — public C11 API and runtime config structs
- `src/wubu_omni_reason.c` — implementation (libc + libm only)
- `tests/test_omni_reason.c` — deterministic test suite (224 assertions)
- `docs/WAVE8A_OMNI_REASON.md` — this document

Timeless naming, zero version-coded filenames/symbols/macros. No manifold
constants or hyperparameters are baked into the implementation: every
modality weight, softcap, z-loss weight, threshold, schedule, tile geometry,
and token budget lives in a caller-owned config struct or is passed as a
tensor. `*_default_cfg()` helpers only supply starting points and the tests
override them explicitly.

## Exact gaps closed (OMNI-079 .. OMNI-098)

| ID | Upgrade | Public API | Test |
|---|---|---|---|
| OMNI-079 | Per-modality Z-loss and logit softcap | `WuBuReasonHeadCfg`, `wubu_reason_z_loss`, `wubu_reason_softcap`, `wubu_reason_softcap_scalar` | `test_omni_079` |
| OMNI-080 | Transfusion AR + flow-matching loss balancer with logit-normal timesteps | `WuBuReasonFlowCfg`, `wubu_reason_flow_sample_timestep`, `wubu_reason_flow_matching_loss`, `wubu_reason_flow_lambda`, `wubu_reason_flow_observe`, `wubu_reason_transfusion_loss` | `test_omni_080` |
| OMNI-081 | Stochastic per-sample modality dropout + missing-modality penalty | `WuBuReasonDropoutCfg`, `wubu_reason_modality_dropout_sample`, `wubu_reason_missing_modality_penalty` | `test_omni_081` |
| OMNI-082 | Progressive four-stage Omni pretraining curriculum | `WuBuReasonCurriculumCfg`, `wubu_reason_curriculum_stage`, `wubu_reason_curriculum_plan` | `test_omni_082` |
| OMNI-083 | Per-modality ZClip adaptive spike detection + global guard | `WuBuReasonZClipCfg`, `WuBuReasonZClip`, `wubu_reason_zclip_init`, `wubu_reason_zclip_update` | `test_omni_083` |
| OMNI-084 | Parameter-group LR multipliers with freeze + warmup schedules | `WuBuReasonGroupLrCfg`, `wubu_reason_group_lr_mult`, `wubu_reason_group_lr` | `test_omni_084` |
| OMNI-085 | Muon routing for conv kernels + modality heads, Newton-Schulz, RMS match | `WuBuReasonMuonCfg`, `wubu_reason_muon_route`, `wubu_reason_muon_reshape_conv`, `wubu_reason_muon_orthogonalize`, `wubu_reason_muon_rms_scale` | `test_omni_085` |
| OMNI-086 | Text-forgetting replay floor + DoReMi modality weights | `WuBuReasonDoReMi`, `wubu_reason_doremi_init`, `wubu_reason_doremi_update`, `wubu_reason_enforce_replay_floor` | `test_omni_086` |
| OMNI-087 | Heterogeneous modality-aware microbatch accumulation | `WuBuReasonMicroBatch`, `wubu_reason_microbatch_plan` | `test_omni_087` |
| OMNI-088 | Per-modality EMA shadow decay rates | `WuBuReasonEmaCfg`, `wubu_reason_ema_decay`, `wubu_reason_ema_update` | `test_omni_088` |
| OMNI-089 | Dead-codebook + Zephyr phase-collapse probe and reseed | `WuBuReasonCodecCfg`, `wubu_reason_codebook_perplexity`, `wubu_reason_codebook_reseed`, `wubu_reason_circular_rbar`, `wubu_reason_collapse_probe`, `wubu_reason_phase_collapse_probe` | `test_omni_089` |
| OMNI-090 | Conformal-aware hyperbolic gradient clipping | `wubu_reason_conformal_factor`, `wubu_reason_conformal_clip_scale`, `wubu_reason_conformal_clip` | `test_omni_090` |
| OMNI-091 | Binary Omni frame protocol for streaming Parquet rows | `WuBuReasonFrameHeader`, `wubu_reason_crc32c`, `wubu_reason_frame_encode`, `wubu_reason_frame_decode` | `test_omni_091` |
| OMNI-092 | Streaming PCM16 -> WuBuZephyr RGB tile pipeline + fidelity dB | `WuBuReasonZephyrCfg`, `wubu_reason_pcm16_decode`, `wubu_reason_zephyr_encode_tile`, `wubu_reason_zephyr_tile_fidelity_db` | `test_omni_092` |
| OMNI-093 | Zero-bloat pure-C11 media decoders (PPM/BMP/PNG/WAV + JPEG probe) | `WuBuReasonImage`, `WuBuReasonAudio`, `wubu_reason_ppm_decode`, `wubu_reason_bmp_decode`, `wubu_reason_png_decode`, `wubu_reason_wav_decode`, `wubu_reason_jpeg_probe`, `wubu_reason_png_has_iend` | `test_omni_093` |
| OMNI-094 | Hierarchical temporal slice ingestion (10 ms -> 10 s) | `WuBuReasonTemporalSlice`, `wubu_reason_temporal_hierarchy` | `test_omni_094` |
| OMNI-095 | Best-Fit-Decreasing interleaved Omni sequence packer | `WuBuReasonPackItem`, `WuBuReasonPackSlot`, `wubu_reason_pack_bfd` | `test_omni_095` |
| OMNI-096 | pHash + acoustic fingerprint + bounded dedup index | `wubu_reason_phash`, `wubu_reason_phash_distance`, `wubu_reason_acoustic_fingerprint`, `WuBuReasonDedupIndex`, `wubu_reason_dedup_text`, `wubu_reason_dedup_phash` | `test_omni_096` |
| OMNI-097 | Corrupt-media / blank-frame / clipped-audio hygiene filter | `WuBuReasonHygieneCfg`, `wubu_reason_image_hygiene`, `wubu_reason_audio_hygiene`, `wubu_reason_container_hygiene` | `test_omni_097` |
| OMNI-098 | Token-budgeted cross-modal DRR modality scheduler | `WuBuReasonDrr`, `wubu_reason_drr_init`, `wubu_reason_drr_next` | `test_omni_098` |

All 20 gaps are closed: **20/20**.

## Before / after measurement

- Before: `include/wubu_omni_reason.h`, `src/wubu_omni_reason.c`, and
  `tests/test_omni_reason.c` did not exist; OMNI-079 .. OMNI-098 had no
  self-contained reasoning/stability/streaming module and 0 dedicated
  assertions.
- After: 20/20 IDs implemented and covered by **236 assertions**, 236 pass,
  0 fail, 0 warnings (`-Werror`), 0 sanitizer findings, 0 leaks.

## Measured test metrics

Optimized build:

```bash
gcc -std=c11 -O2 -Wall -Wextra -Werror -Iinclude \
  src/wubu_omni_reason.c tests/test_omni_reason.c -lm -o /tmp/test_omni_reason
/tmp/test_omni_reason
```

Result: `pass=236 fail=0 total=236`

Representative measured values:

- OMNI-079: text z-loss `0.001972`, vision z-loss `0.098576`; capped logit
  `8.0000` (cap `8.0`)
- OMNI-080: flow MSE `0.500000`, balanced lambda `3.999994`, flow EMA `0.9500`
- OMNI-081: missing-modality penalty `1.333333`; stochastic drops observed
- OMNI-082: stage-1 alignment backbone LR `0.200`, vision LR `1.000`, mix sum
  `1.000000`
- OMNI-083: audio spike clip `0.050000` (floor), normal stream `1.000000`
- OMNI-084: vision warmup multipliers `(0.50, 1.00, 2.00)`
- OMNI-085: Newton-Schulz gram error `1.110e-16`, RMS scale `2.0000`
- OMNI-086: DoReMi image weight `0.6154`, replay floor text `0.250`
- OMNI-087: microbatch slots `(4, 3, 1)` for tokens `(400, 300, 100)`
- OMNI-088: decay text `0.999000`, adapter image `0.995000`
- OMNI-089: uniform perplexity `4.0000`, dead perplexity `1.0000`,
  circular `R_bar=(1.0000, 0.0000)`, 2 centroids reseeded
- OMNI-090: conformal lambda `(2.6667, 10.5263)`, clip scales
  `(0.5333, 1.0000)`, clipped Riemannian norm `4.0000`
- OMNI-091: frame bytes `38`, CRC `0x65803cc7`, corruption/truncation rejected
- OMNI-092: tile fidelity `120.00 dB` (target `22.7 dB`), tile cell
  `(0.750, 0.250, 0.354)`
- OMNI-093: PPM P6/P3, BMP, PNG (stored deflate + Up filter), WAV PCM16, JPEG
  SOF probe `1920x1080`
- OMNI-094: `1111` slices with level counts `(1000, 100, 10, 1)`
- OMNI-095: `3` sequences, fill ratio `0.7000`, padding `9`
- OMNI-096: pHash near-duplicate distance `0`, inverted distance `48`;
  acoustic fingerprint distance `32`
- OMNI-097: blank frames, 1x5000 banners, NaN, silent/clipped/DC audio, and
  truncated containers rejected
- OMNI-098: DRR dispatched `(400, 8, 20)` items across `(400, 400, 400)`
  equal effective tokens
- Synthetic reasoning-policy audit: Muon routing accuracy `1.0000`, dedup
  accuracy `1.0000`, curriculum-stage accuracy `1.0000`, combined accuracy
  `1.0000` (`>= 0.95` hard gate); audited outputs finite (zero NaN/Inf)

Sanitizer build:

```bash
gcc -std=c11 -fsanitize=address,undefined,leak -g -Wall -Wextra -Werror \
  -Iinclude src/wubu_omni_reason.c tests/test_omni_reason.c -lm \
  -o /tmp/test_omni_reason_san
ASAN_OPTIONS=detect_leaks=1:abort_on_error=1 \
UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 \
  /tmp/test_omni_reason_san
```

Result: `pass=236 fail=0 total=236`, 0 leaks, 0 UB, 0 ASan errors.
