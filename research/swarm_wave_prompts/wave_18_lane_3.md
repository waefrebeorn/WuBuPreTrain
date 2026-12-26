# WuBu Swarm Wave Lane wave_18_lane_3

Wave: `wave_18`  |  Lane: 3  |  Priority mix: {"P0": 0, "P1": 6, "P2": 4}

## File locks (exclusive, conflict-free)

You may ONLY modify these paths:

- `src/wubu_omni_reason.c`

Do NOT edit `Makefile`, `src/wubu_main.c`, `include/wubu_model.h`, or
`scripts/wubu_regression_eval.sh` unless that exact path is listed above.
Shared integration files are reserved for the lane that owns them in this wave;
cross-lane edits are the #1 cause of merge conflicts and are forbidden here.

## Gaps assigned to this lane

### GAP-0785 (P1, original wave 3)

- **File:** `src/wubu_omni_reason.c`
- **Weakness:** Media parsers validate headers but do not enforce full-length bounds, chunk ordering, or sanitizer-safe decode for malformed inputs. The wubu_reason_wav_decode, wubu_reason_png_decode, wubu_reason_jpeg_probe, wubu_reason_png_has_iend, wubu_reason_zephyr_encode_tile hot path remains scalar with no runtime AVX2/AVX-512 dispatch or blocked reduction.
- **Fix:** Harden each parser with strict length tables, iterative chunk validation, and a shared fuzz corpus. Add AVX2 and AVX-512 kernels behind runtime ISA dispatch, keep a scalar oracle, and block loops for cache reuse.
- **Metric target:** 0 sanitizer findings on 10k malformed files and >= 99% valid-file acceptance; >= 2.0x throughput vs current scalar path on a representative 4M-element workload

### GAP-0786 (P1, original wave 3)

- **File:** `src/wubu_omni_reason.c`
- **Weakness:** Media parsers validate headers but do not enforce full-length bounds, chunk ordering, or sanitizer-safe decode for malformed inputs. The wubu_reason_wav_decode, wubu_reason_png_decode, wubu_reason_jpeg_probe, wubu_reason_png_has_iend, wubu_reason_zephyr_encode_tile path repeatedly reads unpacked, unaligned buffers and allocates scratch per call, increasing cache misses and RSS.
- **Fix:** Harden each parser with strict length tables, iterative chunk validation, and a shared fuzz corpus. Pack operands into 64-byte-aligned tiled buffers, hoist invariants, and use caller-provided bounded scratch.
- **Metric target:** 0 sanitizer findings on 10k malformed files and >= 99% valid-file acceptance; >= 30% lower peak RSS and >= 1.5x cache efficiency on a 4096-token batch

### GAP-0487 (P1, original wave 4)

- **File:** `src/wubu_omni_reason.c`
- **Weakness:** Multimodal post-training mixes flow matching, AR loss, and z-loss with hand-tuned lambdas and no modality-specific gradient balance. The wubu_reason_z_loss, wubu_reason_flow_matching_loss, wubu_reason_transfusion_loss, wubu_reason_curriculum_plan post-training path caches full f32 logits and oversized token masks with no fp16 reference cache or compact mask representation.
- **Fix:** Add adaptive loss balancing, per-modality gradient-norm caps, and a curriculum stage contract. Add fp16 reference logits, packed uint8 masks, and measured reward drift bounds.
- **Metric target:** modality gradient ratios within 2x and no degradation > 0.5% on text BPC; >= 2x memory reduction with <= 0.5% reward drift

### GAP-0488 (P1, original wave 4)

- **File:** `src/wubu_omni_reason.c`
- **Weakness:** Multimodal post-training mixes flow matching, AR loss, and z-loss with hand-tuned lambdas and no modality-specific gradient balance. Thresholds in wubu_reason_z_loss, wubu_reason_flow_matching_loss, wubu_reason_transfusion_loss, wubu_reason_curriculum_plan are literal constants with no WuBuConfig field, CLI parsing, or range validation.
- **Fix:** Add adaptive loss balancing, per-modality gradient-norm caps, and a curriculum stage contract. Move every threshold into WuBuConfig, parse a CLI override, validate ranges, and include it in the config fingerprint.
- **Metric target:** modality gradient ratios within 2x and no degradation > 0.5% on text BPC; 0 hardcoded thresholds in the audited path and 100% config/CLI roundtrip pass

### GAP-0787 (P1, original wave 4)

- **File:** `src/wubu_omni_reason.c`
- **Weakness:** Media parsers validate headers but do not enforce full-length bounds, chunk ordering, or sanitizer-safe decode for malformed inputs. Only an f32 path exists for wubu_reason_wav_decode, wubu_reason_png_decode, wubu_reason_jpeg_probe, wubu_reason_png_has_iend, wubu_reason_zephyr_encode_tile; there is no error-bounded fp16/int8/ternary or compact-encoding variant for edge deployment.
- **Fix:** Harden each parser with strict length tables, iterative chunk validation, and a shared fuzz corpus. Add quantized or compact variants with per-row scales and measure error against the f32 or canonical oracle.
- **Metric target:** 0 sanitizer findings on 10k malformed files and >= 99% valid-file acceptance; <= 2% relative error, 100% bit-exact roundtrip, and >= 1.5x throughput at reduced bytes

### GAP-0788 (P1, original wave 4)

- **File:** `src/wubu_omni_reason.c`
- **Weakness:** Media parsers validate headers but do not enforce full-length bounds, chunk ordering, or sanitizer-safe decode for malformed inputs. Thresholds in wubu_reason_wav_decode, wubu_reason_png_decode, wubu_reason_jpeg_probe, wubu_reason_png_has_iend, wubu_reason_zephyr_encode_tile are literal constants with no WuBuConfig field, CLI parsing, or range validation.
- **Fix:** Harden each parser with strict length tables, iterative chunk validation, and a shared fuzz corpus. Move every threshold into WuBuConfig, parse a CLI override, validate ranges, and include it in the config fingerprint.
- **Metric target:** 0 sanitizer findings on 10k malformed files and >= 99% valid-file acceptance; 0 hardcoded thresholds in the audited path and 100% config/CLI roundtrip pass

### GAP-0489 (P2, original wave 5)

- **File:** `src/wubu_omni_reason.c`
- **Weakness:** Multimodal post-training mixes flow matching, AR loss, and z-loss with hand-tuned lambdas and no modality-specific gradient balance. The wubu_reason_z_loss, wubu_reason_flow_matching_loss, wubu_reason_transfusion_loss, wubu_reason_curriculum_plan path emits no structured counters, so regressions in errors, cycles, or memory are invisible to scorecards.
- **Fix:** Add adaptive loss balancing, per-modality gradient-norm caps, and a curriculum stage contract. Emit per-call counters, timing, and error totals into the scorecard/history JSONL with bounded cardinality.
- **Metric target:** modality gradient ratios within 2x and no degradation > 0.5% on text BPC; 100% required JSON fields populated with <= 1% runtime overhead

### GAP-0490 (P2, original wave 5)

- **File:** `src/wubu_omni_reason.c`
- **Weakness:** Multimodal post-training mixes flow matching, AR loss, and z-loss with hand-tuned lambdas and no modality-specific gradient balance. The wubu_reason_z_loss, wubu_reason_flow_matching_loss, wubu_reason_transfusion_loss, wubu_reason_curriculum_plan policy and preference caches are not serialized with CRC, so resumed RL runs cannot reproduce advantages or KL terms.
- **Fix:** Add adaptive loss balancing, per-modality gradient-norm caps, and a curriculum stage contract. Serialize policy, reference-logit cache, and RNG state with CRC and replay parity.
- **Metric target:** modality gradient ratios within 2x and no degradation > 0.5% on text BPC; 100% resume parity and 0 stale-reference drift

### GAP-0789 (P2, original wave 5)

- **File:** `src/wubu_omni_reason.c`
- **Weakness:** Media parsers validate headers but do not enforce full-length bounds, chunk ordering, or sanitizer-safe decode for malformed inputs. The wubu_reason_wav_decode, wubu_reason_png_decode, wubu_reason_jpeg_probe, wubu_reason_png_has_iend, wubu_reason_zephyr_encode_tile path emits no structured counters, so regressions in errors, cycles, or memory are invisible to scorecards.
- **Fix:** Harden each parser with strict length tables, iterative chunk validation, and a shared fuzz corpus. Emit per-call counters, timing, and error totals into the scorecard/history JSONL with bounded cardinality.
- **Metric target:** 0 sanitizer findings on 10k malformed files and >= 99% valid-file acceptance; 100% required JSON fields populated with <= 1% runtime overhead

### GAP-0790 (P2, original wave 5)

- **File:** `src/wubu_omni_reason.c`
- **Weakness:** Media parsers validate headers but do not enforce full-length bounds, chunk ordering, or sanitizer-safe decode for malformed inputs. State or configuration for wubu_reason_wav_decode, wubu_reason_png_decode, wubu_reason_jpeg_probe, wubu_reason_png_has_iend, wubu_reason_zephyr_encode_tile is not serialized and replay-verified, preventing reproducible resume.
- **Fix:** Harden each parser with strict length tables, iterative chunk validation, and a shared fuzz corpus. Add a CRC-protected self-describing checkpoint section and replay identical inputs after reload.
- **Metric target:** 0 sanitizer findings on 10k malformed files and >= 99% valid-file acceptance; 100% bit-exact state roundtrip and 100% corrupt-CRC rejection

## Required gates (run inside this worktree)

- `make clean && make -j4 all && make -j4 fast` (0 warnings, `-Werror`)
- `make -j4 test` (100% pass)
- `make -j4 san` (ASan + UBSan + LSan, 0 leaks, 0 UB)
- `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` (100% pass)
- `python3 scripts/wubu_gap_orchestrator.py --self-test`

Commit cleanly on your branch. Do not push. Do not rewrite history.
