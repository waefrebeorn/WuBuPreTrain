# WuBu Swarm Wave Lane wave_08_lane_4

Wave: `wave_08`  |  Lane: 4  |  Priority mix: {"P0": 8, "P1": 2, "P2": 0}

## File locks (exclusive, conflict-free)

You may ONLY modify these paths:

- `src/wubu_omni_reason.c`

Do NOT edit `Makefile`, `src/wubu_main.c`, `include/wubu_model.h`, or
`scripts/wubu_regression_eval.sh` unless that exact path is listed above.
Shared integration files are reserved for the lane that owns them in this wave;
cross-lane edits are the #1 cause of merge conflicts and are forbidden here.

## Gaps assigned to this lane

### GAP-0481 (P0, original wave 1)

- **File:** `src/wubu_omni_reason.c`
- **Weakness:** Multimodal post-training mixes flow matching, AR loss, and z-loss with hand-tuned lambdas and no modality-specific gradient balance. Boundary coverage for wubu_reason_z_loss, wubu_reason_flow_matching_loss, wubu_reason_transfusion_loss, wubu_reason_curriculum_plan is missing for empty, singleton, unaligned, non-multiple-width, and capacity-limit inputs.
- **Fix:** Add adaptive loss balancing, per-modality gradient-norm caps, and a curriculum stage contract. Add explicit boundary cases and scalar fallbacks for each edge shape, returning deterministic error codes.
- **Metric target:** modality gradient ratios within 2x and no degradation > 0.5% on text BPC; all 1,000 boundary and fuzz lengths handled with 0 memory faults and 100% pass

### GAP-0482 (P0, original wave 1)

- **File:** `src/wubu_omni_reason.c`
- **Weakness:** Multimodal post-training mixes flow matching, AR loss, and z-loss with hand-tuned lambdas and no modality-specific gradient balance. The wubu_reason_z_loss, wubu_reason_flow_matching_loss, wubu_reason_transfusion_loss, wubu_reason_curriculum_plan path has no guard for non-finite rewards, zero-variance groups, or overflowing KL terms.
- **Fix:** Add adaptive loss balancing, per-modality gradient-norm caps, and a curriculum stage contract. Add finite reward clamps, epsilon floors for group mean/std, and KL clamping.
- **Metric target:** modality gradient ratios within 2x and no degradation > 0.5% on text BPC; 0 NaN/Inf over 10,000 randomized reward distributions

### GAP-0781 (P0, original wave 1)

- **File:** `src/wubu_omni_reason.c`
- **Weakness:** Media parsers validate headers but do not enforce full-length bounds, chunk ordering, or sanitizer-safe decode for malformed inputs. Boundary coverage for wubu_reason_wav_decode, wubu_reason_png_decode, wubu_reason_jpeg_probe, wubu_reason_png_has_iend, wubu_reason_zephyr_encode_tile is missing for empty, singleton, unaligned, non-multiple-width, and capacity-limit inputs.
- **Fix:** Harden each parser with strict length tables, iterative chunk validation, and a shared fuzz corpus. Add explicit boundary cases and scalar fallbacks for each edge shape, returning deterministic error codes.
- **Metric target:** 0 sanitizer findings on 10k malformed files and >= 99% valid-file acceptance; all 1,000 boundary and fuzz lengths handled with 0 memory faults and 100% pass

### GAP-0782 (P0, original wave 1)

- **File:** `src/wubu_omni_reason.c`
- **Weakness:** Media parsers validate headers but do not enforce full-length bounds, chunk ordering, or sanitizer-safe decode for malformed inputs. No finite-value, norm, or epsilon guard exists around wubu_reason_wav_decode, wubu_reason_png_decode, wubu_reason_jpeg_probe, wubu_reason_png_has_iend, wubu_reason_zephyr_encode_tile at curvature and scale extremes, so NaN/Inf can propagate silently.
- **Fix:** Harden each parser with strict length tables, iterative chunk validation, and a shared fuzz corpus. Add finite checks, config-derived norm clamps, epsilon floors, and early structured errors.
- **Metric target:** 0 sanitizer findings on 10k malformed files and >= 99% valid-file acceptance; 0 NaN/Inf over 10,000 randomized extreme-scale inputs and max_bn2 <= 0.999

### GAP-0483 (P0, original wave 2)

- **File:** `src/wubu_omni_reason.c`
- **Weakness:** Multimodal post-training mixes flow matching, AR loss, and z-loss with hand-tuned lambdas and no modality-specific gradient balance. There is no independent differential or brute-force oracle for wubu_reason_z_loss, wubu_reason_flow_matching_loss, wubu_reason_transfusion_loss, wubu_reason_curriculum_plan, so silent drift from the reference math is undetected.
- **Fix:** Add adaptive loss balancing, per-modality gradient-norm caps, and a curriculum stage contract. Add finite-difference or brute-force reference tests for wubu_reason_z_loss, wubu_reason_flow_matching_loss, wubu_reason_transfusion_loss, wubu_reason_curriculum_plan over multiple seeds with tolerance assertions.
- **Metric target:** modality gradient ratios within 2x and no degradation > 0.5% on text BPC; max relative error <= 1e-4 for numeric paths and exact match 100% for discrete paths

### GAP-0484 (P0, original wave 2)

- **File:** `src/wubu_omni_reason.c`
- **Weakness:** Multimodal post-training mixes flow matching, AR loss, and z-loss with hand-tuned lambdas and no modality-specific gradient balance. No deterministic malformed-input fuzz or regression fixture is wired into the gate for wubu_reason_z_loss, wubu_reason_flow_matching_loss, wubu_reason_transfusion_loss, wubu_reason_curriculum_plan.
- **Fix:** Add adaptive loss balancing, per-modality gradient-norm caps, and a curriculum stage contract. Add a deterministic fuzz corpus and fast regression fixture for wubu_reason_z_loss, wubu_reason_flow_matching_loss, wubu_reason_transfusion_loss, wubu_reason_curriculum_plan to scripts/wubu_regression_eval.sh.
- **Metric target:** modality gradient ratios within 2x and no degradation > 0.5% on text BPC; fuzz and regression gate 100% pass in <= 2 s per suite with 0 leaks or sanitizer findings

### GAP-0783 (P0, original wave 2)

- **File:** `src/wubu_omni_reason.c`
- **Weakness:** Media parsers validate headers but do not enforce full-length bounds, chunk ordering, or sanitizer-safe decode for malformed inputs. There is no independent differential or brute-force oracle for wubu_reason_wav_decode, wubu_reason_png_decode, wubu_reason_jpeg_probe, wubu_reason_png_has_iend, wubu_reason_zephyr_encode_tile, so silent drift from the reference math is undetected.
- **Fix:** Harden each parser with strict length tables, iterative chunk validation, and a shared fuzz corpus. Add finite-difference or brute-force reference tests for wubu_reason_wav_decode, wubu_reason_png_decode, wubu_reason_jpeg_probe, wubu_reason_png_has_iend, wubu_reason_zephyr_encode_tile over multiple seeds with tolerance assertions.
- **Metric target:** 0 sanitizer findings on 10k malformed files and >= 99% valid-file acceptance; max relative error <= 1e-4 for numeric paths and exact match 100% for discrete paths

### GAP-0784 (P0, original wave 2)

- **File:** `src/wubu_omni_reason.c`
- **Weakness:** Media parsers validate headers but do not enforce full-length bounds, chunk ordering, or sanitizer-safe decode for malformed inputs. No deterministic malformed-input fuzz or regression fixture is wired into the gate for wubu_reason_wav_decode, wubu_reason_png_decode, wubu_reason_jpeg_probe, wubu_reason_png_has_iend, wubu_reason_zephyr_encode_tile.
- **Fix:** Harden each parser with strict length tables, iterative chunk validation, and a shared fuzz corpus. Add a deterministic fuzz corpus and fast regression fixture for wubu_reason_wav_decode, wubu_reason_png_decode, wubu_reason_jpeg_probe, wubu_reason_png_has_iend, wubu_reason_zephyr_encode_tile to scripts/wubu_regression_eval.sh.
- **Metric target:** 0 sanitizer findings on 10k malformed files and >= 99% valid-file acceptance; fuzz and regression gate 100% pass in <= 2 s per suite with 0 leaks or sanitizer findings

### GAP-0485 (P1, original wave 3)

- **File:** `src/wubu_omni_reason.c`
- **Weakness:** Multimodal post-training mixes flow matching, AR loss, and z-loss with hand-tuned lambdas and no modality-specific gradient balance. The wubu_reason_z_loss, wubu_reason_flow_matching_loss, wubu_reason_transfusion_loss, wubu_reason_curriculum_plan rollout and update path runs synchronously and single-process with no batched or parallel execution or measured scaling.
- **Fix:** Add adaptive loss balancing, per-modality gradient-norm caps, and a curriculum stage contract. Add batched rollout workers and parallel gradient accumulation with deterministic reduction order.
- **Metric target:** modality gradient ratios within 2x and no degradation > 0.5% on text BPC; >= 2x rollout throughput on 4 workers with identical updates

### GAP-0486 (P1, original wave 3)

- **File:** `src/wubu_omni_reason.c`
- **Weakness:** Multimodal post-training mixes flow matching, AR loss, and z-loss with hand-tuned lambdas and no modality-specific gradient balance. The wubu_reason_z_loss, wubu_reason_flow_matching_loss, wubu_reason_transfusion_loss, wubu_reason_curriculum_plan path allocates per-rollout buffers and copies full prompt histories for every group member.
- **Fix:** Add adaptive loss balancing, per-modality gradient-norm caps, and a curriculum stage contract. Share prompt state across group rollouts, reuse bounded buffers, and stage responses one at a time.
- **Metric target:** modality gradient ratios within 2x and no degradation > 0.5% on text BPC; >= 30% lower peak RSS at group size 8

## Required gates (run inside this worktree)

- `make clean && make -j4 all && make -j4 fast` (0 warnings, `-Werror`)
- `make -j4 test` (100% pass)
- `make -j4 san` (ASan + UBSan + LSan, 0 leaks, 0 UB)
- `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` (100% pass)
- `python3 scripts/wubu_gap_orchestrator.py --self-test`

Commit cleanly on your branch. Do not push. Do not rewrite history.
