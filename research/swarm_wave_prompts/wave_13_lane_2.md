# WuBu Swarm Wave Lane wave_13_lane_2

Wave: `wave_13`  |  Lane: 2  |  Priority mix: {"P0": 0, "P1": 10, "P2": 0}

## File locks (exclusive, conflict-free)

You may ONLY modify these paths:

- `scripts/stream_parquet.py`

Do NOT edit `Makefile`, `src/wubu_main.c`, `include/wubu_model.h`, or
`scripts/wubu_regression_eval.sh` unless that exact path is listed above.
Shared integration files are reserved for the lane that owns them in this wave;
cross-lane edits are the #1 cause of merge conflicts and are forbidden here.

## Gaps assigned to this lane

### GAP-0365 (P1, original wave 3)

- **File:** `scripts/stream_parquet.py`
- **Weakness:** Synthetic math and text generators produce only deterministic templates with no dedup against the real corpus and no difficulty calibration. The ProgrammaticMathGenerator, verify_math_expression, TemplateTextbookGenerator path runs single-threaded per-row Python loops with no batch reader or measured scaling curve.
- **Fix:** Add verified answer generation, n-gram decontamination, and difficulty stratification. Add batched prefetch and parallel decode with deterministic merge order.
- **Metric target:** 100% answer verification and <= 0.1% 13-gram overlap with held-out eval sets; >= 2x rows/s with a byte-identical output stream

### GAP-0366 (P1, original wave 3)

- **File:** `scripts/stream_parquet.py`
- **Weakness:** Synthetic math and text generators produce only deterministic templates with no dedup against the real corpus and no difficulty calibration. The ProgrammaticMathGenerator, verify_math_expression, TemplateTextbookGenerator path reallocates per-row byte buffers and keeps large Python structures resident instead of bounded streaming buffers.
- **Fix:** Add verified answer generation, n-gram decontamination, and difficulty stratification. Reuse bounded byte buffers, stream rows, and cap queue and replay memory.
- **Metric target:** 100% answer verification and <= 0.1% 13-gram overlap with held-out eval sets; <= 256 MiB RSS at a 1M-row stream and >= 1.5x cache efficiency

### GAP-0307 (P1, original wave 4)

- **File:** `scripts/stream_parquet.py`
- **Weakness:** Quality filtering is a fixed threshold cascade with no measured false-positive/false-negative audit and no multilingual normalization. The persisted state for QualityFilter, byte_shannon_entropy, row_passes_min_entropy, strict_utf8_bytes has no compact binary encoding or documented byte budget, so dedup and replay state grows unbounded.
- **Fix:** Add calibrated per-language quality gates measured on a labeled sample while keeping the filter deterministic. Add compact delta and MinHash array encoding with byte accounting and reload verification.
- **Metric target:** <= 5% false-reject on curated high-quality text and >= 99% pass on malformed UTF-8; <= 50% state bytes at 100% detection parity

### GAP-0308 (P1, original wave 4)

- **File:** `scripts/stream_parquet.py`
- **Weakness:** Quality filtering is a fixed threshold cascade with no measured false-positive/false-negative audit and no multilingual normalization. Thresholds in QualityFilter, byte_shannon_entropy, row_passes_min_entropy, strict_utf8_bytes are literal constants with no WuBuConfig field, CLI parsing, or range validation.
- **Fix:** Add calibrated per-language quality gates measured on a labeled sample while keeping the filter deterministic. Move every threshold into WuBuConfig, parse a CLI override, validate ranges, and include it in the config fingerprint.
- **Metric target:** <= 5% false-reject on curated high-quality text and >= 99% pass on malformed UTF-8; 0 hardcoded thresholds in the audited path and 100% config/CLI roundtrip pass

### GAP-0317 (P1, original wave 4)

- **File:** `scripts/stream_parquet.py`
- **Weakness:** Dedup combines rolling hashes, MinHash, and cross-page paragraph checks with no persisted index or documented mode tradeoff. The persisted state for RollingDedup, CrossPageParagraphDedup, PageSelfSimilaritySkipper has no compact binary encoding or documented byte budget, so dedup and replay state grows unbounded.
- **Fix:** Persist dedup indexes with bounded memory, emit overlap statistics, and add a deterministic mode matrix. Add compact delta and MinHash array encoding with byte accounting and reload verification.
- **Metric target:** >= 95% duplicate recall and <= 1% unique-document loss at 10M documents; <= 50% state bytes at 100% detection parity

### GAP-0318 (P1, original wave 4)

- **File:** `scripts/stream_parquet.py`
- **Weakness:** Dedup combines rolling hashes, MinHash, and cross-page paragraph checks with no persisted index or documented mode tradeoff. Thresholds in RollingDedup, CrossPageParagraphDedup, PageSelfSimilaritySkipper are literal constants with no WuBuConfig field, CLI parsing, or range validation.
- **Fix:** Persist dedup indexes with bounded memory, emit overlap statistics, and add a deterministic mode matrix. Move every threshold into WuBuConfig, parse a CLI override, validate ranges, and include it in the config fingerprint.
- **Metric target:** >= 95% duplicate recall and <= 1% unique-document loss at 10M documents; 0 hardcoded thresholds in the audited path and 100% config/CLI roundtrip pass

### GAP-0327 (P1, original wave 4)

- **File:** `scripts/stream_parquet.py`
- **Weakness:** DoReMi weights update from aggregate loss without per-domain variance control or epoch-level replay floors. The persisted state for doremi_update_weights, apply_curriculum_stage, loss_feedback_interleave_weights has no compact binary encoding or documented byte budget, so dedup and replay state grows unbounded.
- **Fix:** Add variance-normalized domain gains, explicit replay floors, and checkpointed mix state. Add compact delta and MinHash array encoding with byte accounting and reload verification.
- **Metric target:** validation BPC gap across domains <= 0.1 with 0 starvation over 50 updates; <= 50% state bytes at 100% detection parity

### GAP-0328 (P1, original wave 4)

- **File:** `scripts/stream_parquet.py`
- **Weakness:** DoReMi weights update from aggregate loss without per-domain variance control or epoch-level replay floors. Thresholds in doremi_update_weights, apply_curriculum_stage, loss_feedback_interleave_weights are literal constants with no WuBuConfig field, CLI parsing, or range validation.
- **Fix:** Add variance-normalized domain gains, explicit replay floors, and checkpointed mix state. Move every threshold into WuBuConfig, parse a CLI override, validate ranges, and include it in the config fingerprint.
- **Metric target:** validation BPC gap across domains <= 0.1 with 0 starvation over 50 updates; 0 hardcoded thresholds in the audited path and 100% config/CLI roundtrip pass

### GAP-0337 (P1, original wave 4)

- **File:** `scripts/stream_parquet.py`
- **Weakness:** Multiple replay buffers use incompatible sampling semantics and have no contamination checks or size accounting. The persisted state for ReplayBuffer, ByteReservoirReplayBuffer, LossStratifiedReplay, AnchoredReplayBuffer has no compact binary encoding or documented byte budget, so dedup and replay state grows unbounded.
- **Fix:** Unify replay selection behind one scheduler with capacity accounting, age decay, and contamination gating. Add compact delta and MinHash array encoding with byte accounting and reload verification.
- **Metric target:** replay hit rate >= 90% on protected domains and <= 5% stale-sample rate; <= 50% state bytes at 100% detection parity

### GAP-0338 (P1, original wave 4)

- **File:** `scripts/stream_parquet.py`
- **Weakness:** Multiple replay buffers use incompatible sampling semantics and have no contamination checks or size accounting. Thresholds in ReplayBuffer, ByteReservoirReplayBuffer, LossStratifiedReplay, AnchoredReplayBuffer are literal constants with no WuBuConfig field, CLI parsing, or range validation.
- **Fix:** Unify replay selection behind one scheduler with capacity accounting, age decay, and contamination gating. Move every threshold into WuBuConfig, parse a CLI override, validate ranges, and include it in the config fingerprint.
- **Metric target:** replay hit rate >= 90% on protected domains and <= 5% stale-sample rate; 0 hardcoded thresholds in the audited path and 100% config/CLI roundtrip pass

## Required gates (run inside this worktree)

- `make clean && make -j4 all && make -j4 fast` (0 warnings, `-Werror`)
- `make -j4 test` (100% pass)
- `make -j4 san` (ASan + UBSan + LSan, 0 leaks, 0 UB)
- `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` (100% pass)
- `python3 scripts/wubu_gap_orchestrator.py --self-test`

Commit cleanly on your branch. Do not push. Do not rewrite history.
