# WuBu Swarm Wave Lane wave_14_lane_4

Wave: `wave_14`  |  Lane: 4  |  Priority mix: {"P0": 0, "P1": 6, "P2": 4}

## File locks (exclusive, conflict-free)

You may ONLY modify these paths:

- `scripts/stream_parquet.py`

Do NOT edit `Makefile`, `src/wubu_main.c`, `include/wubu_model.h`, or
`scripts/wubu_regression_eval.sh` unless that exact path is listed above.
Shared integration files are reserved for the lane that owns them in this wave;
cross-lane edits are the #1 cause of merge conflicts and are forbidden here.

## Gaps assigned to this lane

### GAP-0347 (P1, original wave 4)

- **File:** `scripts/stream_parquet.py`
- **Weakness:** Weighted streaming lacks deterministic per-shard offsets across restarts and has no per-shard loss accounting beyond totals. The persisted state for stream_weighted_sources, DeficitRoundRobinScheduler, MultiConfigBlender, SeededWindowOffsetShuffler has no compact binary encoding or documented byte budget, so dedup and replay state grows unbounded.
- **Fix:** Add transactional shard cursors with deterministic shuffle seeds and per-shard yield and loss counters. Add compact delta and MinHash array encoding with byte accounting and reload verification.
- **Metric target:** 100% reproducible byte stream across 10 restarts and 0 duplicate rows within a cycle; <= 50% state bytes at 100% detection parity

### GAP-0348 (P1, original wave 4)

- **File:** `scripts/stream_parquet.py`
- **Weakness:** Weighted streaming lacks deterministic per-shard offsets across restarts and has no per-shard loss accounting beyond totals. Thresholds in stream_weighted_sources, DeficitRoundRobinScheduler, MultiConfigBlender, SeededWindowOffsetShuffler are literal constants with no WuBuConfig field, CLI parsing, or range validation.
- **Fix:** Add transactional shard cursors with deterministic shuffle seeds and per-shard yield and loss counters. Move every threshold into WuBuConfig, parse a CLI override, validate ranges, and include it in the config fingerprint.
- **Metric target:** 100% reproducible byte stream across 10 restarts and 0 duplicate rows within a cycle; 0 hardcoded thresholds in the audited path and 100% config/CLI roundtrip pass

### GAP-0357 (P1, original wave 4)

- **File:** `scripts/stream_parquet.py`
- **Weakness:** Shard discovery assumes stable HuggingFace URLs, and offsets are updated without cross-process locking or atomic compare-and-swap. The persisted state for discover_parquet_shards, MultiShardPageCursor, TransactionalCursor, sync_offsets has no compact binary encoding or documented byte budget, so dedup and replay state grows unbounded.
- **Fix:** Add content-addressed shard manifests, atomic cursor locks, and recovery from partial page reads. Add compact delta and MinHash array encoding with byte accounting and reload verification.
- **Metric target:** 0 corrupted resumes across 100 forced kills and <= 1 s resume latency; <= 50% state bytes at 100% detection parity

### GAP-0358 (P1, original wave 4)

- **File:** `scripts/stream_parquet.py`
- **Weakness:** Shard discovery assumes stable HuggingFace URLs, and offsets are updated without cross-process locking or atomic compare-and-swap. Thresholds in discover_parquet_shards, MultiShardPageCursor, TransactionalCursor, sync_offsets are literal constants with no WuBuConfig field, CLI parsing, or range validation.
- **Fix:** Add content-addressed shard manifests, atomic cursor locks, and recovery from partial page reads. Move every threshold into WuBuConfig, parse a CLI override, validate ranges, and include it in the config fingerprint.
- **Metric target:** 0 corrupted resumes across 100 forced kills and <= 1 s resume latency; 0 hardcoded thresholds in the audited path and 100% config/CLI roundtrip pass

### GAP-0367 (P1, original wave 4)

- **File:** `scripts/stream_parquet.py`
- **Weakness:** Synthetic math and text generators produce only deterministic templates with no dedup against the real corpus and no difficulty calibration. The persisted state for ProgrammaticMathGenerator, verify_math_expression, TemplateTextbookGenerator has no compact binary encoding or documented byte budget, so dedup and replay state grows unbounded.
- **Fix:** Add verified answer generation, n-gram decontamination, and difficulty stratification. Add compact delta and MinHash array encoding with byte accounting and reload verification.
- **Metric target:** 100% answer verification and <= 0.1% 13-gram overlap with held-out eval sets; <= 50% state bytes at 100% detection parity

### GAP-0368 (P1, original wave 4)

- **File:** `scripts/stream_parquet.py`
- **Weakness:** Synthetic math and text generators produce only deterministic templates with no dedup against the real corpus and no difficulty calibration. Thresholds in ProgrammaticMathGenerator, verify_math_expression, TemplateTextbookGenerator are literal constants with no WuBuConfig field, CLI parsing, or range validation.
- **Fix:** Add verified answer generation, n-gram decontamination, and difficulty stratification. Move every threshold into WuBuConfig, parse a CLI override, validate ranges, and include it in the config fingerprint.
- **Metric target:** 100% answer verification and <= 0.1% 13-gram overlap with held-out eval sets; 0 hardcoded thresholds in the audited path and 100% config/CLI roundtrip pass

### GAP-0309 (P2, original wave 5)

- **File:** `scripts/stream_parquet.py`
- **Weakness:** Quality filtering is a fixed threshold cascade with no measured false-positive/false-negative audit and no multilingual normalization. The QualityFilter, byte_shannon_entropy, row_passes_min_entropy, strict_utf8_bytes path emits no structured counters, so regressions in errors, cycles, or memory are invisible to scorecards.
- **Fix:** Add calibrated per-language quality gates measured on a labeled sample while keeping the filter deterministic. Emit per-call counters, timing, and error totals into the scorecard/history JSONL with bounded cardinality.
- **Metric target:** <= 5% false-reject on curated high-quality text and >= 99% pass on malformed UTF-8; 100% required JSON fields populated with <= 1% runtime overhead

### GAP-0310 (P2, original wave 5)

- **File:** `scripts/stream_parquet.py`
- **Weakness:** Quality filtering is a fixed threshold cascade with no measured false-positive/false-negative audit and no multilingual normalization. State or configuration for QualityFilter, byte_shannon_entropy, row_passes_min_entropy, strict_utf8_bytes is not serialized and replay-verified, preventing reproducible resume.
- **Fix:** Add calibrated per-language quality gates measured on a labeled sample while keeping the filter deterministic. Add a CRC-protected self-describing checkpoint section and replay identical inputs after reload.
- **Metric target:** <= 5% false-reject on curated high-quality text and >= 99% pass on malformed UTF-8; 100% bit-exact state roundtrip and 100% corrupt-CRC rejection

### GAP-0319 (P2, original wave 5)

- **File:** `scripts/stream_parquet.py`
- **Weakness:** Dedup combines rolling hashes, MinHash, and cross-page paragraph checks with no persisted index or documented mode tradeoff. The RollingDedup, CrossPageParagraphDedup, PageSelfSimilaritySkipper path emits no structured counters, so regressions in errors, cycles, or memory are invisible to scorecards.
- **Fix:** Persist dedup indexes with bounded memory, emit overlap statistics, and add a deterministic mode matrix. Emit per-call counters, timing, and error totals into the scorecard/history JSONL with bounded cardinality.
- **Metric target:** >= 95% duplicate recall and <= 1% unique-document loss at 10M documents; 100% required JSON fields populated with <= 1% runtime overhead

### GAP-0320 (P2, original wave 5)

- **File:** `scripts/stream_parquet.py`
- **Weakness:** Dedup combines rolling hashes, MinHash, and cross-page paragraph checks with no persisted index or documented mode tradeoff. State or configuration for RollingDedup, CrossPageParagraphDedup, PageSelfSimilaritySkipper is not serialized and replay-verified, preventing reproducible resume.
- **Fix:** Persist dedup indexes with bounded memory, emit overlap statistics, and add a deterministic mode matrix. Add a CRC-protected self-describing checkpoint section and replay identical inputs after reload.
- **Metric target:** >= 95% duplicate recall and <= 1% unique-document loss at 10M documents; 100% bit-exact state roundtrip and 100% corrupt-CRC rejection

## Required gates (run inside this worktree)

- `make clean && make -j4 all && make -j4 fast` (0 warnings, `-Werror`)
- `make -j4 test` (100% pass)
- `make -j4 san` (ASan + UBSan + LSan, 0 leaks, 0 UB)
- `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` (100% pass)
- `python3 scripts/wubu_gap_orchestrator.py --self-test`

Commit cleanly on your branch. Do not push. Do not rewrite history.
