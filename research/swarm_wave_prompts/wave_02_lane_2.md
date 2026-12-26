# WuBu Swarm Wave Lane wave_02_lane_2

Wave: `wave_02`  |  Lane: 2  |  Priority mix: {"P0": 10, "P1": 0, "P2": 0}

## File locks (exclusive, conflict-free)

You may ONLY modify these paths:

- `scripts/stream_parquet.py`

Do NOT edit `Makefile`, `src/wubu_main.c`, `include/wubu_model.h`, or
`scripts/wubu_regression_eval.sh` unless that exact path is listed above.
Shared integration files are reserved for the lane that owns them in this wave;
cross-lane edits are the #1 cause of merge conflicts and are forbidden here.

## Gaps assigned to this lane

### GAP-0351 (P0, original wave 1)

- **File:** `scripts/stream_parquet.py`
- **Weakness:** Shard discovery assumes stable HuggingFace URLs, and offsets are updated without cross-process locking or atomic compare-and-swap. Boundary coverage for discover_parquet_shards, MultiShardPageCursor, TransactionalCursor, sync_offsets is missing for empty, singleton, unaligned, non-multiple-width, and capacity-limit inputs.
- **Fix:** Add content-addressed shard manifests, atomic cursor locks, and recovery from partial page reads. Add explicit boundary cases and scalar fallbacks for each edge shape, returning deterministic error codes.
- **Metric target:** 0 corrupted resumes across 100 forced kills and <= 1 s resume latency; all 1,000 boundary and fuzz lengths handled with 0 memory faults and 100% pass

### GAP-0352 (P0, original wave 1)

- **File:** `scripts/stream_parquet.py`
- **Weakness:** Shard discovery assumes stable HuggingFace URLs, and offsets are updated without cross-process locking or atomic compare-and-swap. The discover_parquet_shards, MultiShardPageCursor, TransactionalCursor, sync_offsets path has no guard for empty rows, non-finite entropy, NaN lengths, or malformed Unicode, so bad records can enter the mix.
- **Fix:** Add content-addressed shard manifests, atomic cursor locks, and recovery from partial page reads. Add finite and range checks, strict UTF-8 rejection, and structured counter increments.
- **Metric target:** 0 corrupted resumes across 100 forced kills and <= 1 s resume latency; 0 malformed records admitted over 10,000 fuzz cases

### GAP-0361 (P0, original wave 1)

- **File:** `scripts/stream_parquet.py`
- **Weakness:** Synthetic math and text generators produce only deterministic templates with no dedup against the real corpus and no difficulty calibration. Boundary coverage for ProgrammaticMathGenerator, verify_math_expression, TemplateTextbookGenerator is missing for empty, singleton, unaligned, non-multiple-width, and capacity-limit inputs.
- **Fix:** Add verified answer generation, n-gram decontamination, and difficulty stratification. Add explicit boundary cases and scalar fallbacks for each edge shape, returning deterministic error codes.
- **Metric target:** 100% answer verification and <= 0.1% 13-gram overlap with held-out eval sets; all 1,000 boundary and fuzz lengths handled with 0 memory faults and 100% pass

### GAP-0362 (P0, original wave 1)

- **File:** `scripts/stream_parquet.py`
- **Weakness:** Synthetic math and text generators produce only deterministic templates with no dedup against the real corpus and no difficulty calibration. The ProgrammaticMathGenerator, verify_math_expression, TemplateTextbookGenerator path has no guard for empty rows, non-finite entropy, NaN lengths, or malformed Unicode, so bad records can enter the mix.
- **Fix:** Add verified answer generation, n-gram decontamination, and difficulty stratification. Add finite and range checks, strict UTF-8 rejection, and structured counter increments.
- **Metric target:** 100% answer verification and <= 0.1% 13-gram overlap with held-out eval sets; 0 malformed records admitted over 10,000 fuzz cases

### GAP-0303 (P0, original wave 2)

- **File:** `scripts/stream_parquet.py`
- **Weakness:** Quality filtering is a fixed threshold cascade with no measured false-positive/false-negative audit and no multilingual normalization. There is no independent differential or brute-force oracle for QualityFilter, byte_shannon_entropy, row_passes_min_entropy, strict_utf8_bytes, so silent drift from the reference math is undetected.
- **Fix:** Add calibrated per-language quality gates measured on a labeled sample while keeping the filter deterministic. Add finite-difference or brute-force reference tests for QualityFilter, byte_shannon_entropy, row_passes_min_entropy, strict_utf8_bytes over multiple seeds with tolerance assertions.
- **Metric target:** <= 5% false-reject on curated high-quality text and >= 99% pass on malformed UTF-8; max relative error <= 1e-4 for numeric paths and exact match 100% for discrete paths

### GAP-0304 (P0, original wave 2)

- **File:** `scripts/stream_parquet.py`
- **Weakness:** Quality filtering is a fixed threshold cascade with no measured false-positive/false-negative audit and no multilingual normalization. No deterministic malformed-input fuzz or regression fixture is wired into the gate for QualityFilter, byte_shannon_entropy, row_passes_min_entropy, strict_utf8_bytes.
- **Fix:** Add calibrated per-language quality gates measured on a labeled sample while keeping the filter deterministic. Add a deterministic fuzz corpus and fast regression fixture for QualityFilter, byte_shannon_entropy, row_passes_min_entropy, strict_utf8_bytes to scripts/wubu_regression_eval.sh.
- **Metric target:** <= 5% false-reject on curated high-quality text and >= 99% pass on malformed UTF-8; fuzz and regression gate 100% pass in <= 2 s per suite with 0 leaks or sanitizer findings

### GAP-0313 (P0, original wave 2)

- **File:** `scripts/stream_parquet.py`
- **Weakness:** Dedup combines rolling hashes, MinHash, and cross-page paragraph checks with no persisted index or documented mode tradeoff. There is no independent differential or brute-force oracle for RollingDedup, CrossPageParagraphDedup, PageSelfSimilaritySkipper, so silent drift from the reference math is undetected.
- **Fix:** Persist dedup indexes with bounded memory, emit overlap statistics, and add a deterministic mode matrix. Add finite-difference or brute-force reference tests for RollingDedup, CrossPageParagraphDedup, PageSelfSimilaritySkipper over multiple seeds with tolerance assertions.
- **Metric target:** >= 95% duplicate recall and <= 1% unique-document loss at 10M documents; max relative error <= 1e-4 for numeric paths and exact match 100% for discrete paths

### GAP-0314 (P0, original wave 2)

- **File:** `scripts/stream_parquet.py`
- **Weakness:** Dedup combines rolling hashes, MinHash, and cross-page paragraph checks with no persisted index or documented mode tradeoff. No deterministic malformed-input fuzz or regression fixture is wired into the gate for RollingDedup, CrossPageParagraphDedup, PageSelfSimilaritySkipper.
- **Fix:** Persist dedup indexes with bounded memory, emit overlap statistics, and add a deterministic mode matrix. Add a deterministic fuzz corpus and fast regression fixture for RollingDedup, CrossPageParagraphDedup, PageSelfSimilaritySkipper to scripts/wubu_regression_eval.sh.
- **Metric target:** >= 95% duplicate recall and <= 1% unique-document loss at 10M documents; fuzz and regression gate 100% pass in <= 2 s per suite with 0 leaks or sanitizer findings

### GAP-0323 (P0, original wave 2)

- **File:** `scripts/stream_parquet.py`
- **Weakness:** DoReMi weights update from aggregate loss without per-domain variance control or epoch-level replay floors. There is no independent differential or brute-force oracle for doremi_update_weights, apply_curriculum_stage, loss_feedback_interleave_weights, so silent drift from the reference math is undetected.
- **Fix:** Add variance-normalized domain gains, explicit replay floors, and checkpointed mix state. Add finite-difference or brute-force reference tests for doremi_update_weights, apply_curriculum_stage, loss_feedback_interleave_weights over multiple seeds with tolerance assertions.
- **Metric target:** validation BPC gap across domains <= 0.1 with 0 starvation over 50 updates; max relative error <= 1e-4 for numeric paths and exact match 100% for discrete paths

### GAP-0324 (P0, original wave 2)

- **File:** `scripts/stream_parquet.py`
- **Weakness:** DoReMi weights update from aggregate loss without per-domain variance control or epoch-level replay floors. No deterministic malformed-input fuzz or regression fixture is wired into the gate for doremi_update_weights, apply_curriculum_stage, loss_feedback_interleave_weights.
- **Fix:** Add variance-normalized domain gains, explicit replay floors, and checkpointed mix state. Add a deterministic fuzz corpus and fast regression fixture for doremi_update_weights, apply_curriculum_stage, loss_feedback_interleave_weights to scripts/wubu_regression_eval.sh.
- **Metric target:** validation BPC gap across domains <= 0.1 with 0 starvation over 50 updates; fuzz and regression gate 100% pass in <= 2 s per suite with 0 leaks or sanitizer findings

## Required gates (run inside this worktree)

- `make clean && make -j4 all && make -j4 fast` (0 warnings, `-Werror`)
- `make -j4 test` (100% pass)
- `make -j4 san` (ASan + UBSan + LSan, 0 leaks, 0 UB)
- `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` (100% pass)
- `python3 scripts/wubu_gap_orchestrator.py --self-test`

Commit cleanly on your branch. Do not push. Do not rewrite history.
