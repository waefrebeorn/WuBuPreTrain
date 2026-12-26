# WuBu Swarm Wave Lane wave_01_lane_2

Wave: `wave_01`  |  Lane: 2  |  Priority mix: {"P0": 10, "P1": 0, "P2": 0}

## File locks (exclusive, conflict-free)

You may ONLY modify these paths:

- `scripts/stream_parquet.py`

Do NOT edit `Makefile`, `src/wubu_main.c`, `include/wubu_model.h`, or
`scripts/wubu_regression_eval.sh` unless that exact path is listed above.
Shared integration files are reserved for the lane that owns them in this wave;
cross-lane edits are the #1 cause of merge conflicts and are forbidden here.

## Gaps assigned to this lane

### GAP-0301 (P0, original wave 1)

- **File:** `scripts/stream_parquet.py`
- **Weakness:** Quality filtering is a fixed threshold cascade with no measured false-positive/false-negative audit and no multilingual normalization. Boundary coverage for QualityFilter, byte_shannon_entropy, row_passes_min_entropy, strict_utf8_bytes is missing for empty, singleton, unaligned, non-multiple-width, and capacity-limit inputs.
- **Fix:** Add calibrated per-language quality gates measured on a labeled sample while keeping the filter deterministic. Add explicit boundary cases and scalar fallbacks for each edge shape, returning deterministic error codes.
- **Metric target:** <= 5% false-reject on curated high-quality text and >= 99% pass on malformed UTF-8; all 1,000 boundary and fuzz lengths handled with 0 memory faults and 100% pass

### GAP-0302 (P0, original wave 1)

- **File:** `scripts/stream_parquet.py`
- **Weakness:** Quality filtering is a fixed threshold cascade with no measured false-positive/false-negative audit and no multilingual normalization. The QualityFilter, byte_shannon_entropy, row_passes_min_entropy, strict_utf8_bytes path has no guard for empty rows, non-finite entropy, NaN lengths, or malformed Unicode, so bad records can enter the mix.
- **Fix:** Add calibrated per-language quality gates measured on a labeled sample while keeping the filter deterministic. Add finite and range checks, strict UTF-8 rejection, and structured counter increments.
- **Metric target:** <= 5% false-reject on curated high-quality text and >= 99% pass on malformed UTF-8; 0 malformed records admitted over 10,000 fuzz cases

### GAP-0311 (P0, original wave 1)

- **File:** `scripts/stream_parquet.py`
- **Weakness:** Dedup combines rolling hashes, MinHash, and cross-page paragraph checks with no persisted index or documented mode tradeoff. Boundary coverage for RollingDedup, CrossPageParagraphDedup, PageSelfSimilaritySkipper is missing for empty, singleton, unaligned, non-multiple-width, and capacity-limit inputs.
- **Fix:** Persist dedup indexes with bounded memory, emit overlap statistics, and add a deterministic mode matrix. Add explicit boundary cases and scalar fallbacks for each edge shape, returning deterministic error codes.
- **Metric target:** >= 95% duplicate recall and <= 1% unique-document loss at 10M documents; all 1,000 boundary and fuzz lengths handled with 0 memory faults and 100% pass

### GAP-0312 (P0, original wave 1)

- **File:** `scripts/stream_parquet.py`
- **Weakness:** Dedup combines rolling hashes, MinHash, and cross-page paragraph checks with no persisted index or documented mode tradeoff. The RollingDedup, CrossPageParagraphDedup, PageSelfSimilaritySkipper path has no guard for empty rows, non-finite entropy, NaN lengths, or malformed Unicode, so bad records can enter the mix.
- **Fix:** Persist dedup indexes with bounded memory, emit overlap statistics, and add a deterministic mode matrix. Add finite and range checks, strict UTF-8 rejection, and structured counter increments.
- **Metric target:** >= 95% duplicate recall and <= 1% unique-document loss at 10M documents; 0 malformed records admitted over 10,000 fuzz cases

### GAP-0321 (P0, original wave 1)

- **File:** `scripts/stream_parquet.py`
- **Weakness:** DoReMi weights update from aggregate loss without per-domain variance control or epoch-level replay floors. Boundary coverage for doremi_update_weights, apply_curriculum_stage, loss_feedback_interleave_weights is missing for empty, singleton, unaligned, non-multiple-width, and capacity-limit inputs.
- **Fix:** Add variance-normalized domain gains, explicit replay floors, and checkpointed mix state. Add explicit boundary cases and scalar fallbacks for each edge shape, returning deterministic error codes.
- **Metric target:** validation BPC gap across domains <= 0.1 with 0 starvation over 50 updates; all 1,000 boundary and fuzz lengths handled with 0 memory faults and 100% pass

### GAP-0322 (P0, original wave 1)

- **File:** `scripts/stream_parquet.py`
- **Weakness:** DoReMi weights update from aggregate loss without per-domain variance control or epoch-level replay floors. The doremi_update_weights, apply_curriculum_stage, loss_feedback_interleave_weights path has no guard for empty rows, non-finite entropy, NaN lengths, or malformed Unicode, so bad records can enter the mix.
- **Fix:** Add variance-normalized domain gains, explicit replay floors, and checkpointed mix state. Add finite and range checks, strict UTF-8 rejection, and structured counter increments.
- **Metric target:** validation BPC gap across domains <= 0.1 with 0 starvation over 50 updates; 0 malformed records admitted over 10,000 fuzz cases

### GAP-0331 (P0, original wave 1)

- **File:** `scripts/stream_parquet.py`
- **Weakness:** Multiple replay buffers use incompatible sampling semantics and have no contamination checks or size accounting. Boundary coverage for ReplayBuffer, ByteReservoirReplayBuffer, LossStratifiedReplay, AnchoredReplayBuffer is missing for empty, singleton, unaligned, non-multiple-width, and capacity-limit inputs.
- **Fix:** Unify replay selection behind one scheduler with capacity accounting, age decay, and contamination gating. Add explicit boundary cases and scalar fallbacks for each edge shape, returning deterministic error codes.
- **Metric target:** replay hit rate >= 90% on protected domains and <= 5% stale-sample rate; all 1,000 boundary and fuzz lengths handled with 0 memory faults and 100% pass

### GAP-0332 (P0, original wave 1)

- **File:** `scripts/stream_parquet.py`
- **Weakness:** Multiple replay buffers use incompatible sampling semantics and have no contamination checks or size accounting. The ReplayBuffer, ByteReservoirReplayBuffer, LossStratifiedReplay, AnchoredReplayBuffer path has no guard for empty rows, non-finite entropy, NaN lengths, or malformed Unicode, so bad records can enter the mix.
- **Fix:** Unify replay selection behind one scheduler with capacity accounting, age decay, and contamination gating. Add finite and range checks, strict UTF-8 rejection, and structured counter increments.
- **Metric target:** replay hit rate >= 90% on protected domains and <= 5% stale-sample rate; 0 malformed records admitted over 10,000 fuzz cases

### GAP-0341 (P0, original wave 1)

- **File:** `scripts/stream_parquet.py`
- **Weakness:** Weighted streaming lacks deterministic per-shard offsets across restarts and has no per-shard loss accounting beyond totals. Boundary coverage for stream_weighted_sources, DeficitRoundRobinScheduler, MultiConfigBlender, SeededWindowOffsetShuffler is missing for empty, singleton, unaligned, non-multiple-width, and capacity-limit inputs.
- **Fix:** Add transactional shard cursors with deterministic shuffle seeds and per-shard yield and loss counters. Add explicit boundary cases and scalar fallbacks for each edge shape, returning deterministic error codes.
- **Metric target:** 100% reproducible byte stream across 10 restarts and 0 duplicate rows within a cycle; all 1,000 boundary and fuzz lengths handled with 0 memory faults and 100% pass

### GAP-0342 (P0, original wave 1)

- **File:** `scripts/stream_parquet.py`
- **Weakness:** Weighted streaming lacks deterministic per-shard offsets across restarts and has no per-shard loss accounting beyond totals. The stream_weighted_sources, DeficitRoundRobinScheduler, MultiConfigBlender, SeededWindowOffsetShuffler path has no guard for empty rows, non-finite entropy, NaN lengths, or malformed Unicode, so bad records can enter the mix.
- **Fix:** Add transactional shard cursors with deterministic shuffle seeds and per-shard yield and loss counters. Add finite and range checks, strict UTF-8 rejection, and structured counter increments.
- **Metric target:** 100% reproducible byte stream across 10 restarts and 0 duplicate rows within a cycle; 0 malformed records admitted over 10,000 fuzz cases

## Required gates (run inside this worktree)

- `make clean && make -j4 all && make -j4 fast` (0 warnings, `-Werror`)
- `make -j4 test` (100% pass)
- `make -j4 san` (ASan + UBSan + LSan, 0 leaks, 0 UB)
- `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` (100% pass)
- `python3 scripts/wubu_gap_orchestrator.py --self-test`

Commit cleanly on your branch. Do not push. Do not rewrite history.
