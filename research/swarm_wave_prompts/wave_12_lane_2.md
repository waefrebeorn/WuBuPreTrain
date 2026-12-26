# WuBu Swarm Wave Lane wave_12_lane_2

Wave: `wave_12`  |  Lane: 2  |  Priority mix: {"P0": 0, "P1": 10, "P2": 0}

## File locks (exclusive, conflict-free)

You may ONLY modify these paths:

- `scripts/stream_parquet.py`

Do NOT edit `Makefile`, `src/wubu_main.c`, `include/wubu_model.h`, or
`scripts/wubu_regression_eval.sh` unless that exact path is listed above.
Shared integration files are reserved for the lane that owns them in this wave;
cross-lane edits are the #1 cause of merge conflicts and are forbidden here.

## Gaps assigned to this lane

### GAP-0315 (P1, original wave 3)

- **File:** `scripts/stream_parquet.py`
- **Weakness:** Dedup combines rolling hashes, MinHash, and cross-page paragraph checks with no persisted index or documented mode tradeoff. The RollingDedup, CrossPageParagraphDedup, PageSelfSimilaritySkipper path runs single-threaded per-row Python loops with no batch reader or measured scaling curve.
- **Fix:** Persist dedup indexes with bounded memory, emit overlap statistics, and add a deterministic mode matrix. Add batched prefetch and parallel decode with deterministic merge order.
- **Metric target:** >= 95% duplicate recall and <= 1% unique-document loss at 10M documents; >= 2x rows/s with a byte-identical output stream

### GAP-0316 (P1, original wave 3)

- **File:** `scripts/stream_parquet.py`
- **Weakness:** Dedup combines rolling hashes, MinHash, and cross-page paragraph checks with no persisted index or documented mode tradeoff. The RollingDedup, CrossPageParagraphDedup, PageSelfSimilaritySkipper path reallocates per-row byte buffers and keeps large Python structures resident instead of bounded streaming buffers.
- **Fix:** Persist dedup indexes with bounded memory, emit overlap statistics, and add a deterministic mode matrix. Reuse bounded byte buffers, stream rows, and cap queue and replay memory.
- **Metric target:** >= 95% duplicate recall and <= 1% unique-document loss at 10M documents; <= 256 MiB RSS at a 1M-row stream and >= 1.5x cache efficiency

### GAP-0325 (P1, original wave 3)

- **File:** `scripts/stream_parquet.py`
- **Weakness:** DoReMi weights update from aggregate loss without per-domain variance control or epoch-level replay floors. The doremi_update_weights, apply_curriculum_stage, loss_feedback_interleave_weights path runs single-threaded per-row Python loops with no batch reader or measured scaling curve.
- **Fix:** Add variance-normalized domain gains, explicit replay floors, and checkpointed mix state. Add batched prefetch and parallel decode with deterministic merge order.
- **Metric target:** validation BPC gap across domains <= 0.1 with 0 starvation over 50 updates; >= 2x rows/s with a byte-identical output stream

### GAP-0326 (P1, original wave 3)

- **File:** `scripts/stream_parquet.py`
- **Weakness:** DoReMi weights update from aggregate loss without per-domain variance control or epoch-level replay floors. The doremi_update_weights, apply_curriculum_stage, loss_feedback_interleave_weights path reallocates per-row byte buffers and keeps large Python structures resident instead of bounded streaming buffers.
- **Fix:** Add variance-normalized domain gains, explicit replay floors, and checkpointed mix state. Reuse bounded byte buffers, stream rows, and cap queue and replay memory.
- **Metric target:** validation BPC gap across domains <= 0.1 with 0 starvation over 50 updates; <= 256 MiB RSS at a 1M-row stream and >= 1.5x cache efficiency

### GAP-0335 (P1, original wave 3)

- **File:** `scripts/stream_parquet.py`
- **Weakness:** Multiple replay buffers use incompatible sampling semantics and have no contamination checks or size accounting. The ReplayBuffer, ByteReservoirReplayBuffer, LossStratifiedReplay, AnchoredReplayBuffer path runs single-threaded per-row Python loops with no batch reader or measured scaling curve.
- **Fix:** Unify replay selection behind one scheduler with capacity accounting, age decay, and contamination gating. Add batched prefetch and parallel decode with deterministic merge order.
- **Metric target:** replay hit rate >= 90% on protected domains and <= 5% stale-sample rate; >= 2x rows/s with a byte-identical output stream

### GAP-0336 (P1, original wave 3)

- **File:** `scripts/stream_parquet.py`
- **Weakness:** Multiple replay buffers use incompatible sampling semantics and have no contamination checks or size accounting. The ReplayBuffer, ByteReservoirReplayBuffer, LossStratifiedReplay, AnchoredReplayBuffer path reallocates per-row byte buffers and keeps large Python structures resident instead of bounded streaming buffers.
- **Fix:** Unify replay selection behind one scheduler with capacity accounting, age decay, and contamination gating. Reuse bounded byte buffers, stream rows, and cap queue and replay memory.
- **Metric target:** replay hit rate >= 90% on protected domains and <= 5% stale-sample rate; <= 256 MiB RSS at a 1M-row stream and >= 1.5x cache efficiency

### GAP-0345 (P1, original wave 3)

- **File:** `scripts/stream_parquet.py`
- **Weakness:** Weighted streaming lacks deterministic per-shard offsets across restarts and has no per-shard loss accounting beyond totals. The stream_weighted_sources, DeficitRoundRobinScheduler, MultiConfigBlender, SeededWindowOffsetShuffler path runs single-threaded per-row Python loops with no batch reader or measured scaling curve.
- **Fix:** Add transactional shard cursors with deterministic shuffle seeds and per-shard yield and loss counters. Add batched prefetch and parallel decode with deterministic merge order.
- **Metric target:** 100% reproducible byte stream across 10 restarts and 0 duplicate rows within a cycle; >= 2x rows/s with a byte-identical output stream

### GAP-0346 (P1, original wave 3)

- **File:** `scripts/stream_parquet.py`
- **Weakness:** Weighted streaming lacks deterministic per-shard offsets across restarts and has no per-shard loss accounting beyond totals. The stream_weighted_sources, DeficitRoundRobinScheduler, MultiConfigBlender, SeededWindowOffsetShuffler path reallocates per-row byte buffers and keeps large Python structures resident instead of bounded streaming buffers.
- **Fix:** Add transactional shard cursors with deterministic shuffle seeds and per-shard yield and loss counters. Reuse bounded byte buffers, stream rows, and cap queue and replay memory.
- **Metric target:** 100% reproducible byte stream across 10 restarts and 0 duplicate rows within a cycle; <= 256 MiB RSS at a 1M-row stream and >= 1.5x cache efficiency

### GAP-0355 (P1, original wave 3)

- **File:** `scripts/stream_parquet.py`
- **Weakness:** Shard discovery assumes stable HuggingFace URLs, and offsets are updated without cross-process locking or atomic compare-and-swap. The discover_parquet_shards, MultiShardPageCursor, TransactionalCursor, sync_offsets path runs single-threaded per-row Python loops with no batch reader or measured scaling curve.
- **Fix:** Add content-addressed shard manifests, atomic cursor locks, and recovery from partial page reads. Add batched prefetch and parallel decode with deterministic merge order.
- **Metric target:** 0 corrupted resumes across 100 forced kills and <= 1 s resume latency; >= 2x rows/s with a byte-identical output stream

### GAP-0356 (P1, original wave 3)

- **File:** `scripts/stream_parquet.py`
- **Weakness:** Shard discovery assumes stable HuggingFace URLs, and offsets are updated without cross-process locking or atomic compare-and-swap. The discover_parquet_shards, MultiShardPageCursor, TransactionalCursor, sync_offsets path reallocates per-row byte buffers and keeps large Python structures resident instead of bounded streaming buffers.
- **Fix:** Add content-addressed shard manifests, atomic cursor locks, and recovery from partial page reads. Reuse bounded byte buffers, stream rows, and cap queue and replay memory.
- **Metric target:** 0 corrupted resumes across 100 forced kills and <= 1 s resume latency; <= 256 MiB RSS at a 1M-row stream and >= 1.5x cache efficiency

## Required gates (run inside this worktree)

- `make clean && make -j4 all && make -j4 fast` (0 warnings, `-Werror`)
- `make -j4 test` (100% pass)
- `make -j4 san` (ASan + UBSan + LSan, 0 leaks, 0 UB)
- `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` (100% pass)
- `python3 scripts/wubu_gap_orchestrator.py --self-test`

Commit cleanly on your branch. Do not push. Do not rewrite history.
