# WuBu Swarm Wave Lane wave_19_lane_4

Wave: `wave_19`  |  Lane: 4  |  Priority mix: {"P0": 0, "P1": 0, "P2": 10}

## File locks (exclusive, conflict-free)

You may ONLY modify these paths:

- `scripts/stream_parquet.py`

Do NOT edit `Makefile`, `src/wubu_main.c`, `include/wubu_model.h`, or
`scripts/wubu_regression_eval.sh` unless that exact path is listed above.
Shared integration files are reserved for the lane that owns them in this wave;
cross-lane edits are the #1 cause of merge conflicts and are forbidden here.

## Gaps assigned to this lane

### GAP-0329 (P2, original wave 5)

- **File:** `scripts/stream_parquet.py`
- **Weakness:** DoReMi weights update from aggregate loss without per-domain variance control or epoch-level replay floors. The doremi_update_weights, apply_curriculum_stage, loss_feedback_interleave_weights path emits no structured counters, so regressions in errors, cycles, or memory are invisible to scorecards.
- **Fix:** Add variance-normalized domain gains, explicit replay floors, and checkpointed mix state. Emit per-call counters, timing, and error totals into the scorecard/history JSONL with bounded cardinality.
- **Metric target:** validation BPC gap across domains <= 0.1 with 0 starvation over 50 updates; 100% required JSON fields populated with <= 1% runtime overhead

### GAP-0330 (P2, original wave 5)

- **File:** `scripts/stream_parquet.py`
- **Weakness:** DoReMi weights update from aggregate loss without per-domain variance control or epoch-level replay floors. State or configuration for doremi_update_weights, apply_curriculum_stage, loss_feedback_interleave_weights is not serialized and replay-verified, preventing reproducible resume.
- **Fix:** Add variance-normalized domain gains, explicit replay floors, and checkpointed mix state. Add a CRC-protected self-describing checkpoint section and replay identical inputs after reload.
- **Metric target:** validation BPC gap across domains <= 0.1 with 0 starvation over 50 updates; 100% bit-exact state roundtrip and 100% corrupt-CRC rejection

### GAP-0339 (P2, original wave 5)

- **File:** `scripts/stream_parquet.py`
- **Weakness:** Multiple replay buffers use incompatible sampling semantics and have no contamination checks or size accounting. The ReplayBuffer, ByteReservoirReplayBuffer, LossStratifiedReplay, AnchoredReplayBuffer path emits no structured counters, so regressions in errors, cycles, or memory are invisible to scorecards.
- **Fix:** Unify replay selection behind one scheduler with capacity accounting, age decay, and contamination gating. Emit per-call counters, timing, and error totals into the scorecard/history JSONL with bounded cardinality.
- **Metric target:** replay hit rate >= 90% on protected domains and <= 5% stale-sample rate; 100% required JSON fields populated with <= 1% runtime overhead

### GAP-0340 (P2, original wave 5)

- **File:** `scripts/stream_parquet.py`
- **Weakness:** Multiple replay buffers use incompatible sampling semantics and have no contamination checks or size accounting. State or configuration for ReplayBuffer, ByteReservoirReplayBuffer, LossStratifiedReplay, AnchoredReplayBuffer is not serialized and replay-verified, preventing reproducible resume.
- **Fix:** Unify replay selection behind one scheduler with capacity accounting, age decay, and contamination gating. Add a CRC-protected self-describing checkpoint section and replay identical inputs after reload.
- **Metric target:** replay hit rate >= 90% on protected domains and <= 5% stale-sample rate; 100% bit-exact state roundtrip and 100% corrupt-CRC rejection

### GAP-0349 (P2, original wave 5)

- **File:** `scripts/stream_parquet.py`
- **Weakness:** Weighted streaming lacks deterministic per-shard offsets across restarts and has no per-shard loss accounting beyond totals. The stream_weighted_sources, DeficitRoundRobinScheduler, MultiConfigBlender, SeededWindowOffsetShuffler path emits no structured counters, so regressions in errors, cycles, or memory are invisible to scorecards.
- **Fix:** Add transactional shard cursors with deterministic shuffle seeds and per-shard yield and loss counters. Emit per-call counters, timing, and error totals into the scorecard/history JSONL with bounded cardinality.
- **Metric target:** 100% reproducible byte stream across 10 restarts and 0 duplicate rows within a cycle; 100% required JSON fields populated with <= 1% runtime overhead

### GAP-0350 (P2, original wave 5)

- **File:** `scripts/stream_parquet.py`
- **Weakness:** Weighted streaming lacks deterministic per-shard offsets across restarts and has no per-shard loss accounting beyond totals. State or configuration for stream_weighted_sources, DeficitRoundRobinScheduler, MultiConfigBlender, SeededWindowOffsetShuffler is not serialized and replay-verified, preventing reproducible resume.
- **Fix:** Add transactional shard cursors with deterministic shuffle seeds and per-shard yield and loss counters. Add a CRC-protected self-describing checkpoint section and replay identical inputs after reload.
- **Metric target:** 100% reproducible byte stream across 10 restarts and 0 duplicate rows within a cycle; 100% bit-exact state roundtrip and 100% corrupt-CRC rejection

### GAP-0359 (P2, original wave 5)

- **File:** `scripts/stream_parquet.py`
- **Weakness:** Shard discovery assumes stable HuggingFace URLs, and offsets are updated without cross-process locking or atomic compare-and-swap. The discover_parquet_shards, MultiShardPageCursor, TransactionalCursor, sync_offsets path emits no structured counters, so regressions in errors, cycles, or memory are invisible to scorecards.
- **Fix:** Add content-addressed shard manifests, atomic cursor locks, and recovery from partial page reads. Emit per-call counters, timing, and error totals into the scorecard/history JSONL with bounded cardinality.
- **Metric target:** 0 corrupted resumes across 100 forced kills and <= 1 s resume latency; 100% required JSON fields populated with <= 1% runtime overhead

### GAP-0360 (P2, original wave 5)

- **File:** `scripts/stream_parquet.py`
- **Weakness:** Shard discovery assumes stable HuggingFace URLs, and offsets are updated without cross-process locking or atomic compare-and-swap. State or configuration for discover_parquet_shards, MultiShardPageCursor, TransactionalCursor, sync_offsets is not serialized and replay-verified, preventing reproducible resume.
- **Fix:** Add content-addressed shard manifests, atomic cursor locks, and recovery from partial page reads. Add a CRC-protected self-describing checkpoint section and replay identical inputs after reload.
- **Metric target:** 0 corrupted resumes across 100 forced kills and <= 1 s resume latency; 100% bit-exact state roundtrip and 100% corrupt-CRC rejection

### GAP-0369 (P2, original wave 5)

- **File:** `scripts/stream_parquet.py`
- **Weakness:** Synthetic math and text generators produce only deterministic templates with no dedup against the real corpus and no difficulty calibration. The ProgrammaticMathGenerator, verify_math_expression, TemplateTextbookGenerator path emits no structured counters, so regressions in errors, cycles, or memory are invisible to scorecards.
- **Fix:** Add verified answer generation, n-gram decontamination, and difficulty stratification. Emit per-call counters, timing, and error totals into the scorecard/history JSONL with bounded cardinality.
- **Metric target:** 100% answer verification and <= 0.1% 13-gram overlap with held-out eval sets; 100% required JSON fields populated with <= 1% runtime overhead

### GAP-0370 (P2, original wave 5)

- **File:** `scripts/stream_parquet.py`
- **Weakness:** Synthetic math and text generators produce only deterministic templates with no dedup against the real corpus and no difficulty calibration. State or configuration for ProgrammaticMathGenerator, verify_math_expression, TemplateTextbookGenerator is not serialized and replay-verified, preventing reproducible resume.
- **Fix:** Add verified answer generation, n-gram decontamination, and difficulty stratification. Add a CRC-protected self-describing checkpoint section and replay identical inputs after reload.
- **Metric target:** 100% answer verification and <= 0.1% 13-gram overlap with held-out eval sets; 100% bit-exact state roundtrip and 100% corrupt-CRC rejection

## Required gates (run inside this worktree)

- `make clean && make -j4 all && make -j4 fast` (0 warnings, `-Werror`)
- `make -j4 test` (100% pass)
- `make -j4 san` (ASan + UBSan + LSan, 0 leaks, 0 UB)
- `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` (100% pass)
- `python3 scripts/wubu_gap_orchestrator.py --self-test`

Commit cleanly on your branch. Do not push. Do not rewrite history.
