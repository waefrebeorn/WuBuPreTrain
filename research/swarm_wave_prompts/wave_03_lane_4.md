# WuBu Swarm Wave Lane wave_03_lane_4

Wave: `wave_03`  |  Lane: 4  |  Priority mix: {"P0": 8, "P1": 2, "P2": 0}

## File locks (exclusive, conflict-free)

You may ONLY modify these paths:

- `scripts/stream_parquet.py`

Do NOT edit `Makefile`, `src/wubu_main.c`, `include/wubu_model.h`, or
`scripts/wubu_regression_eval.sh` unless that exact path is listed above.
Shared integration files are reserved for the lane that owns them in this wave;
cross-lane edits are the #1 cause of merge conflicts and are forbidden here.

## Gaps assigned to this lane

### GAP-0333 (P0, original wave 2)

- **File:** `scripts/stream_parquet.py`
- **Weakness:** Multiple replay buffers use incompatible sampling semantics and have no contamination checks or size accounting. There is no independent differential or brute-force oracle for ReplayBuffer, ByteReservoirReplayBuffer, LossStratifiedReplay, AnchoredReplayBuffer, so silent drift from the reference math is undetected.
- **Fix:** Unify replay selection behind one scheduler with capacity accounting, age decay, and contamination gating. Add finite-difference or brute-force reference tests for ReplayBuffer, ByteReservoirReplayBuffer, LossStratifiedReplay, AnchoredReplayBuffer over multiple seeds with tolerance assertions.
- **Metric target:** replay hit rate >= 90% on protected domains and <= 5% stale-sample rate; max relative error <= 1e-4 for numeric paths and exact match 100% for discrete paths

### GAP-0334 (P0, original wave 2)

- **File:** `scripts/stream_parquet.py`
- **Weakness:** Multiple replay buffers use incompatible sampling semantics and have no contamination checks or size accounting. No deterministic malformed-input fuzz or regression fixture is wired into the gate for ReplayBuffer, ByteReservoirReplayBuffer, LossStratifiedReplay, AnchoredReplayBuffer.
- **Fix:** Unify replay selection behind one scheduler with capacity accounting, age decay, and contamination gating. Add a deterministic fuzz corpus and fast regression fixture for ReplayBuffer, ByteReservoirReplayBuffer, LossStratifiedReplay, AnchoredReplayBuffer to scripts/wubu_regression_eval.sh.
- **Metric target:** replay hit rate >= 90% on protected domains and <= 5% stale-sample rate; fuzz and regression gate 100% pass in <= 2 s per suite with 0 leaks or sanitizer findings

### GAP-0343 (P0, original wave 2)

- **File:** `scripts/stream_parquet.py`
- **Weakness:** Weighted streaming lacks deterministic per-shard offsets across restarts and has no per-shard loss accounting beyond totals. There is no independent differential or brute-force oracle for stream_weighted_sources, DeficitRoundRobinScheduler, MultiConfigBlender, SeededWindowOffsetShuffler, so silent drift from the reference math is undetected.
- **Fix:** Add transactional shard cursors with deterministic shuffle seeds and per-shard yield and loss counters. Add finite-difference or brute-force reference tests for stream_weighted_sources, DeficitRoundRobinScheduler, MultiConfigBlender, SeededWindowOffsetShuffler over multiple seeds with tolerance assertions.
- **Metric target:** 100% reproducible byte stream across 10 restarts and 0 duplicate rows within a cycle; max relative error <= 1e-4 for numeric paths and exact match 100% for discrete paths

### GAP-0344 (P0, original wave 2)

- **File:** `scripts/stream_parquet.py`
- **Weakness:** Weighted streaming lacks deterministic per-shard offsets across restarts and has no per-shard loss accounting beyond totals. No deterministic malformed-input fuzz or regression fixture is wired into the gate for stream_weighted_sources, DeficitRoundRobinScheduler, MultiConfigBlender, SeededWindowOffsetShuffler.
- **Fix:** Add transactional shard cursors with deterministic shuffle seeds and per-shard yield and loss counters. Add a deterministic fuzz corpus and fast regression fixture for stream_weighted_sources, DeficitRoundRobinScheduler, MultiConfigBlender, SeededWindowOffsetShuffler to scripts/wubu_regression_eval.sh.
- **Metric target:** 100% reproducible byte stream across 10 restarts and 0 duplicate rows within a cycle; fuzz and regression gate 100% pass in <= 2 s per suite with 0 leaks or sanitizer findings

### GAP-0353 (P0, original wave 2)

- **File:** `scripts/stream_parquet.py`
- **Weakness:** Shard discovery assumes stable HuggingFace URLs, and offsets are updated without cross-process locking or atomic compare-and-swap. There is no independent differential or brute-force oracle for discover_parquet_shards, MultiShardPageCursor, TransactionalCursor, sync_offsets, so silent drift from the reference math is undetected.
- **Fix:** Add content-addressed shard manifests, atomic cursor locks, and recovery from partial page reads. Add finite-difference or brute-force reference tests for discover_parquet_shards, MultiShardPageCursor, TransactionalCursor, sync_offsets over multiple seeds with tolerance assertions.
- **Metric target:** 0 corrupted resumes across 100 forced kills and <= 1 s resume latency; max relative error <= 1e-4 for numeric paths and exact match 100% for discrete paths

### GAP-0354 (P0, original wave 2)

- **File:** `scripts/stream_parquet.py`
- **Weakness:** Shard discovery assumes stable HuggingFace URLs, and offsets are updated without cross-process locking or atomic compare-and-swap. No deterministic malformed-input fuzz or regression fixture is wired into the gate for discover_parquet_shards, MultiShardPageCursor, TransactionalCursor, sync_offsets.
- **Fix:** Add content-addressed shard manifests, atomic cursor locks, and recovery from partial page reads. Add a deterministic fuzz corpus and fast regression fixture for discover_parquet_shards, MultiShardPageCursor, TransactionalCursor, sync_offsets to scripts/wubu_regression_eval.sh.
- **Metric target:** 0 corrupted resumes across 100 forced kills and <= 1 s resume latency; fuzz and regression gate 100% pass in <= 2 s per suite with 0 leaks or sanitizer findings

### GAP-0363 (P0, original wave 2)

- **File:** `scripts/stream_parquet.py`
- **Weakness:** Synthetic math and text generators produce only deterministic templates with no dedup against the real corpus and no difficulty calibration. There is no independent differential or brute-force oracle for ProgrammaticMathGenerator, verify_math_expression, TemplateTextbookGenerator, so silent drift from the reference math is undetected.
- **Fix:** Add verified answer generation, n-gram decontamination, and difficulty stratification. Add finite-difference or brute-force reference tests for ProgrammaticMathGenerator, verify_math_expression, TemplateTextbookGenerator over multiple seeds with tolerance assertions.
- **Metric target:** 100% answer verification and <= 0.1% 13-gram overlap with held-out eval sets; max relative error <= 1e-4 for numeric paths and exact match 100% for discrete paths

### GAP-0364 (P0, original wave 2)

- **File:** `scripts/stream_parquet.py`
- **Weakness:** Synthetic math and text generators produce only deterministic templates with no dedup against the real corpus and no difficulty calibration. No deterministic malformed-input fuzz or regression fixture is wired into the gate for ProgrammaticMathGenerator, verify_math_expression, TemplateTextbookGenerator.
- **Fix:** Add verified answer generation, n-gram decontamination, and difficulty stratification. Add a deterministic fuzz corpus and fast regression fixture for ProgrammaticMathGenerator, verify_math_expression, TemplateTextbookGenerator to scripts/wubu_regression_eval.sh.
- **Metric target:** 100% answer verification and <= 0.1% 13-gram overlap with held-out eval sets; fuzz and regression gate 100% pass in <= 2 s per suite with 0 leaks or sanitizer findings

### GAP-0305 (P1, original wave 3)

- **File:** `scripts/stream_parquet.py`
- **Weakness:** Quality filtering is a fixed threshold cascade with no measured false-positive/false-negative audit and no multilingual normalization. The QualityFilter, byte_shannon_entropy, row_passes_min_entropy, strict_utf8_bytes path runs single-threaded per-row Python loops with no batch reader or measured scaling curve.
- **Fix:** Add calibrated per-language quality gates measured on a labeled sample while keeping the filter deterministic. Add batched prefetch and parallel decode with deterministic merge order.
- **Metric target:** <= 5% false-reject on curated high-quality text and >= 99% pass on malformed UTF-8; >= 2x rows/s with a byte-identical output stream

### GAP-0306 (P1, original wave 3)

- **File:** `scripts/stream_parquet.py`
- **Weakness:** Quality filtering is a fixed threshold cascade with no measured false-positive/false-negative audit and no multilingual normalization. The QualityFilter, byte_shannon_entropy, row_passes_min_entropy, strict_utf8_bytes path reallocates per-row byte buffers and keeps large Python structures resident instead of bounded streaming buffers.
- **Fix:** Add calibrated per-language quality gates measured on a labeled sample while keeping the filter deterministic. Reuse bounded byte buffers, stream rows, and cap queue and replay memory.
- **Metric target:** <= 5% false-reject on curated high-quality text and >= 99% pass on malformed UTF-8; <= 256 MiB RSS at a 1M-row stream and >= 1.5x cache efficiency

## Required gates (run inside this worktree)

- `make clean && make -j4 all && make -j4 fast` (0 warnings, `-Werror`)
- `make -j4 test` (100% pass)
- `make -j4 san` (ASan + UBSan + LSan, 0 leaks, 0 UB)
- `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` (100% pass)
- `python3 scripts/wubu_gap_orchestrator.py --self-test`

Commit cleanly on your branch. Do not push. Do not rewrite history.
