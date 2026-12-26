# WuBu Swarm Wave Lane wave_17_lane_4

Wave: `wave_17`  |  Lane: 4  |  Priority mix: {"P0": 0, "P1": 6, "P2": 4}

## File locks (exclusive, conflict-free)

You may ONLY modify these paths:

- `src/wubu_curriculum.c`

Do NOT edit `Makefile`, `src/wubu_main.c`, `include/wubu_model.h`, or
`scripts/wubu_regression_eval.sh` unless that exact path is listed above.
Shared integration files are reserved for the lane that owns them in this wave;
cross-lane edits are the #1 cause of merge conflicts and are forbidden here.

## Gaps assigned to this lane

### GAP-0385 (P1, original wave 3)

- **File:** `src/wubu_curriculum.c`
- **Weakness:** MinHash signatures are saved without a checksum or schema guard, and the load path silently accepts truncated state. The wubu_dedup_minhash, wubu_dedup_jaccard, wubu_dedup_save, wubu_dedup_load path runs single-threaded per-row Python loops with no batch reader or measured scaling curve.
- **Fix:** Wrap persisted dedup state with magic and CRC, explicit schema bounds, and atomic replace. Add batched prefetch and parallel decode with deterministic merge order.
- **Metric target:** 100% corrupted-file rejection and 0 false positives after reload; >= 2x rows/s with a byte-identical output stream

### GAP-0386 (P1, original wave 3)

- **File:** `src/wubu_curriculum.c`
- **Weakness:** MinHash signatures are saved without a checksum or schema guard, and the load path silently accepts truncated state. The wubu_dedup_minhash, wubu_dedup_jaccard, wubu_dedup_save, wubu_dedup_load path reallocates per-row byte buffers and keeps large Python structures resident instead of bounded streaming buffers.
- **Fix:** Wrap persisted dedup state with magic and CRC, explicit schema bounds, and atomic replace. Reuse bounded byte buffers, stream rows, and cap queue and replay memory.
- **Metric target:** 100% corrupted-file rejection and 0 false positives after reload; <= 256 MiB RSS at a 1M-row stream and >= 1.5x cache efficiency

### GAP-0377 (P1, original wave 4)

- **File:** `src/wubu_curriculum.c`
- **Weakness:** C-side quality and dedup mirror Python heuristics without a cross-implementation parity test, so byte-level training filters can diverge. The persisted state for wubu_quality_evaluate, wubu_dedup_check, wubu_dedup_check_page, wubu_bigram_cross_entropy has no compact binary encoding or documented byte budget, so dedup and replay state grows unbounded.
- **Fix:** Add golden fixtures shared by Python and C and compare outputs byte-for-byte. Add compact delta and MinHash array encoding with byte accounting and reload verification.
- **Metric target:** 100% parity on 1,000 fixtures and <= 2% scoring drift; <= 50% state bytes at 100% detection parity

### GAP-0378 (P1, original wave 4)

- **File:** `src/wubu_curriculum.c`
- **Weakness:** C-side quality and dedup mirror Python heuristics without a cross-implementation parity test, so byte-level training filters can diverge. Thresholds in wubu_quality_evaluate, wubu_dedup_check, wubu_dedup_check_page, wubu_bigram_cross_entropy are literal constants with no WuBuConfig field, CLI parsing, or range validation.
- **Fix:** Add golden fixtures shared by Python and C and compare outputs byte-for-byte. Move every threshold into WuBuConfig, parse a CLI override, validate ranges, and include it in the config fingerprint.
- **Metric target:** 100% parity on 1,000 fixtures and <= 2% scoring drift; 0 hardcoded thresholds in the audited path and 100% config/CLI roundtrip pass

### GAP-0387 (P1, original wave 4)

- **File:** `src/wubu_curriculum.c`
- **Weakness:** MinHash signatures are saved without a checksum or schema guard, and the load path silently accepts truncated state. The persisted state for wubu_dedup_minhash, wubu_dedup_jaccard, wubu_dedup_save, wubu_dedup_load has no compact binary encoding or documented byte budget, so dedup and replay state grows unbounded.
- **Fix:** Wrap persisted dedup state with magic and CRC, explicit schema bounds, and atomic replace. Add compact delta and MinHash array encoding with byte accounting and reload verification.
- **Metric target:** 100% corrupted-file rejection and 0 false positives after reload; <= 50% state bytes at 100% detection parity

### GAP-0388 (P1, original wave 4)

- **File:** `src/wubu_curriculum.c`
- **Weakness:** MinHash signatures are saved without a checksum or schema guard, and the load path silently accepts truncated state. Thresholds in wubu_dedup_minhash, wubu_dedup_jaccard, wubu_dedup_save, wubu_dedup_load are literal constants with no WuBuConfig field, CLI parsing, or range validation.
- **Fix:** Wrap persisted dedup state with magic and CRC, explicit schema bounds, and atomic replace. Move every threshold into WuBuConfig, parse a CLI override, validate ranges, and include it in the config fingerprint.
- **Metric target:** 100% corrupted-file rejection and 0 false positives after reload; 0 hardcoded thresholds in the audited path and 100% config/CLI roundtrip pass

### GAP-0379 (P2, original wave 5)

- **File:** `src/wubu_curriculum.c`
- **Weakness:** C-side quality and dedup mirror Python heuristics without a cross-implementation parity test, so byte-level training filters can diverge. The wubu_quality_evaluate, wubu_dedup_check, wubu_dedup_check_page, wubu_bigram_cross_entropy path emits no structured counters, so regressions in errors, cycles, or memory are invisible to scorecards.
- **Fix:** Add golden fixtures shared by Python and C and compare outputs byte-for-byte. Emit per-call counters, timing, and error totals into the scorecard/history JSONL with bounded cardinality.
- **Metric target:** 100% parity on 1,000 fixtures and <= 2% scoring drift; 100% required JSON fields populated with <= 1% runtime overhead

### GAP-0380 (P2, original wave 5)

- **File:** `src/wubu_curriculum.c`
- **Weakness:** C-side quality and dedup mirror Python heuristics without a cross-implementation parity test, so byte-level training filters can diverge. State or configuration for wubu_quality_evaluate, wubu_dedup_check, wubu_dedup_check_page, wubu_bigram_cross_entropy is not serialized and replay-verified, preventing reproducible resume.
- **Fix:** Add golden fixtures shared by Python and C and compare outputs byte-for-byte. Add a CRC-protected self-describing checkpoint section and replay identical inputs after reload.
- **Metric target:** 100% parity on 1,000 fixtures and <= 2% scoring drift; 100% bit-exact state roundtrip and 100% corrupt-CRC rejection

### GAP-0389 (P2, original wave 5)

- **File:** `src/wubu_curriculum.c`
- **Weakness:** MinHash signatures are saved without a checksum or schema guard, and the load path silently accepts truncated state. The wubu_dedup_minhash, wubu_dedup_jaccard, wubu_dedup_save, wubu_dedup_load path emits no structured counters, so regressions in errors, cycles, or memory are invisible to scorecards.
- **Fix:** Wrap persisted dedup state with magic and CRC, explicit schema bounds, and atomic replace. Emit per-call counters, timing, and error totals into the scorecard/history JSONL with bounded cardinality.
- **Metric target:** 100% corrupted-file rejection and 0 false positives after reload; 100% required JSON fields populated with <= 1% runtime overhead

### GAP-0390 (P2, original wave 5)

- **File:** `src/wubu_curriculum.c`
- **Weakness:** MinHash signatures are saved without a checksum or schema guard, and the load path silently accepts truncated state. State or configuration for wubu_dedup_minhash, wubu_dedup_jaccard, wubu_dedup_save, wubu_dedup_load is not serialized and replay-verified, preventing reproducible resume.
- **Fix:** Wrap persisted dedup state with magic and CRC, explicit schema bounds, and atomic replace. Add a CRC-protected self-describing checkpoint section and replay identical inputs after reload.
- **Metric target:** 100% corrupted-file rejection and 0 false positives after reload; 100% bit-exact state roundtrip and 100% corrupt-CRC rejection

## Required gates (run inside this worktree)

- `make clean && make -j4 all && make -j4 fast` (0 warnings, `-Werror`)
- `make -j4 test` (100% pass)
- `make -j4 san` (ASan + UBSan + LSan, 0 leaks, 0 UB)
- `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` (100% pass)
- `python3 scripts/wubu_gap_orchestrator.py --self-test`

Commit cleanly on your branch. Do not push. Do not rewrite history.
