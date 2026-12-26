# WuBu Swarm Wave Lane wave_08_lane_1

Wave: `wave_08`  |  Lane: 1  |  Priority mix: {"P0": 8, "P1": 2, "P2": 0}

## File locks (exclusive, conflict-free)

You may ONLY modify these paths:

- `src/wubu_curriculum.c`

Do NOT edit `Makefile`, `src/wubu_main.c`, `include/wubu_model.h`, or
`scripts/wubu_regression_eval.sh` unless that exact path is listed above.
Shared integration files are reserved for the lane that owns them in this wave;
cross-lane edits are the #1 cause of merge conflicts and are forbidden here.

## Gaps assigned to this lane

### GAP-0371 (P0, original wave 1)

- **File:** `src/wubu_curriculum.c`
- **Weakness:** C-side quality and dedup mirror Python heuristics without a cross-implementation parity test, so byte-level training filters can diverge. Boundary coverage for wubu_quality_evaluate, wubu_dedup_check, wubu_dedup_check_page, wubu_bigram_cross_entropy is missing for empty, singleton, unaligned, non-multiple-width, and capacity-limit inputs.
- **Fix:** Add golden fixtures shared by Python and C and compare outputs byte-for-byte. Add explicit boundary cases and scalar fallbacks for each edge shape, returning deterministic error codes.
- **Metric target:** 100% parity on 1,000 fixtures and <= 2% scoring drift; all 1,000 boundary and fuzz lengths handled with 0 memory faults and 100% pass

### GAP-0372 (P0, original wave 1)

- **File:** `src/wubu_curriculum.c`
- **Weakness:** C-side quality and dedup mirror Python heuristics without a cross-implementation parity test, so byte-level training filters can diverge. The wubu_quality_evaluate, wubu_dedup_check, wubu_dedup_check_page, wubu_bigram_cross_entropy path has no guard for empty rows, non-finite entropy, NaN lengths, or malformed Unicode, so bad records can enter the mix.
- **Fix:** Add golden fixtures shared by Python and C and compare outputs byte-for-byte. Add finite and range checks, strict UTF-8 rejection, and structured counter increments.
- **Metric target:** 100% parity on 1,000 fixtures and <= 2% scoring drift; 0 malformed records admitted over 10,000 fuzz cases

### GAP-0381 (P0, original wave 1)

- **File:** `src/wubu_curriculum.c`
- **Weakness:** MinHash signatures are saved without a checksum or schema guard, and the load path silently accepts truncated state. Boundary coverage for wubu_dedup_minhash, wubu_dedup_jaccard, wubu_dedup_save, wubu_dedup_load is missing for empty, singleton, unaligned, non-multiple-width, and capacity-limit inputs.
- **Fix:** Wrap persisted dedup state with magic and CRC, explicit schema bounds, and atomic replace. Add explicit boundary cases and scalar fallbacks for each edge shape, returning deterministic error codes.
- **Metric target:** 100% corrupted-file rejection and 0 false positives after reload; all 1,000 boundary and fuzz lengths handled with 0 memory faults and 100% pass

### GAP-0382 (P0, original wave 1)

- **File:** `src/wubu_curriculum.c`
- **Weakness:** MinHash signatures are saved without a checksum or schema guard, and the load path silently accepts truncated state. The wubu_dedup_minhash, wubu_dedup_jaccard, wubu_dedup_save, wubu_dedup_load path has no guard for empty rows, non-finite entropy, NaN lengths, or malformed Unicode, so bad records can enter the mix.
- **Fix:** Wrap persisted dedup state with magic and CRC, explicit schema bounds, and atomic replace. Add finite and range checks, strict UTF-8 rejection, and structured counter increments.
- **Metric target:** 100% corrupted-file rejection and 0 false positives after reload; 0 malformed records admitted over 10,000 fuzz cases

### GAP-0373 (P0, original wave 2)

- **File:** `src/wubu_curriculum.c`
- **Weakness:** C-side quality and dedup mirror Python heuristics without a cross-implementation parity test, so byte-level training filters can diverge. There is no independent differential or brute-force oracle for wubu_quality_evaluate, wubu_dedup_check, wubu_dedup_check_page, wubu_bigram_cross_entropy, so silent drift from the reference math is undetected.
- **Fix:** Add golden fixtures shared by Python and C and compare outputs byte-for-byte. Add finite-difference or brute-force reference tests for wubu_quality_evaluate, wubu_dedup_check, wubu_dedup_check_page, wubu_bigram_cross_entropy over multiple seeds with tolerance assertions.
- **Metric target:** 100% parity on 1,000 fixtures and <= 2% scoring drift; max relative error <= 1e-4 for numeric paths and exact match 100% for discrete paths

### GAP-0374 (P0, original wave 2)

- **File:** `src/wubu_curriculum.c`
- **Weakness:** C-side quality and dedup mirror Python heuristics without a cross-implementation parity test, so byte-level training filters can diverge. No deterministic malformed-input fuzz or regression fixture is wired into the gate for wubu_quality_evaluate, wubu_dedup_check, wubu_dedup_check_page, wubu_bigram_cross_entropy.
- **Fix:** Add golden fixtures shared by Python and C and compare outputs byte-for-byte. Add a deterministic fuzz corpus and fast regression fixture for wubu_quality_evaluate, wubu_dedup_check, wubu_dedup_check_page, wubu_bigram_cross_entropy to scripts/wubu_regression_eval.sh.
- **Metric target:** 100% parity on 1,000 fixtures and <= 2% scoring drift; fuzz and regression gate 100% pass in <= 2 s per suite with 0 leaks or sanitizer findings

### GAP-0383 (P0, original wave 2)

- **File:** `src/wubu_curriculum.c`
- **Weakness:** MinHash signatures are saved without a checksum or schema guard, and the load path silently accepts truncated state. There is no independent differential or brute-force oracle for wubu_dedup_minhash, wubu_dedup_jaccard, wubu_dedup_save, wubu_dedup_load, so silent drift from the reference math is undetected.
- **Fix:** Wrap persisted dedup state with magic and CRC, explicit schema bounds, and atomic replace. Add finite-difference or brute-force reference tests for wubu_dedup_minhash, wubu_dedup_jaccard, wubu_dedup_save, wubu_dedup_load over multiple seeds with tolerance assertions.
- **Metric target:** 100% corrupted-file rejection and 0 false positives after reload; max relative error <= 1e-4 for numeric paths and exact match 100% for discrete paths

### GAP-0384 (P0, original wave 2)

- **File:** `src/wubu_curriculum.c`
- **Weakness:** MinHash signatures are saved without a checksum or schema guard, and the load path silently accepts truncated state. No deterministic malformed-input fuzz or regression fixture is wired into the gate for wubu_dedup_minhash, wubu_dedup_jaccard, wubu_dedup_save, wubu_dedup_load.
- **Fix:** Wrap persisted dedup state with magic and CRC, explicit schema bounds, and atomic replace. Add a deterministic fuzz corpus and fast regression fixture for wubu_dedup_minhash, wubu_dedup_jaccard, wubu_dedup_save, wubu_dedup_load to scripts/wubu_regression_eval.sh.
- **Metric target:** 100% corrupted-file rejection and 0 false positives after reload; fuzz and regression gate 100% pass in <= 2 s per suite with 0 leaks or sanitizer findings

### GAP-0375 (P1, original wave 3)

- **File:** `src/wubu_curriculum.c`
- **Weakness:** C-side quality and dedup mirror Python heuristics without a cross-implementation parity test, so byte-level training filters can diverge. The wubu_quality_evaluate, wubu_dedup_check, wubu_dedup_check_page, wubu_bigram_cross_entropy path runs single-threaded per-row Python loops with no batch reader or measured scaling curve.
- **Fix:** Add golden fixtures shared by Python and C and compare outputs byte-for-byte. Add batched prefetch and parallel decode with deterministic merge order.
- **Metric target:** 100% parity on 1,000 fixtures and <= 2% scoring drift; >= 2x rows/s with a byte-identical output stream

### GAP-0376 (P1, original wave 3)

- **File:** `src/wubu_curriculum.c`
- **Weakness:** C-side quality and dedup mirror Python heuristics without a cross-implementation parity test, so byte-level training filters can diverge. The wubu_quality_evaluate, wubu_dedup_check, wubu_dedup_check_page, wubu_bigram_cross_entropy path reallocates per-row byte buffers and keeps large Python structures resident instead of bounded streaming buffers.
- **Fix:** Add golden fixtures shared by Python and C and compare outputs byte-for-byte. Reuse bounded byte buffers, stream rows, and cap queue and replay memory.
- **Metric target:** 100% parity on 1,000 fixtures and <= 2% scoring drift; <= 256 MiB RSS at a 1M-row stream and >= 1.5x cache efficiency

## Required gates (run inside this worktree)

- `make clean && make -j4 all && make -j4 fast` (0 warnings, `-Werror`)
- `make -j4 test` (100% pass)
- `make -j4 san` (ASan + UBSan + LSan, 0 leaks, 0 UB)
- `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` (100% pass)
- `python3 scripts/wubu_gap_orchestrator.py --self-test`

Commit cleanly on your branch. Do not push. Do not rewrite history.
