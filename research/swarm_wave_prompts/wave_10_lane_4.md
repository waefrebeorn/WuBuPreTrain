# WuBu Swarm Wave Lane wave_10_lane_4

Wave: `wave_10`  |  Lane: 4  |  Priority mix: {"P0": 4, "P1": 4, "P2": 2}

## File locks (exclusive, conflict-free)

You may ONLY modify these paths:

- `scripts/fetch_corpus.sh`
- `scripts/hf_omni_catalog.py`
- `scripts/stream_omni_parquet.py`

Do NOT edit `Makefile`, `src/wubu_main.c`, `include/wubu_model.h`, or
`scripts/wubu_regression_eval.sh` unless that exact path is listed above.
Shared integration files are reserved for the lane that owns them in this wave;
cross-lane edits are the #1 cause of merge conflicts and are forbidden here.

## Gaps assigned to this lane

### GAP-0391 (P0, original wave 1)

- **File:** `scripts/fetch_corpus.sh, scripts/hf_omni_catalog.py, scripts/stream_omni_parquet.py`
- **Weakness:** Corpus and Omni fetch paths do not record source revisions, licenses, or byte-level SHA-256 in a unified manifest. Boundary coverage for corpus and Omni fetch paths is missing for empty, singleton, unaligned, non-multiple-width, and capacity-limit inputs.
- **Fix:** Emit a per-source provenance manifest with revision, license, and SHA-256, then enforce it at stream time. Add explicit boundary cases and scalar fallbacks for each edge shape, returning deterministic error codes.
- **Metric target:** 100% of streamed shards carry provenance and >= 99% manifest hash verification; all 1,000 boundary and fuzz lengths handled with 0 memory faults and 100% pass

### GAP-0392 (P0, original wave 1)

- **File:** `scripts/fetch_corpus.sh, scripts/hf_omni_catalog.py, scripts/stream_omni_parquet.py`
- **Weakness:** Corpus and Omni fetch paths do not record source revisions, licenses, or byte-level SHA-256 in a unified manifest. The corpus and Omni fetch paths path has no guard for empty rows, non-finite entropy, NaN lengths, or malformed Unicode, so bad records can enter the mix.
- **Fix:** Emit a per-source provenance manifest with revision, license, and SHA-256, then enforce it at stream time. Add finite and range checks, strict UTF-8 rejection, and structured counter increments.
- **Metric target:** 100% of streamed shards carry provenance and >= 99% manifest hash verification; 0 malformed records admitted over 10,000 fuzz cases

### GAP-0393 (P0, original wave 2)

- **File:** `scripts/fetch_corpus.sh, scripts/hf_omni_catalog.py, scripts/stream_omni_parquet.py`
- **Weakness:** Corpus and Omni fetch paths do not record source revisions, licenses, or byte-level SHA-256 in a unified manifest. There is no independent differential or brute-force oracle for corpus and Omni fetch paths, so silent drift from the reference math is undetected.
- **Fix:** Emit a per-source provenance manifest with revision, license, and SHA-256, then enforce it at stream time. Add finite-difference or brute-force reference tests for corpus and Omni fetch paths over multiple seeds with tolerance assertions.
- **Metric target:** 100% of streamed shards carry provenance and >= 99% manifest hash verification; max relative error <= 1e-4 for numeric paths and exact match 100% for discrete paths

### GAP-0394 (P0, original wave 2)

- **File:** `scripts/fetch_corpus.sh, scripts/hf_omni_catalog.py, scripts/stream_omni_parquet.py`
- **Weakness:** Corpus and Omni fetch paths do not record source revisions, licenses, or byte-level SHA-256 in a unified manifest. No deterministic malformed-input fuzz or regression fixture is wired into the gate for corpus and Omni fetch paths.
- **Fix:** Emit a per-source provenance manifest with revision, license, and SHA-256, then enforce it at stream time. Add a deterministic fuzz corpus and fast regression fixture for corpus and Omni fetch paths to scripts/wubu_regression_eval.sh.
- **Metric target:** 100% of streamed shards carry provenance and >= 99% manifest hash verification; fuzz and regression gate 100% pass in <= 2 s per suite with 0 leaks or sanitizer findings

### GAP-0395 (P1, original wave 3)

- **File:** `scripts/fetch_corpus.sh, scripts/hf_omni_catalog.py, scripts/stream_omni_parquet.py`
- **Weakness:** Corpus and Omni fetch paths do not record source revisions, licenses, or byte-level SHA-256 in a unified manifest. The corpus and Omni fetch paths path runs single-threaded per-row Python loops with no batch reader or measured scaling curve.
- **Fix:** Emit a per-source provenance manifest with revision, license, and SHA-256, then enforce it at stream time. Add batched prefetch and parallel decode with deterministic merge order.
- **Metric target:** 100% of streamed shards carry provenance and >= 99% manifest hash verification; >= 2x rows/s with a byte-identical output stream

### GAP-0396 (P1, original wave 3)

- **File:** `scripts/fetch_corpus.sh, scripts/hf_omni_catalog.py, scripts/stream_omni_parquet.py`
- **Weakness:** Corpus and Omni fetch paths do not record source revisions, licenses, or byte-level SHA-256 in a unified manifest. The corpus and Omni fetch paths path reallocates per-row byte buffers and keeps large Python structures resident instead of bounded streaming buffers.
- **Fix:** Emit a per-source provenance manifest with revision, license, and SHA-256, then enforce it at stream time. Reuse bounded byte buffers, stream rows, and cap queue and replay memory.
- **Metric target:** 100% of streamed shards carry provenance and >= 99% manifest hash verification; <= 256 MiB RSS at a 1M-row stream and >= 1.5x cache efficiency

### GAP-0397 (P1, original wave 4)

- **File:** `scripts/fetch_corpus.sh, scripts/hf_omni_catalog.py, scripts/stream_omni_parquet.py`
- **Weakness:** Corpus and Omni fetch paths do not record source revisions, licenses, or byte-level SHA-256 in a unified manifest. The persisted state for corpus and Omni fetch paths has no compact binary encoding or documented byte budget, so dedup and replay state grows unbounded.
- **Fix:** Emit a per-source provenance manifest with revision, license, and SHA-256, then enforce it at stream time. Add compact delta and MinHash array encoding with byte accounting and reload verification.
- **Metric target:** 100% of streamed shards carry provenance and >= 99% manifest hash verification; <= 50% state bytes at 100% detection parity

### GAP-0398 (P1, original wave 4)

- **File:** `scripts/fetch_corpus.sh, scripts/hf_omni_catalog.py, scripts/stream_omni_parquet.py`
- **Weakness:** Corpus and Omni fetch paths do not record source revisions, licenses, or byte-level SHA-256 in a unified manifest. Thresholds in corpus and Omni fetch paths are literal constants with no WuBuConfig field, CLI parsing, or range validation.
- **Fix:** Emit a per-source provenance manifest with revision, license, and SHA-256, then enforce it at stream time. Move every threshold into WuBuConfig, parse a CLI override, validate ranges, and include it in the config fingerprint.
- **Metric target:** 100% of streamed shards carry provenance and >= 99% manifest hash verification; 0 hardcoded thresholds in the audited path and 100% config/CLI roundtrip pass

### GAP-0399 (P2, original wave 5)

- **File:** `scripts/fetch_corpus.sh, scripts/hf_omni_catalog.py, scripts/stream_omni_parquet.py`
- **Weakness:** Corpus and Omni fetch paths do not record source revisions, licenses, or byte-level SHA-256 in a unified manifest. The corpus and Omni fetch paths path emits no structured counters, so regressions in errors, cycles, or memory are invisible to scorecards.
- **Fix:** Emit a per-source provenance manifest with revision, license, and SHA-256, then enforce it at stream time. Emit per-call counters, timing, and error totals into the scorecard/history JSONL with bounded cardinality.
- **Metric target:** 100% of streamed shards carry provenance and >= 99% manifest hash verification; 100% required JSON fields populated with <= 1% runtime overhead

### GAP-0400 (P2, original wave 5)

- **File:** `scripts/fetch_corpus.sh, scripts/hf_omni_catalog.py, scripts/stream_omni_parquet.py`
- **Weakness:** Corpus and Omni fetch paths do not record source revisions, licenses, or byte-level SHA-256 in a unified manifest. State or configuration for corpus and Omni fetch paths is not serialized and replay-verified, preventing reproducible resume.
- **Fix:** Emit a per-source provenance manifest with revision, license, and SHA-256, then enforce it at stream time. Add a CRC-protected self-describing checkpoint section and replay identical inputs after reload.
- **Metric target:** 100% of streamed shards carry provenance and >= 99% manifest hash verification; 100% bit-exact state roundtrip and 100% corrupt-CRC rejection

## Related Devil's Advocacy charges

  - D06 [CONFIRMED_WEAKNESS] Record the exception or increment a failure counter instead of a bare pass so the failure is observable. (evidence: scripts/hf_omni_catalog.py)

## Required gates (run inside this worktree)

- `make clean && make -j4 all && make -j4 fast` (0 warnings, `-Werror`)
- `make -j4 test` (100% pass)
- `make -j4 san` (ASan + UBSan + LSan, 0 leaks, 0 UB)
- `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` (100% pass)
- `python3 scripts/wubu_gap_orchestrator.py --self-test`

Commit cleanly on your branch. Do not push. Do not rewrite history.
