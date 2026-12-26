# WuBu Swarm Wave Lane wave_10_lane_5

Wave: `wave_10`  |  Lane: 5  |  Priority mix: {"P0": 4, "P1": 4, "P2": 2}

## File locks (exclusive, conflict-free)

You may ONLY modify these paths:

- `scripts/wubu_qwen_eval.py`

Do NOT edit `Makefile`, `src/wubu_main.c`, `include/wubu_model.h`, or
`scripts/wubu_regression_eval.sh` unless that exact path is listed above.
Shared integration files are reserved for the lane that owns them in this wave;
cross-lane edits are the #1 cause of merge conflicts and are forbidden here.

## Gaps assigned to this lane

### GAP-0931 (P0, original wave 1)

- **File:** `scripts/wubu_qwen_eval.py`
- **Weakness:** Qwen3 baseline gaps combine live and deterministic offline items in one table without separating provenance in the aggregation path. Boundary coverage for Qwen3 baseline gap harness is missing for empty, singleton, unaligned, non-multiple-width, and capacity-limit inputs.
- **Fix:** Separate live and offline aggregates, fail closed on missing live sources, and emit a provenance-tagged report. Add explicit boundary cases and scalar fallbacks for each edge shape, returning deterministic error codes.
- **Metric target:** 0 mixed-provenance aggregate cells and 100% benchmark rows carry source labels; all 1,000 boundary and fuzz lengths handled with 0 memory faults and 100% pass

### GAP-0932 (P0, original wave 1)

- **File:** `scripts/wubu_qwen_eval.py`
- **Weakness:** Qwen3 baseline gaps combine live and deterministic offline items in one table without separating provenance in the aggregation path. The Qwen3 baseline gap harness path has no guard for empty artifacts, missing keys, non-finite metrics, or corrupted JSON, so CI can pass on malformed data.
- **Fix:** Separate live and offline aggregates, fail closed on missing live sources, and emit a provenance-tagged report. Validate schemas and finite metrics, fail closed on missing artifacts, and return structured errors.
- **Metric target:** 0 mixed-provenance aggregate cells and 100% benchmark rows carry source labels; 100% malformed-fixture rejection and 0 false passes

### GAP-0933 (P0, original wave 2)

- **File:** `scripts/wubu_qwen_eval.py`
- **Weakness:** Qwen3 baseline gaps combine live and deterministic offline items in one table without separating provenance in the aggregation path. There is no independent differential or brute-force oracle for Qwen3 baseline gap harness, so silent drift from the reference math is undetected.
- **Fix:** Separate live and offline aggregates, fail closed on missing live sources, and emit a provenance-tagged report. Add finite-difference or brute-force reference tests for Qwen3 baseline gap harness over multiple seeds with tolerance assertions.
- **Metric target:** 0 mixed-provenance aggregate cells and 100% benchmark rows carry source labels; max relative error <= 1e-4 for numeric paths and exact match 100% for discrete paths

### GAP-0934 (P0, original wave 2)

- **File:** `scripts/wubu_qwen_eval.py`
- **Weakness:** Qwen3 baseline gaps combine live and deterministic offline items in one table without separating provenance in the aggregation path. No deterministic malformed-input fuzz or regression fixture is wired into the gate for Qwen3 baseline gap harness.
- **Fix:** Separate live and offline aggregates, fail closed on missing live sources, and emit a provenance-tagged report. Add a deterministic fuzz corpus and fast regression fixture for Qwen3 baseline gap harness to scripts/wubu_regression_eval.sh.
- **Metric target:** 0 mixed-provenance aggregate cells and 100% benchmark rows carry source labels; fuzz and regression gate 100% pass in <= 2 s per suite with 0 leaks or sanitizer findings

### GAP-0935 (P1, original wave 3)

- **File:** `scripts/wubu_qwen_eval.py`
- **Weakness:** Qwen3 baseline gaps combine live and deterministic offline items in one table without separating provenance in the aggregation path. The Qwen3 baseline gap harness path runs serially and has no parallel or cached execution mode with a measured scaling curve.
- **Fix:** Separate live and offline aggregates, fail closed on missing live sources, and emit a provenance-tagged report. Add parallel or cached execution, benchmark scaling across worker counts, and keep deterministic output ordering.
- **Metric target:** 0 mixed-provenance aggregate cells and 100% benchmark rows carry source labels; >= 2.0x wall-clock speedup on 4 cores with identical outputs

### GAP-0936 (P1, original wave 3)

- **File:** `scripts/wubu_qwen_eval.py`
- **Weakness:** Qwen3 baseline gaps combine live and deterministic offline items in one table without separating provenance in the aggregation path. Memory and disk footprint of Qwen3 baseline gap harness is not bounded or measured, so large reports and logs can exhaust CI runners.
- **Fix:** Separate live and offline aggregates, fail closed on missing live sources, and emit a provenance-tagged report. Report and bound artifact size, stream large JSON, and enforce a disk budget.
- **Metric target:** 0 mixed-provenance aggregate cells and 100% benchmark rows carry source labels; <= 50 MB artifact footprint and <= 5% overhead on a 1 GB checkpoint

### GAP-0937 (P1, original wave 4)

- **File:** `scripts/wubu_qwen_eval.py`
- **Weakness:** Qwen3 baseline gaps combine live and deterministic offline items in one table without separating provenance in the aggregation path. The Qwen3 baseline gap harness output has no compact machine-readable form, forcing verbose text logs and fragile parsing.
- **Fix:** Separate live and offline aggregates, fail closed on missing live sources, and emit a provenance-tagged report. Add compact JSON/JSONL output with schema validation and a stable summary digest.
- **Metric target:** 0 mixed-provenance aggregate cells and 100% benchmark rows carry source labels; 100% schema-valid outputs and >= 3x smaller artifact size

### GAP-0938 (P1, original wave 4)

- **File:** `scripts/wubu_qwen_eval.py`
- **Weakness:** Qwen3 baseline gaps combine live and deterministic offline items in one table without separating provenance in the aggregation path. Thresholds in Qwen3 baseline gap harness are literal constants with no WuBuConfig field, CLI parsing, or range validation.
- **Fix:** Separate live and offline aggregates, fail closed on missing live sources, and emit a provenance-tagged report. Move every threshold into WuBuConfig, parse a CLI override, validate ranges, and include it in the config fingerprint.
- **Metric target:** 0 mixed-provenance aggregate cells and 100% benchmark rows carry source labels; 0 hardcoded thresholds in the audited path and 100% config/CLI roundtrip pass

### GAP-0939 (P2, original wave 5)

- **File:** `scripts/wubu_qwen_eval.py`
- **Weakness:** Qwen3 baseline gaps combine live and deterministic offline items in one table without separating provenance in the aggregation path. The Qwen3 baseline gap harness path emits no structured counters, so regressions in errors, cycles, or memory are invisible to scorecards.
- **Fix:** Separate live and offline aggregates, fail closed on missing live sources, and emit a provenance-tagged report. Emit per-call counters, timing, and error totals into the scorecard/history JSONL with bounded cardinality.
- **Metric target:** 0 mixed-provenance aggregate cells and 100% benchmark rows carry source labels; 100% required JSON fields populated with <= 1% runtime overhead

### GAP-0940 (P2, original wave 5)

- **File:** `scripts/wubu_qwen_eval.py`
- **Weakness:** Qwen3 baseline gaps combine live and deterministic offline items in one table without separating provenance in the aggregation path. The Qwen3 baseline gap harness result is not reproducibly archived with hashes and environment metadata, so reruns cannot be audited.
- **Fix:** Separate live and offline aggregates, fail closed on missing live sources, and emit a provenance-tagged report. Archive a manifest with source hash, binary hash, seeds, and gate results, then replay from that manifest.
- **Metric target:** 0 mixed-provenance aggregate cells and 100% benchmark rows carry source labels; 100% of runs emit replayable manifests and byte-identical reruns

## Required gates (run inside this worktree)

- `make clean && make -j4 all && make -j4 fast` (0 warnings, `-Werror`)
- `make -j4 test` (100% pass)
- `make -j4 san` (ASan + UBSan + LSan, 0 leaks, 0 UB)
- `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` (100% pass)
- `python3 scripts/wubu_gap_orchestrator.py --self-test`

Commit cleanly on your branch. Do not push. Do not rewrite history.
