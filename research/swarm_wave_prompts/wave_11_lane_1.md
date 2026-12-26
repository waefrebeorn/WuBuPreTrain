# WuBu Swarm Wave Lane wave_11_lane_1

Wave: `wave_11`  |  Lane: 1  |  Priority mix: {"P0": 4, "P1": 4, "P2": 2}

## File locks (exclusive, conflict-free)

You may ONLY modify these paths:

- `scripts/wubu_regression_eval.sh`

Do NOT edit `Makefile`, `src/wubu_main.c`, `include/wubu_model.h`, or
`scripts/wubu_regression_eval.sh` unless that exact path is listed above.
Shared integration files are reserved for the lane that owns them in this wave;
cross-lane edits are the #1 cause of merge conflicts and are forbidden here.

## Gaps assigned to this lane

### GAP-0901 (P0, original wave 1)

- **File:** `scripts/wubu_regression_eval.sh`
- **Weakness:** The 21-gate suite mixes offline fallbacks with live checks, has no per-gate timing budget, and rebuilds inside gates. Boundary coverage for 21-gate regression runner is missing for empty, singleton, unaligned, non-multiple-width, and capacity-limit inputs.
- **Fix:** Add per-gate timing, explicit online/offline mode reporting, and cached build artifacts between gates. Add explicit boundary cases and scalar fallbacks for each edge shape, returning deterministic error codes.
- **Metric target:** all 21 gates pass in <= 120 s on 4 cores with explicit offline provenance; all 1,000 boundary and fuzz lengths handled with 0 memory faults and 100% pass

### GAP-0902 (P0, original wave 1)

- **File:** `scripts/wubu_regression_eval.sh`
- **Weakness:** The 21-gate suite mixes offline fallbacks with live checks, has no per-gate timing budget, and rebuilds inside gates. The 21-gate regression runner path has no guard for empty artifacts, missing keys, non-finite metrics, or corrupted JSON, so CI can pass on malformed data.
- **Fix:** Add per-gate timing, explicit online/offline mode reporting, and cached build artifacts between gates. Validate schemas and finite metrics, fail closed on missing artifacts, and return structured errors.
- **Metric target:** all 21 gates pass in <= 120 s on 4 cores with explicit offline provenance; 100% malformed-fixture rejection and 0 false passes

### GAP-0903 (P0, original wave 2)

- **File:** `scripts/wubu_regression_eval.sh`
- **Weakness:** The 21-gate suite mixes offline fallbacks with live checks, has no per-gate timing budget, and rebuilds inside gates. There is no independent differential or brute-force oracle for 21-gate regression runner, so silent drift from the reference math is undetected.
- **Fix:** Add per-gate timing, explicit online/offline mode reporting, and cached build artifacts between gates. Add finite-difference or brute-force reference tests for 21-gate regression runner over multiple seeds with tolerance assertions.
- **Metric target:** all 21 gates pass in <= 120 s on 4 cores with explicit offline provenance; max relative error <= 1e-4 for numeric paths and exact match 100% for discrete paths

### GAP-0904 (P0, original wave 2)

- **File:** `scripts/wubu_regression_eval.sh`
- **Weakness:** The 21-gate suite mixes offline fallbacks with live checks, has no per-gate timing budget, and rebuilds inside gates. No deterministic malformed-input fuzz or regression fixture is wired into the gate for 21-gate regression runner.
- **Fix:** Add per-gate timing, explicit online/offline mode reporting, and cached build artifacts between gates. Add a deterministic fuzz corpus and fast regression fixture for 21-gate regression runner to scripts/wubu_regression_eval.sh.
- **Metric target:** all 21 gates pass in <= 120 s on 4 cores with explicit offline provenance; fuzz and regression gate 100% pass in <= 2 s per suite with 0 leaks or sanitizer findings

### GAP-0905 (P1, original wave 3)

- **File:** `scripts/wubu_regression_eval.sh`
- **Weakness:** The 21-gate suite mixes offline fallbacks with live checks, has no per-gate timing budget, and rebuilds inside gates. The 21-gate regression runner path runs serially and has no parallel or cached execution mode with a measured scaling curve.
- **Fix:** Add per-gate timing, explicit online/offline mode reporting, and cached build artifacts between gates. Add parallel or cached execution, benchmark scaling across worker counts, and keep deterministic output ordering.
- **Metric target:** all 21 gates pass in <= 120 s on 4 cores with explicit offline provenance; >= 2.0x wall-clock speedup on 4 cores with identical outputs

### GAP-0906 (P1, original wave 3)

- **File:** `scripts/wubu_regression_eval.sh`
- **Weakness:** The 21-gate suite mixes offline fallbacks with live checks, has no per-gate timing budget, and rebuilds inside gates. Memory and disk footprint of 21-gate regression runner is not bounded or measured, so large reports and logs can exhaust CI runners.
- **Fix:** Add per-gate timing, explicit online/offline mode reporting, and cached build artifacts between gates. Report and bound artifact size, stream large JSON, and enforce a disk budget.
- **Metric target:** all 21 gates pass in <= 120 s on 4 cores with explicit offline provenance; <= 50 MB artifact footprint and <= 5% overhead on a 1 GB checkpoint

### GAP-0907 (P1, original wave 4)

- **File:** `scripts/wubu_regression_eval.sh`
- **Weakness:** The 21-gate suite mixes offline fallbacks with live checks, has no per-gate timing budget, and rebuilds inside gates. The 21-gate regression runner output has no compact machine-readable form, forcing verbose text logs and fragile parsing.
- **Fix:** Add per-gate timing, explicit online/offline mode reporting, and cached build artifacts between gates. Add compact JSON/JSONL output with schema validation and a stable summary digest.
- **Metric target:** all 21 gates pass in <= 120 s on 4 cores with explicit offline provenance; 100% schema-valid outputs and >= 3x smaller artifact size

### GAP-0908 (P1, original wave 4)

- **File:** `scripts/wubu_regression_eval.sh`
- **Weakness:** The 21-gate suite mixes offline fallbacks with live checks, has no per-gate timing budget, and rebuilds inside gates. Thresholds in 21-gate regression runner are literal constants with no WuBuConfig field, CLI parsing, or range validation.
- **Fix:** Add per-gate timing, explicit online/offline mode reporting, and cached build artifacts between gates. Move every threshold into WuBuConfig, parse a CLI override, validate ranges, and include it in the config fingerprint.
- **Metric target:** all 21 gates pass in <= 120 s on 4 cores with explicit offline provenance; 0 hardcoded thresholds in the audited path and 100% config/CLI roundtrip pass

### GAP-0909 (P2, original wave 5)

- **File:** `scripts/wubu_regression_eval.sh`
- **Weakness:** The 21-gate suite mixes offline fallbacks with live checks, has no per-gate timing budget, and rebuilds inside gates. The 21-gate regression runner path emits no structured counters, so regressions in errors, cycles, or memory are invisible to scorecards.
- **Fix:** Add per-gate timing, explicit online/offline mode reporting, and cached build artifacts between gates. Emit per-call counters, timing, and error totals into the scorecard/history JSONL with bounded cardinality.
- **Metric target:** all 21 gates pass in <= 120 s on 4 cores with explicit offline provenance; 100% required JSON fields populated with <= 1% runtime overhead

### GAP-0910 (P2, original wave 5)

- **File:** `scripts/wubu_regression_eval.sh`
- **Weakness:** The 21-gate suite mixes offline fallbacks with live checks, has no per-gate timing budget, and rebuilds inside gates. The 21-gate regression runner result is not reproducibly archived with hashes and environment metadata, so reruns cannot be audited.
- **Fix:** Add per-gate timing, explicit online/offline mode reporting, and cached build artifacts between gates. Archive a manifest with source hash, binary hash, seeds, and gate results, then replay from that manifest.
- **Metric target:** all 21 gates pass in <= 120 s on 4 cores with explicit offline provenance; 100% of runs emit replayable manifests and byte-identical reruns

## Required gates (run inside this worktree)

- `make clean && make -j4 all && make -j4 fast` (0 warnings, `-Werror`)
- `make -j4 test` (100% pass)
- `make -j4 san` (ASan + UBSan + LSan, 0 leaks, 0 UB)
- `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` (100% pass)
- `python3 scripts/wubu_gap_orchestrator.py --self-test`

Commit cleanly on your branch. Do not push. Do not rewrite history.
