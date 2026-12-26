# WuBu Swarm Wave Lane wave_09_lane_4

Wave: `wave_09`  |  Lane: 4  |  Priority mix: {"P0": 4, "P1": 4, "P2": 2}

## File locks (exclusive, conflict-free)

You may ONLY modify these paths:

- `.github/workflows/ci.yml`

Do NOT edit `Makefile`, `src/wubu_main.c`, `include/wubu_model.h`, or
`scripts/wubu_regression_eval.sh` unless that exact path is listed above.
Shared integration files are reserved for the lane that owns them in this wave;
cross-lane edits are the #1 cause of merge conflicts and are forbidden here.

## Gaps assigned to this lane

### GAP-0961 (P0, original wave 1)

- **File:** `.github/workflows/ci.yml`
- **Weakness:** CI lacks deterministic toolchain pinning, artifact cache keys, and timeout-aware matrix coverage for fast and sanitizer builds. Boundary coverage for CI matrix and build cache is missing for empty, singleton, unaligned, non-multiple-width, and capacity-limit inputs.
- **Fix:** Pin compiler and tool versions, cache by source hash, and run build, test, sanitizer, and regression jobs with timeouts. Add explicit boundary cases and scalar fallbacks for each edge shape, returning deterministic error codes.
- **Metric target:** cold CI <= 10 min and 0 flaky reruns over 20 runs; all 1,000 boundary and fuzz lengths handled with 0 memory faults and 100% pass

### GAP-0962 (P0, original wave 1)

- **File:** `.github/workflows/ci.yml`
- **Weakness:** CI lacks deterministic toolchain pinning, artifact cache keys, and timeout-aware matrix coverage for fast and sanitizer builds. The CI matrix and build cache path has no guard for empty artifacts, missing keys, non-finite metrics, or corrupted JSON, so CI can pass on malformed data.
- **Fix:** Pin compiler and tool versions, cache by source hash, and run build, test, sanitizer, and regression jobs with timeouts. Validate schemas and finite metrics, fail closed on missing artifacts, and return structured errors.
- **Metric target:** cold CI <= 10 min and 0 flaky reruns over 20 runs; 100% malformed-fixture rejection and 0 false passes

### GAP-0963 (P0, original wave 2)

- **File:** `.github/workflows/ci.yml`
- **Weakness:** CI lacks deterministic toolchain pinning, artifact cache keys, and timeout-aware matrix coverage for fast and sanitizer builds. There is no independent differential or brute-force oracle for CI matrix and build cache, so silent drift from the reference math is undetected.
- **Fix:** Pin compiler and tool versions, cache by source hash, and run build, test, sanitizer, and regression jobs with timeouts. Add finite-difference or brute-force reference tests for CI matrix and build cache over multiple seeds with tolerance assertions.
- **Metric target:** cold CI <= 10 min and 0 flaky reruns over 20 runs; max relative error <= 1e-4 for numeric paths and exact match 100% for discrete paths

### GAP-0964 (P0, original wave 2)

- **File:** `.github/workflows/ci.yml`
- **Weakness:** CI lacks deterministic toolchain pinning, artifact cache keys, and timeout-aware matrix coverage for fast and sanitizer builds. No deterministic malformed-input fuzz or regression fixture is wired into the gate for CI matrix and build cache.
- **Fix:** Pin compiler and tool versions, cache by source hash, and run build, test, sanitizer, and regression jobs with timeouts. Add a deterministic fuzz corpus and fast regression fixture for CI matrix and build cache to scripts/wubu_regression_eval.sh.
- **Metric target:** cold CI <= 10 min and 0 flaky reruns over 20 runs; fuzz and regression gate 100% pass in <= 2 s per suite with 0 leaks or sanitizer findings

### GAP-0965 (P1, original wave 3)

- **File:** `.github/workflows/ci.yml`
- **Weakness:** CI lacks deterministic toolchain pinning, artifact cache keys, and timeout-aware matrix coverage for fast and sanitizer builds. The CI matrix and build cache path runs serially and has no parallel or cached execution mode with a measured scaling curve.
- **Fix:** Pin compiler and tool versions, cache by source hash, and run build, test, sanitizer, and regression jobs with timeouts. Add parallel or cached execution, benchmark scaling across worker counts, and keep deterministic output ordering.
- **Metric target:** cold CI <= 10 min and 0 flaky reruns over 20 runs; >= 2.0x wall-clock speedup on 4 cores with identical outputs

### GAP-0966 (P1, original wave 3)

- **File:** `.github/workflows/ci.yml`
- **Weakness:** CI lacks deterministic toolchain pinning, artifact cache keys, and timeout-aware matrix coverage for fast and sanitizer builds. Memory and disk footprint of CI matrix and build cache is not bounded or measured, so large reports and logs can exhaust CI runners.
- **Fix:** Pin compiler and tool versions, cache by source hash, and run build, test, sanitizer, and regression jobs with timeouts. Report and bound artifact size, stream large JSON, and enforce a disk budget.
- **Metric target:** cold CI <= 10 min and 0 flaky reruns over 20 runs; <= 50 MB artifact footprint and <= 5% overhead on a 1 GB checkpoint

### GAP-0967 (P1, original wave 4)

- **File:** `.github/workflows/ci.yml`
- **Weakness:** CI lacks deterministic toolchain pinning, artifact cache keys, and timeout-aware matrix coverage for fast and sanitizer builds. The CI matrix and build cache output has no compact machine-readable form, forcing verbose text logs and fragile parsing.
- **Fix:** Pin compiler and tool versions, cache by source hash, and run build, test, sanitizer, and regression jobs with timeouts. Add compact JSON/JSONL output with schema validation and a stable summary digest.
- **Metric target:** cold CI <= 10 min and 0 flaky reruns over 20 runs; 100% schema-valid outputs and >= 3x smaller artifact size

### GAP-0968 (P1, original wave 4)

- **File:** `.github/workflows/ci.yml`
- **Weakness:** CI lacks deterministic toolchain pinning, artifact cache keys, and timeout-aware matrix coverage for fast and sanitizer builds. Thresholds in CI matrix and build cache are literal constants with no WuBuConfig field, CLI parsing, or range validation.
- **Fix:** Pin compiler and tool versions, cache by source hash, and run build, test, sanitizer, and regression jobs with timeouts. Move every threshold into WuBuConfig, parse a CLI override, validate ranges, and include it in the config fingerprint.
- **Metric target:** cold CI <= 10 min and 0 flaky reruns over 20 runs; 0 hardcoded thresholds in the audited path and 100% config/CLI roundtrip pass

### GAP-0969 (P2, original wave 5)

- **File:** `.github/workflows/ci.yml`
- **Weakness:** CI lacks deterministic toolchain pinning, artifact cache keys, and timeout-aware matrix coverage for fast and sanitizer builds. The CI matrix and build cache path emits no structured counters, so regressions in errors, cycles, or memory are invisible to scorecards.
- **Fix:** Pin compiler and tool versions, cache by source hash, and run build, test, sanitizer, and regression jobs with timeouts. Emit per-call counters, timing, and error totals into the scorecard/history JSONL with bounded cardinality.
- **Metric target:** cold CI <= 10 min and 0 flaky reruns over 20 runs; 100% required JSON fields populated with <= 1% runtime overhead

### GAP-0970 (P2, original wave 5)

- **File:** `.github/workflows/ci.yml`
- **Weakness:** CI lacks deterministic toolchain pinning, artifact cache keys, and timeout-aware matrix coverage for fast and sanitizer builds. The CI matrix and build cache result is not reproducibly archived with hashes and environment metadata, so reruns cannot be audited.
- **Fix:** Pin compiler and tool versions, cache by source hash, and run build, test, sanitizer, and regression jobs with timeouts. Archive a manifest with source hash, binary hash, seeds, and gate results, then replay from that manifest.
- **Metric target:** cold CI <= 10 min and 0 flaky reruns over 20 runs; 100% of runs emit replayable manifests and byte-identical reruns

## Required gates (run inside this worktree)

- `make clean && make -j4 all && make -j4 fast` (0 warnings, `-Werror`)
- `make -j4 test` (100% pass)
- `make -j4 san` (ASan + UBSan + LSan, 0 leaks, 0 UB)
- `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` (100% pass)
- `python3 scripts/wubu_gap_orchestrator.py --self-test`

Commit cleanly on your branch. Do not push. Do not rewrite history.
