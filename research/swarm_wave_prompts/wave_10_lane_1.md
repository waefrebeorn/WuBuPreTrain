# WuBu Swarm Wave Lane wave_10_lane_1

Wave: `wave_10`  |  Lane: 1  |  Priority mix: {"P0": 4, "P1": 4, "P2": 2}

## File locks (exclusive, conflict-free)

You may ONLY modify these paths:

- `docs/LIVE_QWEN_BASELINE.md`
- `docs/QWEN_AND_FRONTIER_STANDARDS.md`

Do NOT edit `Makefile`, `src/wubu_main.c`, `include/wubu_model.h`, or
`scripts/wubu_regression_eval.sh` unless that exact path is listed above.
Shared integration files are reserved for the lane that owns them in this wave;
cross-lane edits are the #1 cause of merge conflicts and are forbidden here.

## Gaps assigned to this lane

### GAP-0981 (P0, original wave 1)

- **File:** `docs/LIVE_QWEN_BASELINE.md, docs/QWEN_AND_FRONTIER_STANDARDS.md`
- **Weakness:** Baseline tables place offline fallback rows beside live rows, and gaps to Qwen3 are not regenerated from recorded artifacts. Boundary coverage for measured baseline tables and frontier standards is missing for empty, singleton, unaligned, non-multiple-width, and capacity-limit inputs.
- **Fix:** Generate tables from recorded JSON with provenance columns and fail when measured artifacts are stale. Add explicit boundary cases and scalar fallbacks for each edge shape, returning deterministic error codes.
- **Metric target:** 100% of table cells trace to a JSON artifact and 0 unlabeled offline cells; all 1,000 boundary and fuzz lengths handled with 0 memory faults and 100% pass

### GAP-0982 (P0, original wave 1)

- **File:** `docs/LIVE_QWEN_BASELINE.md, docs/QWEN_AND_FRONTIER_STANDARDS.md`
- **Weakness:** Baseline tables place offline fallback rows beside live rows, and gaps to Qwen3 are not regenerated from recorded artifacts. The measured baseline tables and frontier standards path has no guard for empty artifacts, missing keys, non-finite metrics, or corrupted JSON, so CI can pass on malformed data.
- **Fix:** Generate tables from recorded JSON with provenance columns and fail when measured artifacts are stale. Validate schemas and finite metrics, fail closed on missing artifacts, and return structured errors.
- **Metric target:** 100% of table cells trace to a JSON artifact and 0 unlabeled offline cells; 100% malformed-fixture rejection and 0 false passes

### GAP-0983 (P0, original wave 2)

- **File:** `docs/LIVE_QWEN_BASELINE.md, docs/QWEN_AND_FRONTIER_STANDARDS.md`
- **Weakness:** Baseline tables place offline fallback rows beside live rows, and gaps to Qwen3 are not regenerated from recorded artifacts. There is no independent differential or brute-force oracle for measured baseline tables and frontier standards, so silent drift from the reference math is undetected.
- **Fix:** Generate tables from recorded JSON with provenance columns and fail when measured artifacts are stale. Add finite-difference or brute-force reference tests for measured baseline tables and frontier standards over multiple seeds with tolerance assertions.
- **Metric target:** 100% of table cells trace to a JSON artifact and 0 unlabeled offline cells; max relative error <= 1e-4 for numeric paths and exact match 100% for discrete paths

### GAP-0984 (P0, original wave 2)

- **File:** `docs/LIVE_QWEN_BASELINE.md, docs/QWEN_AND_FRONTIER_STANDARDS.md`
- **Weakness:** Baseline tables place offline fallback rows beside live rows, and gaps to Qwen3 are not regenerated from recorded artifacts. No deterministic malformed-input fuzz or regression fixture is wired into the gate for measured baseline tables and frontier standards.
- **Fix:** Generate tables from recorded JSON with provenance columns and fail when measured artifacts are stale. Add a deterministic fuzz corpus and fast regression fixture for measured baseline tables and frontier standards to scripts/wubu_regression_eval.sh.
- **Metric target:** 100% of table cells trace to a JSON artifact and 0 unlabeled offline cells; fuzz and regression gate 100% pass in <= 2 s per suite with 0 leaks or sanitizer findings

### GAP-0985 (P1, original wave 3)

- **File:** `docs/LIVE_QWEN_BASELINE.md, docs/QWEN_AND_FRONTIER_STANDARDS.md`
- **Weakness:** Baseline tables place offline fallback rows beside live rows, and gaps to Qwen3 are not regenerated from recorded artifacts. The measured baseline tables and frontier standards path runs serially and has no parallel or cached execution mode with a measured scaling curve.
- **Fix:** Generate tables from recorded JSON with provenance columns and fail when measured artifacts are stale. Add parallel or cached execution, benchmark scaling across worker counts, and keep deterministic output ordering.
- **Metric target:** 100% of table cells trace to a JSON artifact and 0 unlabeled offline cells; >= 2.0x wall-clock speedup on 4 cores with identical outputs

### GAP-0986 (P1, original wave 3)

- **File:** `docs/LIVE_QWEN_BASELINE.md, docs/QWEN_AND_FRONTIER_STANDARDS.md`
- **Weakness:** Baseline tables place offline fallback rows beside live rows, and gaps to Qwen3 are not regenerated from recorded artifacts. Memory and disk footprint of measured baseline tables and frontier standards is not bounded or measured, so large reports and logs can exhaust CI runners.
- **Fix:** Generate tables from recorded JSON with provenance columns and fail when measured artifacts are stale. Report and bound artifact size, stream large JSON, and enforce a disk budget.
- **Metric target:** 100% of table cells trace to a JSON artifact and 0 unlabeled offline cells; <= 50 MB artifact footprint and <= 5% overhead on a 1 GB checkpoint

### GAP-0987 (P1, original wave 4)

- **File:** `docs/LIVE_QWEN_BASELINE.md, docs/QWEN_AND_FRONTIER_STANDARDS.md`
- **Weakness:** Baseline tables place offline fallback rows beside live rows, and gaps to Qwen3 are not regenerated from recorded artifacts. The measured baseline tables and frontier standards output has no compact machine-readable form, forcing verbose text logs and fragile parsing.
- **Fix:** Generate tables from recorded JSON with provenance columns and fail when measured artifacts are stale. Add compact JSON/JSONL output with schema validation and a stable summary digest.
- **Metric target:** 100% of table cells trace to a JSON artifact and 0 unlabeled offline cells; 100% schema-valid outputs and >= 3x smaller artifact size

### GAP-0988 (P1, original wave 4)

- **File:** `docs/LIVE_QWEN_BASELINE.md, docs/QWEN_AND_FRONTIER_STANDARDS.md`
- **Weakness:** Baseline tables place offline fallback rows beside live rows, and gaps to Qwen3 are not regenerated from recorded artifacts. Thresholds in measured baseline tables and frontier standards are literal constants with no WuBuConfig field, CLI parsing, or range validation.
- **Fix:** Generate tables from recorded JSON with provenance columns and fail when measured artifacts are stale. Move every threshold into WuBuConfig, parse a CLI override, validate ranges, and include it in the config fingerprint.
- **Metric target:** 100% of table cells trace to a JSON artifact and 0 unlabeled offline cells; 0 hardcoded thresholds in the audited path and 100% config/CLI roundtrip pass

### GAP-0989 (P2, original wave 5)

- **File:** `docs/LIVE_QWEN_BASELINE.md, docs/QWEN_AND_FRONTIER_STANDARDS.md`
- **Weakness:** Baseline tables place offline fallback rows beside live rows, and gaps to Qwen3 are not regenerated from recorded artifacts. The measured baseline tables and frontier standards path emits no structured counters, so regressions in errors, cycles, or memory are invisible to scorecards.
- **Fix:** Generate tables from recorded JSON with provenance columns and fail when measured artifacts are stale. Emit per-call counters, timing, and error totals into the scorecard/history JSONL with bounded cardinality.
- **Metric target:** 100% of table cells trace to a JSON artifact and 0 unlabeled offline cells; 100% required JSON fields populated with <= 1% runtime overhead

### GAP-0990 (P2, original wave 5)

- **File:** `docs/LIVE_QWEN_BASELINE.md, docs/QWEN_AND_FRONTIER_STANDARDS.md`
- **Weakness:** Baseline tables place offline fallback rows beside live rows, and gaps to Qwen3 are not regenerated from recorded artifacts. The measured baseline tables and frontier standards result is not reproducibly archived with hashes and environment metadata, so reruns cannot be audited.
- **Fix:** Generate tables from recorded JSON with provenance columns and fail when measured artifacts are stale. Archive a manifest with source hash, binary hash, seeds, and gate results, then replay from that manifest.
- **Metric target:** 100% of table cells trace to a JSON artifact and 0 unlabeled offline cells; 100% of runs emit replayable manifests and byte-identical reruns

## Required gates (run inside this worktree)

- `make clean && make -j4 all && make -j4 fast` (0 warnings, `-Werror`)
- `make -j4 test` (100% pass)
- `make -j4 san` (ASan + UBSan + LSan, 0 leaks, 0 UB)
- `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` (100% pass)
- `python3 scripts/wubu_gap_orchestrator.py --self-test`

Commit cleanly on your branch. Do not push. Do not rewrite history.
