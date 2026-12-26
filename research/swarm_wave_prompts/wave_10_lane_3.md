# WuBu Swarm Wave Lane wave_10_lane_3

Wave: `wave_10`  |  Lane: 3  |  Priority mix: {"P0": 4, "P1": 4, "P2": 2}

## File locks (exclusive, conflict-free)

You may ONLY modify these paths:

- `scripts/eval_scorecard.py`

Do NOT edit `Makefile`, `src/wubu_main.c`, `include/wubu_model.h`, or
`scripts/wubu_regression_eval.sh` unless that exact path is listed above.
Shared integration files are reserved for the lane that owns them in this wave;
cross-lane edits are the #1 cause of merge conflicts and are forbidden here.

## Gaps assigned to this lane

### GAP-0921 (P0, original wave 1)

- **File:** `scripts/eval_scorecard.py`
- **Weakness:** Scorecard intervals use Wilson CI for accuracy only and do not adjust for multiple comparisons, item-level contamination, or domain mix. Boundary coverage for scorecard aggregation, Wilson CI, contamination, domain BPC is missing for empty, singleton, unaligned, non-multiple-width, and capacity-limit inputs.
- **Fix:** Add multiple-comparison correction, per-item contamination flags, and stratified domain weighting. Add explicit boundary cases and scalar fallbacks for each edge shape, returning deterministic error codes.
- **Metric target:** 100% benchmark rows report n, CI95, source, contamination status, and composition; all 1,000 boundary and fuzz lengths handled with 0 memory faults and 100% pass

### GAP-0922 (P0, original wave 1)

- **File:** `scripts/eval_scorecard.py`
- **Weakness:** Scorecard intervals use Wilson CI for accuracy only and do not adjust for multiple comparisons, item-level contamination, or domain mix. The scorecard aggregation, Wilson CI, contamination, domain BPC path has no guard for empty artifacts, missing keys, non-finite metrics, or corrupted JSON, so CI can pass on malformed data.
- **Fix:** Add multiple-comparison correction, per-item contamination flags, and stratified domain weighting. Validate schemas and finite metrics, fail closed on missing artifacts, and return structured errors.
- **Metric target:** 100% benchmark rows report n, CI95, source, contamination status, and composition; 100% malformed-fixture rejection and 0 false passes

### GAP-0923 (P0, original wave 2)

- **File:** `scripts/eval_scorecard.py`
- **Weakness:** Scorecard intervals use Wilson CI for accuracy only and do not adjust for multiple comparisons, item-level contamination, or domain mix. There is no independent differential or brute-force oracle for scorecard aggregation, Wilson CI, contamination, domain BPC, so silent drift from the reference math is undetected.
- **Fix:** Add multiple-comparison correction, per-item contamination flags, and stratified domain weighting. Add finite-difference or brute-force reference tests for scorecard aggregation, Wilson CI, contamination, domain BPC over multiple seeds with tolerance assertions.
- **Metric target:** 100% benchmark rows report n, CI95, source, contamination status, and composition; max relative error <= 1e-4 for numeric paths and exact match 100% for discrete paths

### GAP-0924 (P0, original wave 2)

- **File:** `scripts/eval_scorecard.py`
- **Weakness:** Scorecard intervals use Wilson CI for accuracy only and do not adjust for multiple comparisons, item-level contamination, or domain mix. No deterministic malformed-input fuzz or regression fixture is wired into the gate for scorecard aggregation, Wilson CI, contamination, domain BPC.
- **Fix:** Add multiple-comparison correction, per-item contamination flags, and stratified domain weighting. Add a deterministic fuzz corpus and fast regression fixture for scorecard aggregation, Wilson CI, contamination, domain BPC to scripts/wubu_regression_eval.sh.
- **Metric target:** 100% benchmark rows report n, CI95, source, contamination status, and composition; fuzz and regression gate 100% pass in <= 2 s per suite with 0 leaks or sanitizer findings

### GAP-0925 (P1, original wave 3)

- **File:** `scripts/eval_scorecard.py`
- **Weakness:** Scorecard intervals use Wilson CI for accuracy only and do not adjust for multiple comparisons, item-level contamination, or domain mix. The scorecard aggregation, Wilson CI, contamination, domain BPC path runs serially and has no parallel or cached execution mode with a measured scaling curve.
- **Fix:** Add multiple-comparison correction, per-item contamination flags, and stratified domain weighting. Add parallel or cached execution, benchmark scaling across worker counts, and keep deterministic output ordering.
- **Metric target:** 100% benchmark rows report n, CI95, source, contamination status, and composition; >= 2.0x wall-clock speedup on 4 cores with identical outputs

### GAP-0926 (P1, original wave 3)

- **File:** `scripts/eval_scorecard.py`
- **Weakness:** Scorecard intervals use Wilson CI for accuracy only and do not adjust for multiple comparisons, item-level contamination, or domain mix. Memory and disk footprint of scorecard aggregation, Wilson CI, contamination, domain BPC is not bounded or measured, so large reports and logs can exhaust CI runners.
- **Fix:** Add multiple-comparison correction, per-item contamination flags, and stratified domain weighting. Report and bound artifact size, stream large JSON, and enforce a disk budget.
- **Metric target:** 100% benchmark rows report n, CI95, source, contamination status, and composition; <= 50 MB artifact footprint and <= 5% overhead on a 1 GB checkpoint

### GAP-0927 (P1, original wave 4)

- **File:** `scripts/eval_scorecard.py`
- **Weakness:** Scorecard intervals use Wilson CI for accuracy only and do not adjust for multiple comparisons, item-level contamination, or domain mix. The scorecard aggregation, Wilson CI, contamination, domain BPC output has no compact machine-readable form, forcing verbose text logs and fragile parsing.
- **Fix:** Add multiple-comparison correction, per-item contamination flags, and stratified domain weighting. Add compact JSON/JSONL output with schema validation and a stable summary digest.
- **Metric target:** 100% benchmark rows report n, CI95, source, contamination status, and composition; 100% schema-valid outputs and >= 3x smaller artifact size

### GAP-0928 (P1, original wave 4)

- **File:** `scripts/eval_scorecard.py`
- **Weakness:** Scorecard intervals use Wilson CI for accuracy only and do not adjust for multiple comparisons, item-level contamination, or domain mix. Thresholds in scorecard aggregation, Wilson CI, contamination, domain BPC are literal constants with no WuBuConfig field, CLI parsing, or range validation.
- **Fix:** Add multiple-comparison correction, per-item contamination flags, and stratified domain weighting. Move every threshold into WuBuConfig, parse a CLI override, validate ranges, and include it in the config fingerprint.
- **Metric target:** 100% benchmark rows report n, CI95, source, contamination status, and composition; 0 hardcoded thresholds in the audited path and 100% config/CLI roundtrip pass

### GAP-0929 (P2, original wave 5)

- **File:** `scripts/eval_scorecard.py`
- **Weakness:** Scorecard intervals use Wilson CI for accuracy only and do not adjust for multiple comparisons, item-level contamination, or domain mix. The scorecard aggregation, Wilson CI, contamination, domain BPC path emits no structured counters, so regressions in errors, cycles, or memory are invisible to scorecards.
- **Fix:** Add multiple-comparison correction, per-item contamination flags, and stratified domain weighting. Emit per-call counters, timing, and error totals into the scorecard/history JSONL with bounded cardinality.
- **Metric target:** 100% benchmark rows report n, CI95, source, contamination status, and composition; 100% required JSON fields populated with <= 1% runtime overhead

### GAP-0930 (P2, original wave 5)

- **File:** `scripts/eval_scorecard.py`
- **Weakness:** Scorecard intervals use Wilson CI for accuracy only and do not adjust for multiple comparisons, item-level contamination, or domain mix. The scorecard aggregation, Wilson CI, contamination, domain BPC result is not reproducibly archived with hashes and environment metadata, so reruns cannot be audited.
- **Fix:** Add multiple-comparison correction, per-item contamination flags, and stratified domain weighting. Archive a manifest with source hash, binary hash, seeds, and gate results, then replay from that manifest.
- **Metric target:** 100% benchmark rows report n, CI95, source, contamination status, and composition; 100% of runs emit replayable manifests and byte-identical reruns

## Related Devil's Advocacy charges

  - D01 [CONFIRMED_WEAKNESS] Replace the 5-sentence template bank in _make_haystack_text with a seeded high-entropy corpus; Gate S requires unique-5-gram >= 0.30 and gzip ratio >= 0.25 before a haystack may back a reported score. (evidence: scripts/eval_scorecard.py)
  - D02 [CONFIRMED_WEAKNESS] Thread args.niah_probe_bytes / args.niah_depths / args.niah_needles through _evaluate_benchmark into _load_items; the Gate S honesty auditor now flags declared-but-unused argparse flags. (evidence: scripts/eval_scorecard.py)
  - D03 [NEEDS_STRONGER_GATE] Add a paged/evicted depth bucket to the NIAH harness and fail Gate S if resident accuracy collapses vs paged recall or the depth gap exceeds 50pp. (evidence: scripts/eval_scorecard.py)
  - D04 [NEEDS_STRONGER_GATE] Have eval_scorecard record peak RSS via /usr/bin/time -v or resource.getrusage alongside accuracy and the retained KV budget. (evidence: scripts/eval_scorecard.py)
  - D07 [CONFIRMED_WEAKNESS] Remove the dead flags or thread them into the pipeline; Gate S now flags declared-but-unused argparse options. (evidence: scripts/eval_scorecard.py)

## Required gates (run inside this worktree)

- `make clean && make -j4 all && make -j4 fast` (0 warnings, `-Werror`)
- `make -j4 test` (100% pass)
- `make -j4 san` (ASan + UBSan + LSan, 0 leaks, 0 UB)
- `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` (100% pass)
- `python3 scripts/wubu_gap_orchestrator.py --self-test`

Commit cleanly on your branch. Do not push. Do not rewrite history.
