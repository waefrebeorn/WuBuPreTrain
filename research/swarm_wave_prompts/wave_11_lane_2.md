# WuBu Swarm Wave Lane wave_11_lane_2

Wave: `wave_11`  |  Lane: 2  |  Priority mix: {"P0": 4, "P1": 4, "P2": 2}

## File locks (exclusive, conflict-free)

You may ONLY modify these paths:

- `src/wubu_bench.c`

Do NOT edit `Makefile`, `src/wubu_main.c`, `include/wubu_model.h`, or
`scripts/wubu_regression_eval.sh` unless that exact path is listed above.
Shared integration files are reserved for the lane that owns them in this wave;
cross-lane edits are the #1 cause of merge conflicts and are forbidden here.

## Gaps assigned to this lane

### GAP-0991 (P0, original wave 1)

- **File:** `src/wubu_bench.c`
- **Weakness:** Microbenchmarks measure GEMM, tree hierarchy, and TinyShakespeare in one process with no warmup control, variance reporting, or hardware metadata. Boundary coverage for wubu_bench_gemm, wubu_bench_tree_hierarchy, wubu_bench_tinyshakespeare is missing for empty, singleton, unaligned, non-multiple-width, and capacity-limit inputs.
- **Fix:** Add warmup and iteration controls, coefficient-of-variation checks, and CPU/ISA metadata to every result. Add explicit boundary cases and scalar fallbacks for each edge shape, returning deterministic error codes.
- **Metric target:** all benchmarks report p50, p95, and CV and reject CV > 5%; all 1,000 boundary and fuzz lengths handled with 0 memory faults and 100% pass

### GAP-0992 (P0, original wave 1)

- **File:** `src/wubu_bench.c`
- **Weakness:** Microbenchmarks measure GEMM, tree hierarchy, and TinyShakespeare in one process with no warmup control, variance reporting, or hardware metadata. The wubu_bench_gemm, wubu_bench_tree_hierarchy, wubu_bench_tinyshakespeare path has no guard for empty artifacts, missing keys, non-finite metrics, or corrupted JSON, so CI can pass on malformed data.
- **Fix:** Add warmup and iteration controls, coefficient-of-variation checks, and CPU/ISA metadata to every result. Validate schemas and finite metrics, fail closed on missing artifacts, and return structured errors.
- **Metric target:** all benchmarks report p50, p95, and CV and reject CV > 5%; 100% malformed-fixture rejection and 0 false passes

### GAP-0993 (P0, original wave 2)

- **File:** `src/wubu_bench.c`
- **Weakness:** Microbenchmarks measure GEMM, tree hierarchy, and TinyShakespeare in one process with no warmup control, variance reporting, or hardware metadata. There is no independent differential or brute-force oracle for wubu_bench_gemm, wubu_bench_tree_hierarchy, wubu_bench_tinyshakespeare, so silent drift from the reference math is undetected.
- **Fix:** Add warmup and iteration controls, coefficient-of-variation checks, and CPU/ISA metadata to every result. Add finite-difference or brute-force reference tests for wubu_bench_gemm, wubu_bench_tree_hierarchy, wubu_bench_tinyshakespeare over multiple seeds with tolerance assertions.
- **Metric target:** all benchmarks report p50, p95, and CV and reject CV > 5%; max relative error <= 1e-4 for numeric paths and exact match 100% for discrete paths

### GAP-0994 (P0, original wave 2)

- **File:** `src/wubu_bench.c`
- **Weakness:** Microbenchmarks measure GEMM, tree hierarchy, and TinyShakespeare in one process with no warmup control, variance reporting, or hardware metadata. No deterministic malformed-input fuzz or regression fixture is wired into the gate for wubu_bench_gemm, wubu_bench_tree_hierarchy, wubu_bench_tinyshakespeare.
- **Fix:** Add warmup and iteration controls, coefficient-of-variation checks, and CPU/ISA metadata to every result. Add a deterministic fuzz corpus and fast regression fixture for wubu_bench_gemm, wubu_bench_tree_hierarchy, wubu_bench_tinyshakespeare to scripts/wubu_regression_eval.sh.
- **Metric target:** all benchmarks report p50, p95, and CV and reject CV > 5%; fuzz and regression gate 100% pass in <= 2 s per suite with 0 leaks or sanitizer findings

### GAP-0995 (P1, original wave 3)

- **File:** `src/wubu_bench.c`
- **Weakness:** Microbenchmarks measure GEMM, tree hierarchy, and TinyShakespeare in one process with no warmup control, variance reporting, or hardware metadata. The wubu_bench_gemm, wubu_bench_tree_hierarchy, wubu_bench_tinyshakespeare path runs serially and has no parallel or cached execution mode with a measured scaling curve.
- **Fix:** Add warmup and iteration controls, coefficient-of-variation checks, and CPU/ISA metadata to every result. Add parallel or cached execution, benchmark scaling across worker counts, and keep deterministic output ordering.
- **Metric target:** all benchmarks report p50, p95, and CV and reject CV > 5%; >= 2.0x wall-clock speedup on 4 cores with identical outputs

### GAP-0996 (P1, original wave 3)

- **File:** `src/wubu_bench.c`
- **Weakness:** Microbenchmarks measure GEMM, tree hierarchy, and TinyShakespeare in one process with no warmup control, variance reporting, or hardware metadata. Memory and disk footprint of wubu_bench_gemm, wubu_bench_tree_hierarchy, wubu_bench_tinyshakespeare is not bounded or measured, so large reports and logs can exhaust CI runners.
- **Fix:** Add warmup and iteration controls, coefficient-of-variation checks, and CPU/ISA metadata to every result. Report and bound artifact size, stream large JSON, and enforce a disk budget.
- **Metric target:** all benchmarks report p50, p95, and CV and reject CV > 5%; <= 50 MB artifact footprint and <= 5% overhead on a 1 GB checkpoint

### GAP-0997 (P1, original wave 4)

- **File:** `src/wubu_bench.c`
- **Weakness:** Microbenchmarks measure GEMM, tree hierarchy, and TinyShakespeare in one process with no warmup control, variance reporting, or hardware metadata. The wubu_bench_gemm, wubu_bench_tree_hierarchy, wubu_bench_tinyshakespeare output has no compact machine-readable form, forcing verbose text logs and fragile parsing.
- **Fix:** Add warmup and iteration controls, coefficient-of-variation checks, and CPU/ISA metadata to every result. Add compact JSON/JSONL output with schema validation and a stable summary digest.
- **Metric target:** all benchmarks report p50, p95, and CV and reject CV > 5%; 100% schema-valid outputs and >= 3x smaller artifact size

### GAP-0998 (P1, original wave 4)

- **File:** `src/wubu_bench.c`
- **Weakness:** Microbenchmarks measure GEMM, tree hierarchy, and TinyShakespeare in one process with no warmup control, variance reporting, or hardware metadata. Thresholds in wubu_bench_gemm, wubu_bench_tree_hierarchy, wubu_bench_tinyshakespeare are literal constants with no WuBuConfig field, CLI parsing, or range validation.
- **Fix:** Add warmup and iteration controls, coefficient-of-variation checks, and CPU/ISA metadata to every result. Move every threshold into WuBuConfig, parse a CLI override, validate ranges, and include it in the config fingerprint.
- **Metric target:** all benchmarks report p50, p95, and CV and reject CV > 5%; 0 hardcoded thresholds in the audited path and 100% config/CLI roundtrip pass

### GAP-0999 (P2, original wave 5)

- **File:** `src/wubu_bench.c`
- **Weakness:** Microbenchmarks measure GEMM, tree hierarchy, and TinyShakespeare in one process with no warmup control, variance reporting, or hardware metadata. The wubu_bench_gemm, wubu_bench_tree_hierarchy, wubu_bench_tinyshakespeare path emits no structured counters, so regressions in errors, cycles, or memory are invisible to scorecards.
- **Fix:** Add warmup and iteration controls, coefficient-of-variation checks, and CPU/ISA metadata to every result. Emit per-call counters, timing, and error totals into the scorecard/history JSONL with bounded cardinality.
- **Metric target:** all benchmarks report p50, p95, and CV and reject CV > 5%; 100% required JSON fields populated with <= 1% runtime overhead

### GAP-1000 (P2, original wave 5)

- **File:** `src/wubu_bench.c`
- **Weakness:** Microbenchmarks measure GEMM, tree hierarchy, and TinyShakespeare in one process with no warmup control, variance reporting, or hardware metadata. The wubu_bench_gemm, wubu_bench_tree_hierarchy, wubu_bench_tinyshakespeare result is not reproducibly archived with hashes and environment metadata, so reruns cannot be audited.
- **Fix:** Add warmup and iteration controls, coefficient-of-variation checks, and CPU/ISA metadata to every result. Archive a manifest with source hash, binary hash, seeds, and gate results, then replay from that manifest.
- **Metric target:** all benchmarks report p50, p95, and CV and reject CV > 5%; 100% of runs emit replayable manifests and byte-identical reruns

## Required gates (run inside this worktree)

- `make clean && make -j4 all && make -j4 fast` (0 warnings, `-Werror`)
- `make -j4 test` (100% pass)
- `make -j4 san` (ASan + UBSan + LSan, 0 leaks, 0 UB)
- `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` (100% pass)
- `python3 scripts/wubu_gap_orchestrator.py --self-test`

Commit cleanly on your branch. Do not push. Do not rewrite history.
