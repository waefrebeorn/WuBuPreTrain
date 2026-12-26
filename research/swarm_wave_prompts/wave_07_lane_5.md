# WuBu Swarm Wave Lane wave_07_lane_5

Wave: `wave_07`  |  Lane: 5  |  Priority mix: {"P0": 8, "P1": 2, "P2": 0}

## File locks (exclusive, conflict-free)

You may ONLY modify these paths:

- `src/wubu_byte_patch.c`

Do NOT edit `Makefile`, `src/wubu_main.c`, `include/wubu_model.h`, or
`scripts/wubu_regression_eval.sh` unless that exact path is listed above.
Shared integration files are reserved for the lane that owns them in this wave;
cross-lane edits are the #1 cause of merge conflicts and are forbidden here.

## Gaps assigned to this lane

### GAP-0081 (P0, original wave 1)

- **File:** `src/wubu_byte_patch.c`
- **Weakness:** Byte-patch planning uses scalar byte-by-byte scans and recomputes entropy tables per document without chunked vectorization. Boundary coverage for wubu_byte_patch_plan_build, wubu_byte_patch_entropy_observe, wubu_byte_patch_hash_embedding is missing for empty, singleton, unaligned, non-multiple-width, and capacity-limit inputs.
- **Fix:** Add a blockwise byte histogram and entropy scanner plus preallocated workspace for batched patch planning. Add explicit boundary cases and scalar fallbacks for each edge shape, returning deterministic error codes.
- **Metric target:** >= 1.5 GB/s byte-patch planning throughput and <= 1% boundary diff vs scalar; all 1,000 boundary and fuzz lengths handled with 0 memory faults and 100% pass

### GAP-0082 (P0, original wave 1)

- **File:** `src/wubu_byte_patch.c`
- **Weakness:** Byte-patch planning uses scalar byte-by-byte scans and recomputes entropy tables per document without chunked vectorization. No finite-value, norm, or epsilon guard exists around wubu_byte_patch_plan_build, wubu_byte_patch_entropy_observe, wubu_byte_patch_hash_embedding at curvature and scale extremes, so NaN/Inf can propagate silently.
- **Fix:** Add a blockwise byte histogram and entropy scanner plus preallocated workspace for batched patch planning. Add finite checks, config-derived norm clamps, epsilon floors, and early structured errors.
- **Metric target:** >= 1.5 GB/s byte-patch planning throughput and <= 1% boundary diff vs scalar; 0 NaN/Inf over 10,000 randomized extreme-scale inputs and max_bn2 <= 0.999

### GAP-0281 (P0, original wave 1)

- **File:** `src/wubu_byte_patch.c`
- **Weakness:** Byte-patch boundary rules combine UTF-8, code, RGB, and entropy heuristics without a learnable policy or rollback-safe plan validation. Boundary coverage for wubu_byte_patch_plan_build, wubu_byte_patch_boundary_allowed, wubu_byte_patch_plan_validate is missing for empty, singleton, unaligned, non-multiple-width, and capacity-limit inputs.
- **Fix:** Make boundary weights learnable from patch supervision and verify plan monotonicity before commit. Add explicit boundary cases and scalar fallbacks for each edge shape, returning deterministic error codes.
- **Metric target:** 100% valid monotonic plans on a 10k-document fuzz corpus and <= 1% BPC regression; all 1,000 boundary and fuzz lengths handled with 0 memory faults and 100% pass

### GAP-0282 (P0, original wave 1)

- **File:** `src/wubu_byte_patch.c`
- **Weakness:** Byte-patch boundary rules combine UTF-8, code, RGB, and entropy heuristics without a learnable policy or rollback-safe plan validation. No finite-value, norm, or epsilon guard exists around wubu_byte_patch_plan_build, wubu_byte_patch_boundary_allowed, wubu_byte_patch_plan_validate at curvature and scale extremes, so NaN/Inf can propagate silently.
- **Fix:** Make boundary weights learnable from patch supervision and verify plan monotonicity before commit. Add finite checks, config-derived norm clamps, epsilon floors, and early structured errors.
- **Metric target:** 100% valid monotonic plans on a 10k-document fuzz corpus and <= 1% BPC regression; 0 NaN/Inf over 10,000 randomized extreme-scale inputs and max_bn2 <= 0.999

### GAP-0083 (P0, original wave 2)

- **File:** `src/wubu_byte_patch.c`
- **Weakness:** Byte-patch planning uses scalar byte-by-byte scans and recomputes entropy tables per document without chunked vectorization. There is no independent differential or brute-force oracle for wubu_byte_patch_plan_build, wubu_byte_patch_entropy_observe, wubu_byte_patch_hash_embedding, so silent drift from the reference math is undetected.
- **Fix:** Add a blockwise byte histogram and entropy scanner plus preallocated workspace for batched patch planning. Add finite-difference or brute-force reference tests for wubu_byte_patch_plan_build, wubu_byte_patch_entropy_observe, wubu_byte_patch_hash_embedding over multiple seeds with tolerance assertions.
- **Metric target:** >= 1.5 GB/s byte-patch planning throughput and <= 1% boundary diff vs scalar; max relative error <= 1e-4 for numeric paths and exact match 100% for discrete paths

### GAP-0084 (P0, original wave 2)

- **File:** `src/wubu_byte_patch.c`
- **Weakness:** Byte-patch planning uses scalar byte-by-byte scans and recomputes entropy tables per document without chunked vectorization. No deterministic malformed-input fuzz or regression fixture is wired into the gate for wubu_byte_patch_plan_build, wubu_byte_patch_entropy_observe, wubu_byte_patch_hash_embedding.
- **Fix:** Add a blockwise byte histogram and entropy scanner plus preallocated workspace for batched patch planning. Add a deterministic fuzz corpus and fast regression fixture for wubu_byte_patch_plan_build, wubu_byte_patch_entropy_observe, wubu_byte_patch_hash_embedding to scripts/wubu_regression_eval.sh.
- **Metric target:** >= 1.5 GB/s byte-patch planning throughput and <= 1% boundary diff vs scalar; fuzz and regression gate 100% pass in <= 2 s per suite with 0 leaks or sanitizer findings

### GAP-0283 (P0, original wave 2)

- **File:** `src/wubu_byte_patch.c`
- **Weakness:** Byte-patch boundary rules combine UTF-8, code, RGB, and entropy heuristics without a learnable policy or rollback-safe plan validation. There is no independent differential or brute-force oracle for wubu_byte_patch_plan_build, wubu_byte_patch_boundary_allowed, wubu_byte_patch_plan_validate, so silent drift from the reference math is undetected.
- **Fix:** Make boundary weights learnable from patch supervision and verify plan monotonicity before commit. Add finite-difference or brute-force reference tests for wubu_byte_patch_plan_build, wubu_byte_patch_boundary_allowed, wubu_byte_patch_plan_validate over multiple seeds with tolerance assertions.
- **Metric target:** 100% valid monotonic plans on a 10k-document fuzz corpus and <= 1% BPC regression; max relative error <= 1e-4 for numeric paths and exact match 100% for discrete paths

### GAP-0284 (P0, original wave 2)

- **File:** `src/wubu_byte_patch.c`
- **Weakness:** Byte-patch boundary rules combine UTF-8, code, RGB, and entropy heuristics without a learnable policy or rollback-safe plan validation. No deterministic malformed-input fuzz or regression fixture is wired into the gate for wubu_byte_patch_plan_build, wubu_byte_patch_boundary_allowed, wubu_byte_patch_plan_validate.
- **Fix:** Make boundary weights learnable from patch supervision and verify plan monotonicity before commit. Add a deterministic fuzz corpus and fast regression fixture for wubu_byte_patch_plan_build, wubu_byte_patch_boundary_allowed, wubu_byte_patch_plan_validate to scripts/wubu_regression_eval.sh.
- **Metric target:** 100% valid monotonic plans on a 10k-document fuzz corpus and <= 1% BPC regression; fuzz and regression gate 100% pass in <= 2 s per suite with 0 leaks or sanitizer findings

### GAP-0085 (P1, original wave 3)

- **File:** `src/wubu_byte_patch.c`
- **Weakness:** Byte-patch planning uses scalar byte-by-byte scans and recomputes entropy tables per document without chunked vectorization. The wubu_byte_patch_plan_build, wubu_byte_patch_entropy_observe, wubu_byte_patch_hash_embedding hot path remains scalar with no runtime AVX2/AVX-512 dispatch or blocked reduction.
- **Fix:** Add a blockwise byte histogram and entropy scanner plus preallocated workspace for batched patch planning. Add AVX2 and AVX-512 kernels behind runtime ISA dispatch, keep a scalar oracle, and block loops for cache reuse.
- **Metric target:** >= 1.5 GB/s byte-patch planning throughput and <= 1% boundary diff vs scalar; >= 2.0x throughput vs current scalar path on a representative 4M-element workload

### GAP-0086 (P1, original wave 3)

- **File:** `src/wubu_byte_patch.c`
- **Weakness:** Byte-patch planning uses scalar byte-by-byte scans and recomputes entropy tables per document without chunked vectorization. The wubu_byte_patch_plan_build, wubu_byte_patch_entropy_observe, wubu_byte_patch_hash_embedding path repeatedly reads unpacked, unaligned buffers and allocates scratch per call, increasing cache misses and RSS.
- **Fix:** Add a blockwise byte histogram and entropy scanner plus preallocated workspace for batched patch planning. Pack operands into 64-byte-aligned tiled buffers, hoist invariants, and use caller-provided bounded scratch.
- **Metric target:** >= 1.5 GB/s byte-patch planning throughput and <= 1% boundary diff vs scalar; >= 30% lower peak RSS and >= 1.5x cache efficiency on a 4096-token batch

## Required gates (run inside this worktree)

- `make clean && make -j4 all && make -j4 fast` (0 warnings, `-Werror`)
- `make -j4 test` (100% pass)
- `make -j4 san` (ASan + UBSan + LSan, 0 leaks, 0 UB)
- `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` (100% pass)
- `python3 scripts/wubu_gap_orchestrator.py --self-test`

Commit cleanly on your branch. Do not push. Do not rewrite history.
