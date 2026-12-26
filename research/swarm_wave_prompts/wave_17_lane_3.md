# WuBu Swarm Wave Lane wave_17_lane_3

Wave: `wave_17`  |  Lane: 3  |  Priority mix: {"P0": 0, "P1": 6, "P2": 4}

## File locks (exclusive, conflict-free)

You may ONLY modify these paths:

- `src/wubu_byte_patch.c`

Do NOT edit `Makefile`, `src/wubu_main.c`, `include/wubu_model.h`, or
`scripts/wubu_regression_eval.sh` unless that exact path is listed above.
Shared integration files are reserved for the lane that owns them in this wave;
cross-lane edits are the #1 cause of merge conflicts and are forbidden here.

## Gaps assigned to this lane

### GAP-0285 (P1, original wave 3)

- **File:** `src/wubu_byte_patch.c`
- **Weakness:** Byte-patch boundary rules combine UTF-8, code, RGB, and entropy heuristics without a learnable policy or rollback-safe plan validation. The wubu_byte_patch_plan_build, wubu_byte_patch_boundary_allowed, wubu_byte_patch_plan_validate hot path remains scalar with no runtime AVX2/AVX-512 dispatch or blocked reduction.
- **Fix:** Make boundary weights learnable from patch supervision and verify plan monotonicity before commit. Add AVX2 and AVX-512 kernels behind runtime ISA dispatch, keep a scalar oracle, and block loops for cache reuse.
- **Metric target:** 100% valid monotonic plans on a 10k-document fuzz corpus and <= 1% BPC regression; >= 2.0x throughput vs current scalar path on a representative 4M-element workload

### GAP-0286 (P1, original wave 3)

- **File:** `src/wubu_byte_patch.c`
- **Weakness:** Byte-patch boundary rules combine UTF-8, code, RGB, and entropy heuristics without a learnable policy or rollback-safe plan validation. The wubu_byte_patch_plan_build, wubu_byte_patch_boundary_allowed, wubu_byte_patch_plan_validate path repeatedly reads unpacked, unaligned buffers and allocates scratch per call, increasing cache misses and RSS.
- **Fix:** Make boundary weights learnable from patch supervision and verify plan monotonicity before commit. Pack operands into 64-byte-aligned tiled buffers, hoist invariants, and use caller-provided bounded scratch.
- **Metric target:** 100% valid monotonic plans on a 10k-document fuzz corpus and <= 1% BPC regression; >= 30% lower peak RSS and >= 1.5x cache efficiency on a 4096-token batch

### GAP-0087 (P1, original wave 4)

- **File:** `src/wubu_byte_patch.c`
- **Weakness:** Byte-patch planning uses scalar byte-by-byte scans and recomputes entropy tables per document without chunked vectorization. Only an f32 path exists for wubu_byte_patch_plan_build, wubu_byte_patch_entropy_observe, wubu_byte_patch_hash_embedding; there is no error-bounded fp16/int8/ternary or compact-encoding variant for edge deployment.
- **Fix:** Add a blockwise byte histogram and entropy scanner plus preallocated workspace for batched patch planning. Add quantized or compact variants with per-row scales and measure error against the f32 or canonical oracle.
- **Metric target:** >= 1.5 GB/s byte-patch planning throughput and <= 1% boundary diff vs scalar; <= 2% relative error, 100% bit-exact roundtrip, and >= 1.5x throughput at reduced bytes

### GAP-0088 (P1, original wave 4)

- **File:** `src/wubu_byte_patch.c`
- **Weakness:** Byte-patch planning uses scalar byte-by-byte scans and recomputes entropy tables per document without chunked vectorization. Thresholds in wubu_byte_patch_plan_build, wubu_byte_patch_entropy_observe, wubu_byte_patch_hash_embedding are literal constants with no WuBuConfig field, CLI parsing, or range validation.
- **Fix:** Add a blockwise byte histogram and entropy scanner plus preallocated workspace for batched patch planning. Move every threshold into WuBuConfig, parse a CLI override, validate ranges, and include it in the config fingerprint.
- **Metric target:** >= 1.5 GB/s byte-patch planning throughput and <= 1% boundary diff vs scalar; 0 hardcoded thresholds in the audited path and 100% config/CLI roundtrip pass

### GAP-0287 (P1, original wave 4)

- **File:** `src/wubu_byte_patch.c`
- **Weakness:** Byte-patch boundary rules combine UTF-8, code, RGB, and entropy heuristics without a learnable policy or rollback-safe plan validation. Only an f32 path exists for wubu_byte_patch_plan_build, wubu_byte_patch_boundary_allowed, wubu_byte_patch_plan_validate; there is no error-bounded fp16/int8/ternary or compact-encoding variant for edge deployment.
- **Fix:** Make boundary weights learnable from patch supervision and verify plan monotonicity before commit. Add quantized or compact variants with per-row scales and measure error against the f32 or canonical oracle.
- **Metric target:** 100% valid monotonic plans on a 10k-document fuzz corpus and <= 1% BPC regression; <= 2% relative error, 100% bit-exact roundtrip, and >= 1.5x throughput at reduced bytes

### GAP-0288 (P1, original wave 4)

- **File:** `src/wubu_byte_patch.c`
- **Weakness:** Byte-patch boundary rules combine UTF-8, code, RGB, and entropy heuristics without a learnable policy or rollback-safe plan validation. Thresholds in wubu_byte_patch_plan_build, wubu_byte_patch_boundary_allowed, wubu_byte_patch_plan_validate are literal constants with no WuBuConfig field, CLI parsing, or range validation.
- **Fix:** Make boundary weights learnable from patch supervision and verify plan monotonicity before commit. Move every threshold into WuBuConfig, parse a CLI override, validate ranges, and include it in the config fingerprint.
- **Metric target:** 100% valid monotonic plans on a 10k-document fuzz corpus and <= 1% BPC regression; 0 hardcoded thresholds in the audited path and 100% config/CLI roundtrip pass

### GAP-0089 (P2, original wave 5)

- **File:** `src/wubu_byte_patch.c`
- **Weakness:** Byte-patch planning uses scalar byte-by-byte scans and recomputes entropy tables per document without chunked vectorization. The wubu_byte_patch_plan_build, wubu_byte_patch_entropy_observe, wubu_byte_patch_hash_embedding path emits no structured counters, so regressions in errors, cycles, or memory are invisible to scorecards.
- **Fix:** Add a blockwise byte histogram and entropy scanner plus preallocated workspace for batched patch planning. Emit per-call counters, timing, and error totals into the scorecard/history JSONL with bounded cardinality.
- **Metric target:** >= 1.5 GB/s byte-patch planning throughput and <= 1% boundary diff vs scalar; 100% required JSON fields populated with <= 1% runtime overhead

### GAP-0090 (P2, original wave 5)

- **File:** `src/wubu_byte_patch.c`
- **Weakness:** Byte-patch planning uses scalar byte-by-byte scans and recomputes entropy tables per document without chunked vectorization. State or configuration for wubu_byte_patch_plan_build, wubu_byte_patch_entropy_observe, wubu_byte_patch_hash_embedding is not serialized and replay-verified, preventing reproducible resume.
- **Fix:** Add a blockwise byte histogram and entropy scanner plus preallocated workspace for batched patch planning. Add a CRC-protected self-describing checkpoint section and replay identical inputs after reload.
- **Metric target:** >= 1.5 GB/s byte-patch planning throughput and <= 1% boundary diff vs scalar; 100% bit-exact state roundtrip and 100% corrupt-CRC rejection

### GAP-0289 (P2, original wave 5)

- **File:** `src/wubu_byte_patch.c`
- **Weakness:** Byte-patch boundary rules combine UTF-8, code, RGB, and entropy heuristics without a learnable policy or rollback-safe plan validation. The wubu_byte_patch_plan_build, wubu_byte_patch_boundary_allowed, wubu_byte_patch_plan_validate path emits no structured counters, so regressions in errors, cycles, or memory are invisible to scorecards.
- **Fix:** Make boundary weights learnable from patch supervision and verify plan monotonicity before commit. Emit per-call counters, timing, and error totals into the scorecard/history JSONL with bounded cardinality.
- **Metric target:** 100% valid monotonic plans on a 10k-document fuzz corpus and <= 1% BPC regression; 100% required JSON fields populated with <= 1% runtime overhead

### GAP-0290 (P2, original wave 5)

- **File:** `src/wubu_byte_patch.c`
- **Weakness:** Byte-patch boundary rules combine UTF-8, code, RGB, and entropy heuristics without a learnable policy or rollback-safe plan validation. State or configuration for wubu_byte_patch_plan_build, wubu_byte_patch_boundary_allowed, wubu_byte_patch_plan_validate is not serialized and replay-verified, preventing reproducible resume.
- **Fix:** Make boundary weights learnable from patch supervision and verify plan monotonicity before commit. Add a CRC-protected self-describing checkpoint section and replay identical inputs after reload.
- **Metric target:** 100% valid monotonic plans on a 10k-document fuzz corpus and <= 1% BPC regression; 100% bit-exact state roundtrip and 100% corrupt-CRC rejection

## Required gates (run inside this worktree)

- `make clean && make -j4 all && make -j4 fast` (0 warnings, `-Werror`)
- `make -j4 test` (100% pass)
- `make -j4 san` (ASan + UBSan + LSan, 0 leaks, 0 UB)
- `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` (100% pass)
- `python3 scripts/wubu_gap_orchestrator.py --self-test`

Commit cleanly on your branch. Do not push. Do not rewrite history.
