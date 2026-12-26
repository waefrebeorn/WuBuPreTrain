# WuBu Swarm Wave Lane wave_08_lane_3

Wave: `wave_08`  |  Lane: 3  |  Priority mix: {"P0": 2, "P1": 8, "P2": 0}

## File locks (exclusive, conflict-free)

You may ONLY modify these paths:

- `src/wubu_kvfs.c`

Do NOT edit `Makefile`, `src/wubu_main.c`, `include/wubu_model.h`, or
`scripts/wubu_regression_eval.sh` unless that exact path is listed above.
Shared integration files are reserved for the lane that owns them in this wave;
cross-lane edits are the #1 cause of merge conflicts and are forbidden here.

## Gaps assigned to this lane

### GAP-0683 (P0, original wave 2)

- **File:** `src/wubu_kvfs.c`
- **Weakness:** Episodic state update helpers are exposed separately with no unified episodic memory policy, decay schedule, or consolidation trigger. There is no independent differential or brute-force oracle for wubu_three_timescale_state_update, wubu_hyp_state_renorm, wubu_delta_error_correct_head, wubu_adaptive_curv_floor_from_state, so silent drift from the reference math is undetected.
- **Fix:** Add an episodic memory controller with three-timescale consolidation, norm renormalization, and recall telemetry. Add finite-difference or brute-force reference tests for wubu_three_timescale_state_update, wubu_hyp_state_renorm, wubu_delta_error_correct_head, wubu_adaptive_curv_floor_from_state over multiple seeds with tolerance assertions.
- **Metric target:** NIAH accuracy >= 90% at 128k and 0 state-norm overflow over 10M tokens; max relative error <= 1e-4 for numeric paths and exact match 100% for discrete paths

### GAP-0684 (P0, original wave 2)

- **File:** `src/wubu_kvfs.c`
- **Weakness:** Episodic state update helpers are exposed separately with no unified episodic memory policy, decay schedule, or consolidation trigger. No deterministic malformed-input fuzz or regression fixture is wired into the gate for wubu_three_timescale_state_update, wubu_hyp_state_renorm, wubu_delta_error_correct_head, wubu_adaptive_curv_floor_from_state.
- **Fix:** Add an episodic memory controller with three-timescale consolidation, norm renormalization, and recall telemetry. Add a deterministic fuzz corpus and fast regression fixture for wubu_three_timescale_state_update, wubu_hyp_state_renorm, wubu_delta_error_correct_head, wubu_adaptive_curv_floor_from_state to scripts/wubu_regression_eval.sh.
- **Metric target:** NIAH accuracy >= 90% at 128k and 0 state-norm overflow over 10M tokens; fuzz and regression gate 100% pass in <= 2 s per suite with 0 leaks or sanitizer findings

### GAP-0605 (P1, original wave 3)

- **File:** `src/wubu_kvfs.c`
- **Weakness:** KVFS page flushes are not crash-consistent across process kill, and token append does not batch fsync or record commit boundaries. The wubu_kvfs_open, wubu_kvfs_append_token, wubu_kvfs_read_page, wubu_kvfs_flush hot path remains scalar with no runtime AVX2/AVX-512 dispatch or blocked reduction.
- **Fix:** Add write-ahead journaling, commit markers, per-page CRC, and batched fsync. Add AVX2 and AVX-512 kernels behind runtime ISA dispatch, keep a scalar oracle, and block loops for cache reuse.
- **Metric target:** 0 lost committed tokens across 100 forced crashes and <= 10 ms flush latency; >= 2.0x throughput vs current scalar path on a representative 4M-element workload

### GAP-0606 (P1, original wave 3)

- **File:** `src/wubu_kvfs.c`
- **Weakness:** KVFS page flushes are not crash-consistent across process kill, and token append does not batch fsync or record commit boundaries. The wubu_kvfs_open, wubu_kvfs_append_token, wubu_kvfs_read_page, wubu_kvfs_flush path repeatedly reads unpacked, unaligned buffers and allocates scratch per call, increasing cache misses and RSS.
- **Fix:** Add write-ahead journaling, commit markers, per-page CRC, and batched fsync. Pack operands into 64-byte-aligned tiled buffers, hoist invariants, and use caller-provided bounded scratch.
- **Metric target:** 0 lost committed tokens across 100 forced crashes and <= 10 ms flush latency; >= 30% lower peak RSS and >= 1.5x cache efficiency on a 4096-token batch

### GAP-0615 (P1, original wave 3)

- **File:** `src/wubu_kvfs.c`
- **Weakness:** Top-k page retrieval scans every page with a scalar Poincare distance and has no ANN index or asynchronous layer I/O. The wubu_kvfs_retrieve_topk_pages, wubu_kvfs_poincare_dist, wubu_kvfs_stats hot path remains scalar with no runtime AVX2/AVX-512 dispatch or blocked reduction.
- **Fix:** Add a hierarchical ball index, vectorized distance, and asynchronous prefetch of candidate pages. Add AVX2 and AVX-512 kernels behind runtime ISA dispatch, keep a scalar oracle, and block loops for cache reuse.
- **Metric target:** >= 5x retrieval speed at 100k pages with recall@16 >= 0.95; >= 2.0x throughput vs current scalar path on a representative 4M-element workload

### GAP-0616 (P1, original wave 3)

- **File:** `src/wubu_kvfs.c`
- **Weakness:** Top-k page retrieval scans every page with a scalar Poincare distance and has no ANN index or asynchronous layer I/O. The wubu_kvfs_retrieve_topk_pages, wubu_kvfs_poincare_dist, wubu_kvfs_stats path repeatedly reads unpacked, unaligned buffers and allocates scratch per call, increasing cache misses and RSS.
- **Fix:** Add a hierarchical ball index, vectorized distance, and asynchronous prefetch of candidate pages. Pack operands into 64-byte-aligned tiled buffers, hoist invariants, and use caller-provided bounded scratch.
- **Metric target:** >= 5x retrieval speed at 100k pages with recall@16 >= 0.95; >= 30% lower peak RSS and >= 1.5x cache efficiency on a 4096-token batch

### GAP-0685 (P1, original wave 3)

- **File:** `src/wubu_kvfs.c`
- **Weakness:** Episodic state update helpers are exposed separately with no unified episodic memory policy, decay schedule, or consolidation trigger. The wubu_three_timescale_state_update, wubu_hyp_state_renorm, wubu_delta_error_correct_head, wubu_adaptive_curv_floor_from_state hot path remains scalar with no runtime AVX2/AVX-512 dispatch or blocked reduction.
- **Fix:** Add an episodic memory controller with three-timescale consolidation, norm renormalization, and recall telemetry. Add AVX2 and AVX-512 kernels behind runtime ISA dispatch, keep a scalar oracle, and block loops for cache reuse.
- **Metric target:** NIAH accuracy >= 90% at 128k and 0 state-norm overflow over 10M tokens; >= 2.0x throughput vs current scalar path on a representative 4M-element workload

### GAP-0686 (P1, original wave 3)

- **File:** `src/wubu_kvfs.c`
- **Weakness:** Episodic state update helpers are exposed separately with no unified episodic memory policy, decay schedule, or consolidation trigger. The wubu_three_timescale_state_update, wubu_hyp_state_renorm, wubu_delta_error_correct_head, wubu_adaptive_curv_floor_from_state path repeatedly reads unpacked, unaligned buffers and allocates scratch per call, increasing cache misses and RSS.
- **Fix:** Add an episodic memory controller with three-timescale consolidation, norm renormalization, and recall telemetry. Pack operands into 64-byte-aligned tiled buffers, hoist invariants, and use caller-provided bounded scratch.
- **Metric target:** NIAH accuracy >= 90% at 128k and 0 state-norm overflow over 10M tokens; >= 30% lower peak RSS and >= 1.5x cache efficiency on a 4096-token batch

### GAP-0607 (P1, original wave 4)

- **File:** `src/wubu_kvfs.c`
- **Weakness:** KVFS page flushes are not crash-consistent across process kill, and token append does not batch fsync or record commit boundaries. Only an f32 path exists for wubu_kvfs_open, wubu_kvfs_append_token, wubu_kvfs_read_page, wubu_kvfs_flush; there is no error-bounded fp16/int8/ternary or compact-encoding variant for edge deployment.
- **Fix:** Add write-ahead journaling, commit markers, per-page CRC, and batched fsync. Add quantized or compact variants with per-row scales and measure error against the f32 or canonical oracle.
- **Metric target:** 0 lost committed tokens across 100 forced crashes and <= 10 ms flush latency; <= 2% relative error, 100% bit-exact roundtrip, and >= 1.5x throughput at reduced bytes

### GAP-0608 (P1, original wave 4)

- **File:** `src/wubu_kvfs.c`
- **Weakness:** KVFS page flushes are not crash-consistent across process kill, and token append does not batch fsync or record commit boundaries. Thresholds in wubu_kvfs_open, wubu_kvfs_append_token, wubu_kvfs_read_page, wubu_kvfs_flush are literal constants with no WuBuConfig field, CLI parsing, or range validation.
- **Fix:** Add write-ahead journaling, commit markers, per-page CRC, and batched fsync. Move every threshold into WuBuConfig, parse a CLI override, validate ranges, and include it in the config fingerprint.
- **Metric target:** 0 lost committed tokens across 100 forced crashes and <= 10 ms flush latency; 0 hardcoded thresholds in the audited path and 100% config/CLI roundtrip pass

## Required gates (run inside this worktree)

- `make clean && make -j4 all && make -j4 fast` (0 warnings, `-Werror`)
- `make -j4 test` (100% pass)
- `make -j4 san` (ASan + UBSan + LSan, 0 leaks, 0 UB)
- `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` (100% pass)
- `python3 scripts/wubu_gap_orchestrator.py --self-test`

Commit cleanly on your branch. Do not push. Do not rewrite history.
