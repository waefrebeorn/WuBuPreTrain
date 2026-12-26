# WuBu Swarm Wave Lane wave_07_lane_2

Wave: `wave_07`  |  Lane: 2  |  Priority mix: {"P0": 8, "P1": 2, "P2": 0}

## File locks (exclusive, conflict-free)

You may ONLY modify these paths:

- `src/wubu_ball_attn.c`

Do NOT edit `Makefile`, `src/wubu_main.c`, `include/wubu_model.h`, or
`scripts/wubu_regression_eval.sh` unless that exact path is listed above.
Shared integration files are reserved for the lane that owns them in this wave;
cross-lane edits are the #1 cause of merge conflicts and are forbidden here.

## Gaps assigned to this lane

### GAP-0201 (P0, original wave 1)

- **File:** `src/wubu_ball_attn.c`
- **Weakness:** Ball attention materializes T x T geodesic distances in a temporary buffer, and the masked path duplicates the backward math. Boundary coverage for wubu_ball_attn_forward, wubu_ball_attn_backward, wubu_ball_attn_forward_masked is missing for empty, singleton, unaligned, non-multiple-width, and capacity-limit inputs.
- **Fix:** Stream geodesic scores in tiles, share one backward implementation for masked and unmasked paths, and reuse workspaces. Add explicit boundary cases and scalar fallbacks for each edge shape, returning deterministic error codes.
- **Metric target:** >= 25% lower peak attention memory at T=1024 and max gradient relative error <= 1e-4; all 1,000 boundary and fuzz lengths handled with 0 memory faults and 100% pass

### GAP-0202 (P0, original wave 1)

- **File:** `src/wubu_ball_attn.c`
- **Weakness:** Ball attention materializes T x T geodesic distances in a temporary buffer, and the masked path duplicates the backward math. No finite-value, norm, or epsilon guard exists around wubu_ball_attn_forward, wubu_ball_attn_backward, wubu_ball_attn_forward_masked at curvature and scale extremes, so NaN/Inf can propagate silently.
- **Fix:** Stream geodesic scores in tiles, share one backward implementation for masked and unmasked paths, and reuse workspaces. Add finite checks, config-derived norm clamps, epsilon floors, and early structured errors.
- **Metric target:** >= 25% lower peak attention memory at T=1024 and max gradient relative error <= 1e-4; 0 NaN/Inf over 10,000 randomized extreme-scale inputs and max_bn2 <= 0.999

### GAP-0211 (P0, original wave 1)

- **File:** `src/wubu_ball_attn.c`
- **Weakness:** Incremental attention caches fix curvature per layer and do not support per-head or time-varying curvature or cache compaction. Boundary coverage for wubu_ball_attn_step, wubu_ball_attn_slot_reset, curvature schedule is missing for empty, singleton, unaligned, non-multiple-width, and capacity-limit inputs.
- **Fix:** Add per-head curvature tables and compactable KV slots with an explicit reset schedule. Add explicit boundary cases and scalar fallbacks for each edge shape, returning deterministic error codes.
- **Metric target:** <= 2% BPC regression while supporting 8 distinct head curvatures; all 1,000 boundary and fuzz lengths handled with 0 memory faults and 100% pass

### GAP-0212 (P0, original wave 1)

- **File:** `src/wubu_ball_attn.c`
- **Weakness:** Incremental attention caches fix curvature per layer and do not support per-head or time-varying curvature or cache compaction. No finite-value, norm, or epsilon guard exists around wubu_ball_attn_step, wubu_ball_attn_slot_reset, curvature schedule at curvature and scale extremes, so NaN/Inf can propagate silently.
- **Fix:** Add per-head curvature tables and compactable KV slots with an explicit reset schedule. Add finite checks, config-derived norm clamps, epsilon floors, and early structured errors.
- **Metric target:** <= 2% BPC regression while supporting 8 distinct head curvatures; 0 NaN/Inf over 10,000 randomized extreme-scale inputs and max_bn2 <= 0.999

### GAP-0203 (P0, original wave 2)

- **File:** `src/wubu_ball_attn.c`
- **Weakness:** Ball attention materializes T x T geodesic distances in a temporary buffer, and the masked path duplicates the backward math. There is no independent differential or brute-force oracle for wubu_ball_attn_forward, wubu_ball_attn_backward, wubu_ball_attn_forward_masked, so silent drift from the reference math is undetected.
- **Fix:** Stream geodesic scores in tiles, share one backward implementation for masked and unmasked paths, and reuse workspaces. Add finite-difference or brute-force reference tests for wubu_ball_attn_forward, wubu_ball_attn_backward, wubu_ball_attn_forward_masked over multiple seeds with tolerance assertions.
- **Metric target:** >= 25% lower peak attention memory at T=1024 and max gradient relative error <= 1e-4; max relative error <= 1e-4 for numeric paths and exact match 100% for discrete paths

### GAP-0204 (P0, original wave 2)

- **File:** `src/wubu_ball_attn.c`
- **Weakness:** Ball attention materializes T x T geodesic distances in a temporary buffer, and the masked path duplicates the backward math. No deterministic malformed-input fuzz or regression fixture is wired into the gate for wubu_ball_attn_forward, wubu_ball_attn_backward, wubu_ball_attn_forward_masked.
- **Fix:** Stream geodesic scores in tiles, share one backward implementation for masked and unmasked paths, and reuse workspaces. Add a deterministic fuzz corpus and fast regression fixture for wubu_ball_attn_forward, wubu_ball_attn_backward, wubu_ball_attn_forward_masked to scripts/wubu_regression_eval.sh.
- **Metric target:** >= 25% lower peak attention memory at T=1024 and max gradient relative error <= 1e-4; fuzz and regression gate 100% pass in <= 2 s per suite with 0 leaks or sanitizer findings

### GAP-0213 (P0, original wave 2)

- **File:** `src/wubu_ball_attn.c`
- **Weakness:** Incremental attention caches fix curvature per layer and do not support per-head or time-varying curvature or cache compaction. There is no independent differential or brute-force oracle for wubu_ball_attn_step, wubu_ball_attn_slot_reset, curvature schedule, so silent drift from the reference math is undetected.
- **Fix:** Add per-head curvature tables and compactable KV slots with an explicit reset schedule. Add finite-difference or brute-force reference tests for wubu_ball_attn_step, wubu_ball_attn_slot_reset, curvature schedule over multiple seeds with tolerance assertions.
- **Metric target:** <= 2% BPC regression while supporting 8 distinct head curvatures; max relative error <= 1e-4 for numeric paths and exact match 100% for discrete paths

### GAP-0214 (P0, original wave 2)

- **File:** `src/wubu_ball_attn.c`
- **Weakness:** Incremental attention caches fix curvature per layer and do not support per-head or time-varying curvature or cache compaction. No deterministic malformed-input fuzz or regression fixture is wired into the gate for wubu_ball_attn_step, wubu_ball_attn_slot_reset, curvature schedule.
- **Fix:** Add per-head curvature tables and compactable KV slots with an explicit reset schedule. Add a deterministic fuzz corpus and fast regression fixture for wubu_ball_attn_step, wubu_ball_attn_slot_reset, curvature schedule to scripts/wubu_regression_eval.sh.
- **Metric target:** <= 2% BPC regression while supporting 8 distinct head curvatures; fuzz and regression gate 100% pass in <= 2 s per suite with 0 leaks or sanitizer findings

### GAP-0205 (P1, original wave 3)

- **File:** `src/wubu_ball_attn.c`
- **Weakness:** Ball attention materializes T x T geodesic distances in a temporary buffer, and the masked path duplicates the backward math. The wubu_ball_attn_forward, wubu_ball_attn_backward, wubu_ball_attn_forward_masked hot path remains scalar with no runtime AVX2/AVX-512 dispatch or blocked reduction.
- **Fix:** Stream geodesic scores in tiles, share one backward implementation for masked and unmasked paths, and reuse workspaces. Add AVX2 and AVX-512 kernels behind runtime ISA dispatch, keep a scalar oracle, and block loops for cache reuse.
- **Metric target:** >= 25% lower peak attention memory at T=1024 and max gradient relative error <= 1e-4; >= 2.0x throughput vs current scalar path on a representative 4M-element workload

### GAP-0206 (P1, original wave 3)

- **File:** `src/wubu_ball_attn.c`
- **Weakness:** Ball attention materializes T x T geodesic distances in a temporary buffer, and the masked path duplicates the backward math. The wubu_ball_attn_forward, wubu_ball_attn_backward, wubu_ball_attn_forward_masked path repeatedly reads unpacked, unaligned buffers and allocates scratch per call, increasing cache misses and RSS.
- **Fix:** Stream geodesic scores in tiles, share one backward implementation for masked and unmasked paths, and reuse workspaces. Pack operands into 64-byte-aligned tiled buffers, hoist invariants, and use caller-provided bounded scratch.
- **Metric target:** >= 25% lower peak attention memory at T=1024 and max gradient relative error <= 1e-4; >= 30% lower peak RSS and >= 1.5x cache efficiency on a 4096-token batch

## Required gates (run inside this worktree)

- `make clean && make -j4 all && make -j4 fast` (0 warnings, `-Werror`)
- `make -j4 test` (100% pass)
- `make -j4 san` (ASan + UBSan + LSan, 0 leaks, 0 UB)
- `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` (100% pass)
- `python3 scripts/wubu_gap_orchestrator.py --self-test`

Commit cleanly on your branch. Do not push. Do not rewrite history.
