# WuBu Swarm Wave Lane wave_07_lane_3

Wave: `wave_07`  |  Lane: 3  |  Priority mix: {"P0": 8, "P1": 2, "P2": 0}

## File locks (exclusive, conflict-free)

You may ONLY modify these paths:

- `src/wubu_ball_moe.c`

Do NOT edit `Makefile`, `src/wubu_main.c`, `include/wubu_model.h`, or
`scripts/wubu_regression_eval.sh` unless that exact path is listed above.
Shared integration files are reserved for the lane that owns them in this wave;
cross-lane edits are the #1 cause of merge conflicts and are forbidden here.

## Gaps assigned to this lane

### GAP-0261 (P0, original wave 1)

- **File:** `src/wubu_ball_moe.c`
- **Weakness:** MoE router balancing uses a bias update loop that destabilizes under variable batch sizes and lacks capacity-factor enforcement. Boundary coverage for wubu_ball_moe_forward, wubu_ball_moe_backward, wubu_ball_moe_update_router_bias is missing for empty, singleton, unaligned, non-multiple-width, and capacity-limit inputs.
- **Fix:** Add capacity-factor enforcement, smooth bias EMA, and dead-expert recovery with deterministic routing. Add explicit boundary cases and scalar fallbacks for each edge shape, returning deterministic error codes.
- **Metric target:** load CV <= 0.05 and max_vio <= 0.15 with 0 expert starvation over 1k steps; all 1,000 boundary and fuzz lengths handled with 0 memory faults and 100% pass

### GAP-0262 (P0, original wave 1)

- **File:** `src/wubu_ball_moe.c`
- **Weakness:** MoE router balancing uses a bias update loop that destabilizes under variable batch sizes and lacks capacity-factor enforcement. No finite-value, norm, or epsilon guard exists around wubu_ball_moe_forward, wubu_ball_moe_backward, wubu_ball_moe_update_router_bias at curvature and scale extremes, so NaN/Inf can propagate silently.
- **Fix:** Add capacity-factor enforcement, smooth bias EMA, and dead-expert recovery with deterministic routing. Add finite checks, config-derived norm clamps, epsilon floors, and early structured errors.
- **Metric target:** load CV <= 0.05 and max_vio <= 0.15 with 0 expert starvation over 1k steps; 0 NaN/Inf over 10,000 randomized extreme-scale inputs and max_bn2 <= 0.999

### GAP-0271 (P0, original wave 1)

- **File:** `src/wubu_ball_moe.c`
- **Weakness:** Expert split, merge, and graft operations copy whole experts synchronously and do not preserve optimizer moments or router history. Boundary coverage for wubu_ball_moe_split_expert, wubu_ball_moe_merge_experts, wubu_ball_moe_graft_expert is missing for empty, singleton, unaligned, non-multiple-width, and capacity-limit inputs.
- **Fix:** Add incremental weight surgery with moment transfer and routing-history replay. Add explicit boundary cases and scalar fallbacks for each edge shape, returning deterministic error codes.
- **Metric target:** surgery time <= 5% of a training step and 100% preserved parameter norms; all 1,000 boundary and fuzz lengths handled with 0 memory faults and 100% pass

### GAP-0272 (P0, original wave 1)

- **File:** `src/wubu_ball_moe.c`
- **Weakness:** Expert split, merge, and graft operations copy whole experts synchronously and do not preserve optimizer moments or router history. No finite-value, norm, or epsilon guard exists around wubu_ball_moe_split_expert, wubu_ball_moe_merge_experts, wubu_ball_moe_graft_expert at curvature and scale extremes, so NaN/Inf can propagate silently.
- **Fix:** Add incremental weight surgery with moment transfer and routing-history replay. Add finite checks, config-derived norm clamps, epsilon floors, and early structured errors.
- **Metric target:** surgery time <= 5% of a training step and 100% preserved parameter norms; 0 NaN/Inf over 10,000 randomized extreme-scale inputs and max_bn2 <= 0.999

### GAP-0263 (P0, original wave 2)

- **File:** `src/wubu_ball_moe.c`
- **Weakness:** MoE router balancing uses a bias update loop that destabilizes under variable batch sizes and lacks capacity-factor enforcement. There is no independent differential or brute-force oracle for wubu_ball_moe_forward, wubu_ball_moe_backward, wubu_ball_moe_update_router_bias, so silent drift from the reference math is undetected.
- **Fix:** Add capacity-factor enforcement, smooth bias EMA, and dead-expert recovery with deterministic routing. Add finite-difference or brute-force reference tests for wubu_ball_moe_forward, wubu_ball_moe_backward, wubu_ball_moe_update_router_bias over multiple seeds with tolerance assertions.
- **Metric target:** load CV <= 0.05 and max_vio <= 0.15 with 0 expert starvation over 1k steps; max relative error <= 1e-4 for numeric paths and exact match 100% for discrete paths

### GAP-0264 (P0, original wave 2)

- **File:** `src/wubu_ball_moe.c`
- **Weakness:** MoE router balancing uses a bias update loop that destabilizes under variable batch sizes and lacks capacity-factor enforcement. No deterministic malformed-input fuzz or regression fixture is wired into the gate for wubu_ball_moe_forward, wubu_ball_moe_backward, wubu_ball_moe_update_router_bias.
- **Fix:** Add capacity-factor enforcement, smooth bias EMA, and dead-expert recovery with deterministic routing. Add a deterministic fuzz corpus and fast regression fixture for wubu_ball_moe_forward, wubu_ball_moe_backward, wubu_ball_moe_update_router_bias to scripts/wubu_regression_eval.sh.
- **Metric target:** load CV <= 0.05 and max_vio <= 0.15 with 0 expert starvation over 1k steps; fuzz and regression gate 100% pass in <= 2 s per suite with 0 leaks or sanitizer findings

### GAP-0273 (P0, original wave 2)

- **File:** `src/wubu_ball_moe.c`
- **Weakness:** Expert split, merge, and graft operations copy whole experts synchronously and do not preserve optimizer moments or router history. There is no independent differential or brute-force oracle for wubu_ball_moe_split_expert, wubu_ball_moe_merge_experts, wubu_ball_moe_graft_expert, so silent drift from the reference math is undetected.
- **Fix:** Add incremental weight surgery with moment transfer and routing-history replay. Add finite-difference or brute-force reference tests for wubu_ball_moe_split_expert, wubu_ball_moe_merge_experts, wubu_ball_moe_graft_expert over multiple seeds with tolerance assertions.
- **Metric target:** surgery time <= 5% of a training step and 100% preserved parameter norms; max relative error <= 1e-4 for numeric paths and exact match 100% for discrete paths

### GAP-0274 (P0, original wave 2)

- **File:** `src/wubu_ball_moe.c`
- **Weakness:** Expert split, merge, and graft operations copy whole experts synchronously and do not preserve optimizer moments or router history. No deterministic malformed-input fuzz or regression fixture is wired into the gate for wubu_ball_moe_split_expert, wubu_ball_moe_merge_experts, wubu_ball_moe_graft_expert.
- **Fix:** Add incremental weight surgery with moment transfer and routing-history replay. Add a deterministic fuzz corpus and fast regression fixture for wubu_ball_moe_split_expert, wubu_ball_moe_merge_experts, wubu_ball_moe_graft_expert to scripts/wubu_regression_eval.sh.
- **Metric target:** surgery time <= 5% of a training step and 100% preserved parameter norms; fuzz and regression gate 100% pass in <= 2 s per suite with 0 leaks or sanitizer findings

### GAP-0265 (P1, original wave 3)

- **File:** `src/wubu_ball_moe.c`
- **Weakness:** MoE router balancing uses a bias update loop that destabilizes under variable batch sizes and lacks capacity-factor enforcement. The wubu_ball_moe_forward, wubu_ball_moe_backward, wubu_ball_moe_update_router_bias hot path remains scalar with no runtime AVX2/AVX-512 dispatch or blocked reduction.
- **Fix:** Add capacity-factor enforcement, smooth bias EMA, and dead-expert recovery with deterministic routing. Add AVX2 and AVX-512 kernels behind runtime ISA dispatch, keep a scalar oracle, and block loops for cache reuse.
- **Metric target:** load CV <= 0.05 and max_vio <= 0.15 with 0 expert starvation over 1k steps; >= 2.0x throughput vs current scalar path on a representative 4M-element workload

### GAP-0266 (P1, original wave 3)

- **File:** `src/wubu_ball_moe.c`
- **Weakness:** MoE router balancing uses a bias update loop that destabilizes under variable batch sizes and lacks capacity-factor enforcement. The wubu_ball_moe_forward, wubu_ball_moe_backward, wubu_ball_moe_update_router_bias path repeatedly reads unpacked, unaligned buffers and allocates scratch per call, increasing cache misses and RSS.
- **Fix:** Add capacity-factor enforcement, smooth bias EMA, and dead-expert recovery with deterministic routing. Pack operands into 64-byte-aligned tiled buffers, hoist invariants, and use caller-provided bounded scratch.
- **Metric target:** load CV <= 0.05 and max_vio <= 0.15 with 0 expert starvation over 1k steps; >= 30% lower peak RSS and >= 1.5x cache efficiency on a 4096-token batch

## Required gates (run inside this worktree)

- `make clean && make -j4 all && make -j4 fast` (0 warnings, `-Werror`)
- `make -j4 test` (100% pass)
- `make -j4 san` (ASan + UBSan + LSan, 0 leaks, 0 UB)
- `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` (100% pass)
- `python3 scripts/wubu_gap_orchestrator.py --self-test`

Commit cleanly on your branch. Do not push. Do not rewrite history.
