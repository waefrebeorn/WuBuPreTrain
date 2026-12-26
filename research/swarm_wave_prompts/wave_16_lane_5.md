# WuBu Swarm Wave Lane wave_16_lane_5

Wave: `wave_16`  |  Lane: 5  |  Priority mix: {"P0": 0, "P1": 6, "P2": 4}

## File locks (exclusive, conflict-free)

You may ONLY modify these paths:

- `src/wubu_ball_moe.c`

Do NOT edit `Makefile`, `src/wubu_main.c`, `include/wubu_model.h`, or
`scripts/wubu_regression_eval.sh` unless that exact path is listed above.
Shared integration files are reserved for the lane that owns them in this wave;
cross-lane edits are the #1 cause of merge conflicts and are forbidden here.

## Gaps assigned to this lane

### GAP-0275 (P1, original wave 3)

- **File:** `src/wubu_ball_moe.c`
- **Weakness:** Expert split, merge, and graft operations copy whole experts synchronously and do not preserve optimizer moments or router history. The wubu_ball_moe_split_expert, wubu_ball_moe_merge_experts, wubu_ball_moe_graft_expert hot path remains scalar with no runtime AVX2/AVX-512 dispatch or blocked reduction.
- **Fix:** Add incremental weight surgery with moment transfer and routing-history replay. Add AVX2 and AVX-512 kernels behind runtime ISA dispatch, keep a scalar oracle, and block loops for cache reuse.
- **Metric target:** surgery time <= 5% of a training step and 100% preserved parameter norms; >= 2.0x throughput vs current scalar path on a representative 4M-element workload

### GAP-0276 (P1, original wave 3)

- **File:** `src/wubu_ball_moe.c`
- **Weakness:** Expert split, merge, and graft operations copy whole experts synchronously and do not preserve optimizer moments or router history. The wubu_ball_moe_split_expert, wubu_ball_moe_merge_experts, wubu_ball_moe_graft_expert path repeatedly reads unpacked, unaligned buffers and allocates scratch per call, increasing cache misses and RSS.
- **Fix:** Add incremental weight surgery with moment transfer and routing-history replay. Pack operands into 64-byte-aligned tiled buffers, hoist invariants, and use caller-provided bounded scratch.
- **Metric target:** surgery time <= 5% of a training step and 100% preserved parameter norms; >= 30% lower peak RSS and >= 1.5x cache efficiency on a 4096-token batch

### GAP-0267 (P1, original wave 4)

- **File:** `src/wubu_ball_moe.c`
- **Weakness:** MoE router balancing uses a bias update loop that destabilizes under variable batch sizes and lacks capacity-factor enforcement. Only an f32 path exists for wubu_ball_moe_forward, wubu_ball_moe_backward, wubu_ball_moe_update_router_bias; there is no error-bounded fp16/int8/ternary or compact-encoding variant for edge deployment.
- **Fix:** Add capacity-factor enforcement, smooth bias EMA, and dead-expert recovery with deterministic routing. Add quantized or compact variants with per-row scales and measure error against the f32 or canonical oracle.
- **Metric target:** load CV <= 0.05 and max_vio <= 0.15 with 0 expert starvation over 1k steps; <= 2% relative error, 100% bit-exact roundtrip, and >= 1.5x throughput at reduced bytes

### GAP-0268 (P1, original wave 4)

- **File:** `src/wubu_ball_moe.c`
- **Weakness:** MoE router balancing uses a bias update loop that destabilizes under variable batch sizes and lacks capacity-factor enforcement. Thresholds in wubu_ball_moe_forward, wubu_ball_moe_backward, wubu_ball_moe_update_router_bias are literal constants with no WuBuConfig field, CLI parsing, or range validation.
- **Fix:** Add capacity-factor enforcement, smooth bias EMA, and dead-expert recovery with deterministic routing. Move every threshold into WuBuConfig, parse a CLI override, validate ranges, and include it in the config fingerprint.
- **Metric target:** load CV <= 0.05 and max_vio <= 0.15 with 0 expert starvation over 1k steps; 0 hardcoded thresholds in the audited path and 100% config/CLI roundtrip pass

### GAP-0277 (P1, original wave 4)

- **File:** `src/wubu_ball_moe.c`
- **Weakness:** Expert split, merge, and graft operations copy whole experts synchronously and do not preserve optimizer moments or router history. Only an f32 path exists for wubu_ball_moe_split_expert, wubu_ball_moe_merge_experts, wubu_ball_moe_graft_expert; there is no error-bounded fp16/int8/ternary or compact-encoding variant for edge deployment.
- **Fix:** Add incremental weight surgery with moment transfer and routing-history replay. Add quantized or compact variants with per-row scales and measure error against the f32 or canonical oracle.
- **Metric target:** surgery time <= 5% of a training step and 100% preserved parameter norms; <= 2% relative error, 100% bit-exact roundtrip, and >= 1.5x throughput at reduced bytes

### GAP-0278 (P1, original wave 4)

- **File:** `src/wubu_ball_moe.c`
- **Weakness:** Expert split, merge, and graft operations copy whole experts synchronously and do not preserve optimizer moments or router history. Thresholds in wubu_ball_moe_split_expert, wubu_ball_moe_merge_experts, wubu_ball_moe_graft_expert are literal constants with no WuBuConfig field, CLI parsing, or range validation.
- **Fix:** Add incremental weight surgery with moment transfer and routing-history replay. Move every threshold into WuBuConfig, parse a CLI override, validate ranges, and include it in the config fingerprint.
- **Metric target:** surgery time <= 5% of a training step and 100% preserved parameter norms; 0 hardcoded thresholds in the audited path and 100% config/CLI roundtrip pass

### GAP-0269 (P2, original wave 5)

- **File:** `src/wubu_ball_moe.c`
- **Weakness:** MoE router balancing uses a bias update loop that destabilizes under variable batch sizes and lacks capacity-factor enforcement. The wubu_ball_moe_forward, wubu_ball_moe_backward, wubu_ball_moe_update_router_bias path emits no structured counters, so regressions in errors, cycles, or memory are invisible to scorecards.
- **Fix:** Add capacity-factor enforcement, smooth bias EMA, and dead-expert recovery with deterministic routing. Emit per-call counters, timing, and error totals into the scorecard/history JSONL with bounded cardinality.
- **Metric target:** load CV <= 0.05 and max_vio <= 0.15 with 0 expert starvation over 1k steps; 100% required JSON fields populated with <= 1% runtime overhead

### GAP-0270 (P2, original wave 5)

- **File:** `src/wubu_ball_moe.c`
- **Weakness:** MoE router balancing uses a bias update loop that destabilizes under variable batch sizes and lacks capacity-factor enforcement. State or configuration for wubu_ball_moe_forward, wubu_ball_moe_backward, wubu_ball_moe_update_router_bias is not serialized and replay-verified, preventing reproducible resume.
- **Fix:** Add capacity-factor enforcement, smooth bias EMA, and dead-expert recovery with deterministic routing. Add a CRC-protected self-describing checkpoint section and replay identical inputs after reload.
- **Metric target:** load CV <= 0.05 and max_vio <= 0.15 with 0 expert starvation over 1k steps; 100% bit-exact state roundtrip and 100% corrupt-CRC rejection

### GAP-0279 (P2, original wave 5)

- **File:** `src/wubu_ball_moe.c`
- **Weakness:** Expert split, merge, and graft operations copy whole experts synchronously and do not preserve optimizer moments or router history. The wubu_ball_moe_split_expert, wubu_ball_moe_merge_experts, wubu_ball_moe_graft_expert path emits no structured counters, so regressions in errors, cycles, or memory are invisible to scorecards.
- **Fix:** Add incremental weight surgery with moment transfer and routing-history replay. Emit per-call counters, timing, and error totals into the scorecard/history JSONL with bounded cardinality.
- **Metric target:** surgery time <= 5% of a training step and 100% preserved parameter norms; 100% required JSON fields populated with <= 1% runtime overhead

### GAP-0280 (P2, original wave 5)

- **File:** `src/wubu_ball_moe.c`
- **Weakness:** Expert split, merge, and graft operations copy whole experts synchronously and do not preserve optimizer moments or router history. State or configuration for wubu_ball_moe_split_expert, wubu_ball_moe_merge_experts, wubu_ball_moe_graft_expert is not serialized and replay-verified, preventing reproducible resume.
- **Fix:** Add incremental weight surgery with moment transfer and routing-history replay. Add a CRC-protected self-describing checkpoint section and replay identical inputs after reload.
- **Metric target:** surgery time <= 5% of a training step and 100% preserved parameter norms; 100% bit-exact state roundtrip and 100% corrupt-CRC rejection

## Required gates (run inside this worktree)

- `make clean && make -j4 all && make -j4 fast` (0 warnings, `-Werror`)
- `make -j4 test` (100% pass)
- `make -j4 san` (ASan + UBSan + LSan, 0 leaks, 0 UB)
- `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` (100% pass)
- `python3 scripts/wubu_gap_orchestrator.py --self-test`

Commit cleanly on your branch. Do not push. Do not rewrite history.
