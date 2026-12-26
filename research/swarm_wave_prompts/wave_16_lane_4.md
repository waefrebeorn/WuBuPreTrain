# WuBu Swarm Wave Lane wave_16_lane_4

Wave: `wave_16`  |  Lane: 4  |  Priority mix: {"P0": 0, "P1": 6, "P2": 4}

## File locks (exclusive, conflict-free)

You may ONLY modify these paths:

- `src/wubu_ball_attn.c`

Do NOT edit `Makefile`, `src/wubu_main.c`, `include/wubu_model.h`, or
`scripts/wubu_regression_eval.sh` unless that exact path is listed above.
Shared integration files are reserved for the lane that owns them in this wave;
cross-lane edits are the #1 cause of merge conflicts and are forbidden here.

## Gaps assigned to this lane

### GAP-0215 (P1, original wave 3)

- **File:** `src/wubu_ball_attn.c`
- **Weakness:** Incremental attention caches fix curvature per layer and do not support per-head or time-varying curvature or cache compaction. The wubu_ball_attn_step, wubu_ball_attn_slot_reset, curvature schedule hot path remains scalar with no runtime AVX2/AVX-512 dispatch or blocked reduction.
- **Fix:** Add per-head curvature tables and compactable KV slots with an explicit reset schedule. Add AVX2 and AVX-512 kernels behind runtime ISA dispatch, keep a scalar oracle, and block loops for cache reuse.
- **Metric target:** <= 2% BPC regression while supporting 8 distinct head curvatures; >= 2.0x throughput vs current scalar path on a representative 4M-element workload

### GAP-0216 (P1, original wave 3)

- **File:** `src/wubu_ball_attn.c`
- **Weakness:** Incremental attention caches fix curvature per layer and do not support per-head or time-varying curvature or cache compaction. The wubu_ball_attn_step, wubu_ball_attn_slot_reset, curvature schedule path repeatedly reads unpacked, unaligned buffers and allocates scratch per call, increasing cache misses and RSS.
- **Fix:** Add per-head curvature tables and compactable KV slots with an explicit reset schedule. Pack operands into 64-byte-aligned tiled buffers, hoist invariants, and use caller-provided bounded scratch.
- **Metric target:** <= 2% BPC regression while supporting 8 distinct head curvatures; >= 30% lower peak RSS and >= 1.5x cache efficiency on a 4096-token batch

### GAP-0207 (P1, original wave 4)

- **File:** `src/wubu_ball_attn.c`
- **Weakness:** Ball attention materializes T x T geodesic distances in a temporary buffer, and the masked path duplicates the backward math. Only an f32 path exists for wubu_ball_attn_forward, wubu_ball_attn_backward, wubu_ball_attn_forward_masked; there is no error-bounded fp16/int8/ternary or compact-encoding variant for edge deployment.
- **Fix:** Stream geodesic scores in tiles, share one backward implementation for masked and unmasked paths, and reuse workspaces. Add quantized or compact variants with per-row scales and measure error against the f32 or canonical oracle.
- **Metric target:** >= 25% lower peak attention memory at T=1024 and max gradient relative error <= 1e-4; <= 2% relative error, 100% bit-exact roundtrip, and >= 1.5x throughput at reduced bytes

### GAP-0208 (P1, original wave 4)

- **File:** `src/wubu_ball_attn.c`
- **Weakness:** Ball attention materializes T x T geodesic distances in a temporary buffer, and the masked path duplicates the backward math. Thresholds in wubu_ball_attn_forward, wubu_ball_attn_backward, wubu_ball_attn_forward_masked are literal constants with no WuBuConfig field, CLI parsing, or range validation.
- **Fix:** Stream geodesic scores in tiles, share one backward implementation for masked and unmasked paths, and reuse workspaces. Move every threshold into WuBuConfig, parse a CLI override, validate ranges, and include it in the config fingerprint.
- **Metric target:** >= 25% lower peak attention memory at T=1024 and max gradient relative error <= 1e-4; 0 hardcoded thresholds in the audited path and 100% config/CLI roundtrip pass

### GAP-0217 (P1, original wave 4)

- **File:** `src/wubu_ball_attn.c`
- **Weakness:** Incremental attention caches fix curvature per layer and do not support per-head or time-varying curvature or cache compaction. Only an f32 path exists for wubu_ball_attn_step, wubu_ball_attn_slot_reset, curvature schedule; there is no error-bounded fp16/int8/ternary or compact-encoding variant for edge deployment.
- **Fix:** Add per-head curvature tables and compactable KV slots with an explicit reset schedule. Add quantized or compact variants with per-row scales and measure error against the f32 or canonical oracle.
- **Metric target:** <= 2% BPC regression while supporting 8 distinct head curvatures; <= 2% relative error, 100% bit-exact roundtrip, and >= 1.5x throughput at reduced bytes

### GAP-0218 (P1, original wave 4)

- **File:** `src/wubu_ball_attn.c`
- **Weakness:** Incremental attention caches fix curvature per layer and do not support per-head or time-varying curvature or cache compaction. Thresholds in wubu_ball_attn_step, wubu_ball_attn_slot_reset, curvature schedule are literal constants with no WuBuConfig field, CLI parsing, or range validation.
- **Fix:** Add per-head curvature tables and compactable KV slots with an explicit reset schedule. Move every threshold into WuBuConfig, parse a CLI override, validate ranges, and include it in the config fingerprint.
- **Metric target:** <= 2% BPC regression while supporting 8 distinct head curvatures; 0 hardcoded thresholds in the audited path and 100% config/CLI roundtrip pass

### GAP-0209 (P2, original wave 5)

- **File:** `src/wubu_ball_attn.c`
- **Weakness:** Ball attention materializes T x T geodesic distances in a temporary buffer, and the masked path duplicates the backward math. The wubu_ball_attn_forward, wubu_ball_attn_backward, wubu_ball_attn_forward_masked path emits no structured counters, so regressions in errors, cycles, or memory are invisible to scorecards.
- **Fix:** Stream geodesic scores in tiles, share one backward implementation for masked and unmasked paths, and reuse workspaces. Emit per-call counters, timing, and error totals into the scorecard/history JSONL with bounded cardinality.
- **Metric target:** >= 25% lower peak attention memory at T=1024 and max gradient relative error <= 1e-4; 100% required JSON fields populated with <= 1% runtime overhead

### GAP-0210 (P2, original wave 5)

- **File:** `src/wubu_ball_attn.c`
- **Weakness:** Ball attention materializes T x T geodesic distances in a temporary buffer, and the masked path duplicates the backward math. State or configuration for wubu_ball_attn_forward, wubu_ball_attn_backward, wubu_ball_attn_forward_masked is not serialized and replay-verified, preventing reproducible resume.
- **Fix:** Stream geodesic scores in tiles, share one backward implementation for masked and unmasked paths, and reuse workspaces. Add a CRC-protected self-describing checkpoint section and replay identical inputs after reload.
- **Metric target:** >= 25% lower peak attention memory at T=1024 and max gradient relative error <= 1e-4; 100% bit-exact state roundtrip and 100% corrupt-CRC rejection

### GAP-0219 (P2, original wave 5)

- **File:** `src/wubu_ball_attn.c`
- **Weakness:** Incremental attention caches fix curvature per layer and do not support per-head or time-varying curvature or cache compaction. The wubu_ball_attn_step, wubu_ball_attn_slot_reset, curvature schedule path emits no structured counters, so regressions in errors, cycles, or memory are invisible to scorecards.
- **Fix:** Add per-head curvature tables and compactable KV slots with an explicit reset schedule. Emit per-call counters, timing, and error totals into the scorecard/history JSONL with bounded cardinality.
- **Metric target:** <= 2% BPC regression while supporting 8 distinct head curvatures; 100% required JSON fields populated with <= 1% runtime overhead

### GAP-0220 (P2, original wave 5)

- **File:** `src/wubu_ball_attn.c`
- **Weakness:** Incremental attention caches fix curvature per layer and do not support per-head or time-varying curvature or cache compaction. State or configuration for wubu_ball_attn_step, wubu_ball_attn_slot_reset, curvature schedule is not serialized and replay-verified, preventing reproducible resume.
- **Fix:** Add per-head curvature tables and compactable KV slots with an explicit reset schedule. Add a CRC-protected self-describing checkpoint section and replay identical inputs after reload.
- **Metric target:** <= 2% BPC regression while supporting 8 distinct head curvatures; 100% bit-exact state roundtrip and 100% corrupt-CRC rejection

## Required gates (run inside this worktree)

- `make clean && make -j4 all && make -j4 fast` (0 warnings, `-Werror`)
- `make -j4 test` (100% pass)
- `make -j4 san` (ASan + UBSan + LSan, 0 leaks, 0 UB)
- `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` (100% pass)
- `python3 scripts/wubu_gap_orchestrator.py --self-test`

Commit cleanly on your branch. Do not push. Do not rewrite history.
