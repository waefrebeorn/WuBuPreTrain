# WuBu Swarm Wave Lane wave_11_lane_4

Wave: `wave_11`  |  Lane: 4  |  Priority mix: {"P0": 4, "P1": 4, "P2": 2}

## File locks (exclusive, conflict-free)

You may ONLY modify these paths:

- `src/wubu_omni_world.c`

Do NOT edit `Makefile`, `src/wubu_main.c`, `include/wubu_model.h`, or
`scripts/wubu_regression_eval.sh` unless that exact path is listed above.
Shared integration files are reserved for the lane that owns them in this wave;
cross-lane edits are the #1 cause of merge conflicts and are forbidden here.

## Gaps assigned to this lane

### GAP-0791 (P0, original wave 1)

- **File:** `src/wubu_omni_world.c`
- **Weakness:** Cross-modal lifting uses static rotation matrices and missing-modality shells without learnable alignment or per-modality curvature adaptation. Boundary coverage for wubu_world_tree_lift, wubu_world_modality_lift, wubu_world_transport_cross, wubu_world_shell_schedule is missing for empty, singleton, unaligned, non-multiple-width, and capacity-limit inputs.
- **Fix:** Make modality alignments learnable, gate missing shells, and adapt curvature per modality from config. Add explicit boundary cases and scalar fallbacks for each edge shape, returning deterministic error codes.
- **Metric target:** >= 5% alignment accuracy gain and 0 NaN when a modality is absent; all 1,000 boundary and fuzz lengths handled with 0 memory faults and 100% pass

### GAP-0792 (P0, original wave 1)

- **File:** `src/wubu_omni_world.c`
- **Weakness:** Cross-modal lifting uses static rotation matrices and missing-modality shells without learnable alignment or per-modality curvature adaptation. No finite-value, norm, or epsilon guard exists around wubu_world_tree_lift, wubu_world_modality_lift, wubu_world_transport_cross, wubu_world_shell_schedule at curvature and scale extremes, so NaN/Inf can propagate silently.
- **Fix:** Make modality alignments learnable, gate missing shells, and adapt curvature per modality from config. Add finite checks, config-derived norm clamps, epsilon floors, and early structured errors.
- **Metric target:** >= 5% alignment accuracy gain and 0 NaN when a modality is absent; 0 NaN/Inf over 10,000 randomized extreme-scale inputs and max_bn2 <= 0.999

### GAP-0793 (P0, original wave 2)

- **File:** `src/wubu_omni_world.c`
- **Weakness:** Cross-modal lifting uses static rotation matrices and missing-modality shells without learnable alignment or per-modality curvature adaptation. There is no independent differential or brute-force oracle for wubu_world_tree_lift, wubu_world_modality_lift, wubu_world_transport_cross, wubu_world_shell_schedule, so silent drift from the reference math is undetected.
- **Fix:** Make modality alignments learnable, gate missing shells, and adapt curvature per modality from config. Add finite-difference or brute-force reference tests for wubu_world_tree_lift, wubu_world_modality_lift, wubu_world_transport_cross, wubu_world_shell_schedule over multiple seeds with tolerance assertions.
- **Metric target:** >= 5% alignment accuracy gain and 0 NaN when a modality is absent; max relative error <= 1e-4 for numeric paths and exact match 100% for discrete paths

### GAP-0794 (P0, original wave 2)

- **File:** `src/wubu_omni_world.c`
- **Weakness:** Cross-modal lifting uses static rotation matrices and missing-modality shells without learnable alignment or per-modality curvature adaptation. No deterministic malformed-input fuzz or regression fixture is wired into the gate for wubu_world_tree_lift, wubu_world_modality_lift, wubu_world_transport_cross, wubu_world_shell_schedule.
- **Fix:** Make modality alignments learnable, gate missing shells, and adapt curvature per modality from config. Add a deterministic fuzz corpus and fast regression fixture for wubu_world_tree_lift, wubu_world_modality_lift, wubu_world_transport_cross, wubu_world_shell_schedule to scripts/wubu_regression_eval.sh.
- **Metric target:** >= 5% alignment accuracy gain and 0 NaN when a modality is absent; fuzz and regression gate 100% pass in <= 2 s per suite with 0 leaks or sanitizer findings

### GAP-0795 (P1, original wave 3)

- **File:** `src/wubu_omni_world.c`
- **Weakness:** Cross-modal lifting uses static rotation matrices and missing-modality shells without learnable alignment or per-modality curvature adaptation. The wubu_world_tree_lift, wubu_world_modality_lift, wubu_world_transport_cross, wubu_world_shell_schedule hot path remains scalar with no runtime AVX2/AVX-512 dispatch or blocked reduction.
- **Fix:** Make modality alignments learnable, gate missing shells, and adapt curvature per modality from config. Add AVX2 and AVX-512 kernels behind runtime ISA dispatch, keep a scalar oracle, and block loops for cache reuse.
- **Metric target:** >= 5% alignment accuracy gain and 0 NaN when a modality is absent; >= 2.0x throughput vs current scalar path on a representative 4M-element workload

### GAP-0796 (P1, original wave 3)

- **File:** `src/wubu_omni_world.c`
- **Weakness:** Cross-modal lifting uses static rotation matrices and missing-modality shells without learnable alignment or per-modality curvature adaptation. The wubu_world_tree_lift, wubu_world_modality_lift, wubu_world_transport_cross, wubu_world_shell_schedule path repeatedly reads unpacked, unaligned buffers and allocates scratch per call, increasing cache misses and RSS.
- **Fix:** Make modality alignments learnable, gate missing shells, and adapt curvature per modality from config. Pack operands into 64-byte-aligned tiled buffers, hoist invariants, and use caller-provided bounded scratch.
- **Metric target:** >= 5% alignment accuracy gain and 0 NaN when a modality is absent; >= 30% lower peak RSS and >= 1.5x cache efficiency on a 4096-token batch

### GAP-0797 (P1, original wave 4)

- **File:** `src/wubu_omni_world.c`
- **Weakness:** Cross-modal lifting uses static rotation matrices and missing-modality shells without learnable alignment or per-modality curvature adaptation. Only an f32 path exists for wubu_world_tree_lift, wubu_world_modality_lift, wubu_world_transport_cross, wubu_world_shell_schedule; there is no error-bounded fp16/int8/ternary or compact-encoding variant for edge deployment.
- **Fix:** Make modality alignments learnable, gate missing shells, and adapt curvature per modality from config. Add quantized or compact variants with per-row scales and measure error against the f32 or canonical oracle.
- **Metric target:** >= 5% alignment accuracy gain and 0 NaN when a modality is absent; <= 2% relative error, 100% bit-exact roundtrip, and >= 1.5x throughput at reduced bytes

### GAP-0798 (P1, original wave 4)

- **File:** `src/wubu_omni_world.c`
- **Weakness:** Cross-modal lifting uses static rotation matrices and missing-modality shells without learnable alignment or per-modality curvature adaptation. Thresholds in wubu_world_tree_lift, wubu_world_modality_lift, wubu_world_transport_cross, wubu_world_shell_schedule are literal constants with no WuBuConfig field, CLI parsing, or range validation.
- **Fix:** Make modality alignments learnable, gate missing shells, and adapt curvature per modality from config. Move every threshold into WuBuConfig, parse a CLI override, validate ranges, and include it in the config fingerprint.
- **Metric target:** >= 5% alignment accuracy gain and 0 NaN when a modality is absent; 0 hardcoded thresholds in the audited path and 100% config/CLI roundtrip pass

### GAP-0799 (P2, original wave 5)

- **File:** `src/wubu_omni_world.c`
- **Weakness:** Cross-modal lifting uses static rotation matrices and missing-modality shells without learnable alignment or per-modality curvature adaptation. The wubu_world_tree_lift, wubu_world_modality_lift, wubu_world_transport_cross, wubu_world_shell_schedule path emits no structured counters, so regressions in errors, cycles, or memory are invisible to scorecards.
- **Fix:** Make modality alignments learnable, gate missing shells, and adapt curvature per modality from config. Emit per-call counters, timing, and error totals into the scorecard/history JSONL with bounded cardinality.
- **Metric target:** >= 5% alignment accuracy gain and 0 NaN when a modality is absent; 100% required JSON fields populated with <= 1% runtime overhead

### GAP-0800 (P2, original wave 5)

- **File:** `src/wubu_omni_world.c`
- **Weakness:** Cross-modal lifting uses static rotation matrices and missing-modality shells without learnable alignment or per-modality curvature adaptation. State or configuration for wubu_world_tree_lift, wubu_world_modality_lift, wubu_world_transport_cross, wubu_world_shell_schedule is not serialized and replay-verified, preventing reproducible resume.
- **Fix:** Make modality alignments learnable, gate missing shells, and adapt curvature per modality from config. Add a CRC-protected self-describing checkpoint section and replay identical inputs after reload.
- **Metric target:** >= 5% alignment accuracy gain and 0 NaN when a modality is absent; 100% bit-exact state roundtrip and 100% corrupt-CRC rejection

## Required gates (run inside this worktree)

- `make clean && make -j4 all && make -j4 fast` (0 warnings, `-Werror`)
- `make -j4 test` (100% pass)
- `make -j4 san` (ASan + UBSan + LSan, 0 leaks, 0 UB)
- `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` (100% pass)
- `python3 scripts/wubu_gap_orchestrator.py --self-test`

Commit cleanly on your branch. Do not push. Do not rewrite history.
