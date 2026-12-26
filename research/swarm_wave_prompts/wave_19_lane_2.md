# WuBu Swarm Wave Lane wave_19_lane_2

Wave: `wave_19`  |  Lane: 2  |  Priority mix: {"P0": 0, "P1": 4, "P2": 6}

## File locks (exclusive, conflict-free)

You may ONLY modify these paths:

- `src/wubu_riemann_opt.c`

Do NOT edit `Makefile`, `src/wubu_main.c`, `include/wubu_model.h`, or
`scripts/wubu_regression_eval.sh` unless that exact path is listed above.
Shared integration files are reserved for the lane that owns them in this wave;
cross-lane edits are the #1 cause of merge conflicts and are forbidden here.

## Gaps assigned to this lane

### GAP-0157 (P1, original wave 4)

- **File:** `src/wubu_riemann_opt.c`
- **Weakness:** Tangent clipping converts to Euclidean space and back, and Muon orthogonalization does not account for the metric at the current point. Only an f32 path exists for wubu_riem_muon_step, wubu_riem_riemannian_grad, wubu_riem_clip_tangent; there is no error-bounded fp16/int8/ternary or compact-encoding variant for edge deployment.
- **Fix:** Implement metric-aware orthogonalization and a single-pass tangent clip with exact conformal scaling. Add quantized or compact variants with per-row scales and measure error against the f32 or canonical oracle.
- **Metric target:** >= 1.4x optimizer throughput and max tangent-norm error <= 1e-6; <= 2% relative error, 100% bit-exact roundtrip, and >= 1.5x throughput at reduced bytes

### GAP-0158 (P1, original wave 4)

- **File:** `src/wubu_riemann_opt.c`
- **Weakness:** Tangent clipping converts to Euclidean space and back, and Muon orthogonalization does not account for the metric at the current point. Thresholds in wubu_riem_muon_step, wubu_riem_riemannian_grad, wubu_riem_clip_tangent are literal constants with no WuBuConfig field, CLI parsing, or range validation.
- **Fix:** Implement metric-aware orthogonalization and a single-pass tangent clip with exact conformal scaling. Move every threshold into WuBuConfig, parse a CLI override, validate ranges, and include it in the config fingerprint.
- **Metric target:** >= 1.4x optimizer throughput and max tangent-norm error <= 1e-6; 0 hardcoded thresholds in the audited path and 100% config/CLI roundtrip pass

### GAP-0167 (P1, original wave 4)

- **File:** `src/wubu_riemann_opt.c`
- **Weakness:** SOAP runs a dense Jacobi eigensolver every step with a fixed sweep count and no warm-started eigenbasis transport between steps. Only an f32 path exists for wubu_riem_soap_step, wubu_riem_jacobi_eigh, wubu_riem_transport_frame; there is no error-bounded fp16/int8/ternary or compact-encoding variant for edge deployment.
- **Fix:** Warm-start the eigenbasis, transport it through the tangent frame, and adapt the sweep count. Add quantized or compact variants with per-row scales and measure error against the f32 or canonical oracle.
- **Metric target:** >= 40% eigensolve time reduction and eigenvalue residual <= 1e-6; <= 2% relative error, 100% bit-exact roundtrip, and >= 1.5x throughput at reduced bytes

### GAP-0168 (P1, original wave 4)

- **File:** `src/wubu_riemann_opt.c`
- **Weakness:** SOAP runs a dense Jacobi eigensolver every step with a fixed sweep count and no warm-started eigenbasis transport between steps. Thresholds in wubu_riem_soap_step, wubu_riem_jacobi_eigh, wubu_riem_transport_frame are literal constants with no WuBuConfig field, CLI parsing, or range validation.
- **Fix:** Warm-start the eigenbasis, transport it through the tangent frame, and adapt the sweep count. Move every threshold into WuBuConfig, parse a CLI override, validate ranges, and include it in the config fingerprint.
- **Metric target:** >= 40% eigensolve time reduction and eigenvalue residual <= 1e-6; 0 hardcoded thresholds in the audited path and 100% config/CLI roundtrip pass

### GAP-0149 (P2, original wave 5)

- **File:** `src/wubu_riemann_opt.c`
- **Weakness:** Riemannian Adam rebinds curvature by resetting moments without transport, and decoupled decay has no projection back into the ball. The wubu_riem_adam_step, wubu_riem_adam_rebind_curvature, wubu_riem_decoupled_weight_decay path emits no structured counters, so regressions in errors, cycles, or memory are invisible to scorecards.
- **Fix:** Parallel-transport first and second moments across curvature changes and project decayed parameters back into the ball. Emit per-call counters, timing, and error totals into the scorecard/history JSONL with bounded cardinality.
- **Metric target:** 0 boundary violations and <= 1e-4 moment transport relative error over 10k rebinds; 100% required JSON fields populated with <= 1% runtime overhead

### GAP-0150 (P2, original wave 5)

- **File:** `src/wubu_riemann_opt.c`
- **Weakness:** Riemannian Adam rebinds curvature by resetting moments without transport, and decoupled decay has no projection back into the ball. State or configuration for wubu_riem_adam_step, wubu_riem_adam_rebind_curvature, wubu_riem_decoupled_weight_decay is not serialized and replay-verified, preventing reproducible resume.
- **Fix:** Parallel-transport first and second moments across curvature changes and project decayed parameters back into the ball. Add a CRC-protected self-describing checkpoint section and replay identical inputs after reload.
- **Metric target:** 0 boundary violations and <= 1e-4 moment transport relative error over 10k rebinds; 100% bit-exact state roundtrip and 100% corrupt-CRC rejection

### GAP-0159 (P2, original wave 5)

- **File:** `src/wubu_riemann_opt.c`
- **Weakness:** Tangent clipping converts to Euclidean space and back, and Muon orthogonalization does not account for the metric at the current point. The wubu_riem_muon_step, wubu_riem_riemannian_grad, wubu_riem_clip_tangent path emits no structured counters, so regressions in errors, cycles, or memory are invisible to scorecards.
- **Fix:** Implement metric-aware orthogonalization and a single-pass tangent clip with exact conformal scaling. Emit per-call counters, timing, and error totals into the scorecard/history JSONL with bounded cardinality.
- **Metric target:** >= 1.4x optimizer throughput and max tangent-norm error <= 1e-6; 100% required JSON fields populated with <= 1% runtime overhead

### GAP-0160 (P2, original wave 5)

- **File:** `src/wubu_riemann_opt.c`
- **Weakness:** Tangent clipping converts to Euclidean space and back, and Muon orthogonalization does not account for the metric at the current point. State or configuration for wubu_riem_muon_step, wubu_riem_riemannian_grad, wubu_riem_clip_tangent is not serialized and replay-verified, preventing reproducible resume.
- **Fix:** Implement metric-aware orthogonalization and a single-pass tangent clip with exact conformal scaling. Add a CRC-protected self-describing checkpoint section and replay identical inputs after reload.
- **Metric target:** >= 1.4x optimizer throughput and max tangent-norm error <= 1e-6; 100% bit-exact state roundtrip and 100% corrupt-CRC rejection

### GAP-0169 (P2, original wave 5)

- **File:** `src/wubu_riemann_opt.c`
- **Weakness:** SOAP runs a dense Jacobi eigensolver every step with a fixed sweep count and no warm-started eigenbasis transport between steps. The wubu_riem_soap_step, wubu_riem_jacobi_eigh, wubu_riem_transport_frame path emits no structured counters, so regressions in errors, cycles, or memory are invisible to scorecards.
- **Fix:** Warm-start the eigenbasis, transport it through the tangent frame, and adapt the sweep count. Emit per-call counters, timing, and error totals into the scorecard/history JSONL with bounded cardinality.
- **Metric target:** >= 40% eigensolve time reduction and eigenvalue residual <= 1e-6; 100% required JSON fields populated with <= 1% runtime overhead

### GAP-0170 (P2, original wave 5)

- **File:** `src/wubu_riemann_opt.c`
- **Weakness:** SOAP runs a dense Jacobi eigensolver every step with a fixed sweep count and no warm-started eigenbasis transport between steps. State or configuration for wubu_riem_soap_step, wubu_riem_jacobi_eigh, wubu_riem_transport_frame is not serialized and replay-verified, preventing reproducible resume.
- **Fix:** Warm-start the eigenbasis, transport it through the tangent frame, and adapt the sweep count. Add a CRC-protected self-describing checkpoint section and replay identical inputs after reload.
- **Metric target:** >= 40% eigensolve time reduction and eigenvalue residual <= 1e-6; 100% bit-exact state roundtrip and 100% corrupt-CRC rejection

## Required gates (run inside this worktree)

- `make clean && make -j4 all && make -j4 fast` (0 warnings, `-Werror`)
- `make -j4 test` (100% pass)
- `make -j4 san` (ASan + UBSan + LSan, 0 leaks, 0 UB)
- `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` (100% pass)
- `python3 scripts/wubu_gap_orchestrator.py --self-test`

Commit cleanly on your branch. Do not push. Do not rewrite history.
