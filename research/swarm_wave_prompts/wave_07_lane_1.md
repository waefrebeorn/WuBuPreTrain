# WuBu Swarm Wave Lane wave_07_lane_1

Wave: `wave_07`  |  Lane: 1  |  Priority mix: {"P0": 10, "P1": 0, "P2": 0}

## File locks (exclusive, conflict-free)

You may ONLY modify these paths:

- `src/wubu_riemann_opt.c`

Do NOT edit `Makefile`, `src/wubu_main.c`, `include/wubu_model.h`, or
`scripts/wubu_regression_eval.sh` unless that exact path is listed above.
Shared integration files are reserved for the lane that owns them in this wave;
cross-lane edits are the #1 cause of merge conflicts and are forbidden here.

## Gaps assigned to this lane

### GAP-0141 (P0, original wave 1)

- **File:** `src/wubu_riemann_opt.c`
- **Weakness:** Riemannian Adam rebinds curvature by resetting moments without transport, and decoupled decay has no projection back into the ball. Boundary coverage for wubu_riem_adam_step, wubu_riem_adam_rebind_curvature, wubu_riem_decoupled_weight_decay is missing for empty, singleton, unaligned, non-multiple-width, and capacity-limit inputs.
- **Fix:** Parallel-transport first and second moments across curvature changes and project decayed parameters back into the ball. Add explicit boundary cases and scalar fallbacks for each edge shape, returning deterministic error codes.
- **Metric target:** 0 boundary violations and <= 1e-4 moment transport relative error over 10k rebinds; all 1,000 boundary and fuzz lengths handled with 0 memory faults and 100% pass

### GAP-0142 (P0, original wave 1)

- **File:** `src/wubu_riemann_opt.c`
- **Weakness:** Riemannian Adam rebinds curvature by resetting moments without transport, and decoupled decay has no projection back into the ball. No finite-value, norm, or epsilon guard exists around wubu_riem_adam_step, wubu_riem_adam_rebind_curvature, wubu_riem_decoupled_weight_decay at curvature and scale extremes, so NaN/Inf can propagate silently.
- **Fix:** Parallel-transport first and second moments across curvature changes and project decayed parameters back into the ball. Add finite checks, config-derived norm clamps, epsilon floors, and early structured errors.
- **Metric target:** 0 boundary violations and <= 1e-4 moment transport relative error over 10k rebinds; 0 NaN/Inf over 10,000 randomized extreme-scale inputs and max_bn2 <= 0.999

### GAP-0151 (P0, original wave 1)

- **File:** `src/wubu_riemann_opt.c`
- **Weakness:** Tangent clipping converts to Euclidean space and back, and Muon orthogonalization does not account for the metric at the current point. Boundary coverage for wubu_riem_muon_step, wubu_riem_riemannian_grad, wubu_riem_clip_tangent is missing for empty, singleton, unaligned, non-multiple-width, and capacity-limit inputs.
- **Fix:** Implement metric-aware orthogonalization and a single-pass tangent clip with exact conformal scaling. Add explicit boundary cases and scalar fallbacks for each edge shape, returning deterministic error codes.
- **Metric target:** >= 1.4x optimizer throughput and max tangent-norm error <= 1e-6; all 1,000 boundary and fuzz lengths handled with 0 memory faults and 100% pass

### GAP-0152 (P0, original wave 1)

- **File:** `src/wubu_riemann_opt.c`
- **Weakness:** Tangent clipping converts to Euclidean space and back, and Muon orthogonalization does not account for the metric at the current point. No finite-value, norm, or epsilon guard exists around wubu_riem_muon_step, wubu_riem_riemannian_grad, wubu_riem_clip_tangent at curvature and scale extremes, so NaN/Inf can propagate silently.
- **Fix:** Implement metric-aware orthogonalization and a single-pass tangent clip with exact conformal scaling. Add finite checks, config-derived norm clamps, epsilon floors, and early structured errors.
- **Metric target:** >= 1.4x optimizer throughput and max tangent-norm error <= 1e-6; 0 NaN/Inf over 10,000 randomized extreme-scale inputs and max_bn2 <= 0.999

### GAP-0161 (P0, original wave 1)

- **File:** `src/wubu_riemann_opt.c`
- **Weakness:** SOAP runs a dense Jacobi eigensolver every step with a fixed sweep count and no warm-started eigenbasis transport between steps. Boundary coverage for wubu_riem_soap_step, wubu_riem_jacobi_eigh, wubu_riem_transport_frame is missing for empty, singleton, unaligned, non-multiple-width, and capacity-limit inputs.
- **Fix:** Warm-start the eigenbasis, transport it through the tangent frame, and adapt the sweep count. Add explicit boundary cases and scalar fallbacks for each edge shape, returning deterministic error codes.
- **Metric target:** >= 40% eigensolve time reduction and eigenvalue residual <= 1e-6; all 1,000 boundary and fuzz lengths handled with 0 memory faults and 100% pass

### GAP-0162 (P0, original wave 1)

- **File:** `src/wubu_riemann_opt.c`
- **Weakness:** SOAP runs a dense Jacobi eigensolver every step with a fixed sweep count and no warm-started eigenbasis transport between steps. No finite-value, norm, or epsilon guard exists around wubu_riem_soap_step, wubu_riem_jacobi_eigh, wubu_riem_transport_frame at curvature and scale extremes, so NaN/Inf can propagate silently.
- **Fix:** Warm-start the eigenbasis, transport it through the tangent frame, and adapt the sweep count. Add finite checks, config-derived norm clamps, epsilon floors, and early structured errors.
- **Metric target:** >= 40% eigensolve time reduction and eigenvalue residual <= 1e-6; 0 NaN/Inf over 10,000 randomized extreme-scale inputs and max_bn2 <= 0.999

### GAP-0143 (P0, original wave 2)

- **File:** `src/wubu_riemann_opt.c`
- **Weakness:** Riemannian Adam rebinds curvature by resetting moments without transport, and decoupled decay has no projection back into the ball. There is no independent differential or brute-force oracle for wubu_riem_adam_step, wubu_riem_adam_rebind_curvature, wubu_riem_decoupled_weight_decay, so silent drift from the reference math is undetected.
- **Fix:** Parallel-transport first and second moments across curvature changes and project decayed parameters back into the ball. Add finite-difference or brute-force reference tests for wubu_riem_adam_step, wubu_riem_adam_rebind_curvature, wubu_riem_decoupled_weight_decay over multiple seeds with tolerance assertions.
- **Metric target:** 0 boundary violations and <= 1e-4 moment transport relative error over 10k rebinds; max relative error <= 1e-4 for numeric paths and exact match 100% for discrete paths

### GAP-0144 (P0, original wave 2)

- **File:** `src/wubu_riemann_opt.c`
- **Weakness:** Riemannian Adam rebinds curvature by resetting moments without transport, and decoupled decay has no projection back into the ball. No deterministic malformed-input fuzz or regression fixture is wired into the gate for wubu_riem_adam_step, wubu_riem_adam_rebind_curvature, wubu_riem_decoupled_weight_decay.
- **Fix:** Parallel-transport first and second moments across curvature changes and project decayed parameters back into the ball. Add a deterministic fuzz corpus and fast regression fixture for wubu_riem_adam_step, wubu_riem_adam_rebind_curvature, wubu_riem_decoupled_weight_decay to scripts/wubu_regression_eval.sh.
- **Metric target:** 0 boundary violations and <= 1e-4 moment transport relative error over 10k rebinds; fuzz and regression gate 100% pass in <= 2 s per suite with 0 leaks or sanitizer findings

### GAP-0153 (P0, original wave 2)

- **File:** `src/wubu_riemann_opt.c`
- **Weakness:** Tangent clipping converts to Euclidean space and back, and Muon orthogonalization does not account for the metric at the current point. There is no independent differential or brute-force oracle for wubu_riem_muon_step, wubu_riem_riemannian_grad, wubu_riem_clip_tangent, so silent drift from the reference math is undetected.
- **Fix:** Implement metric-aware orthogonalization and a single-pass tangent clip with exact conformal scaling. Add finite-difference or brute-force reference tests for wubu_riem_muon_step, wubu_riem_riemannian_grad, wubu_riem_clip_tangent over multiple seeds with tolerance assertions.
- **Metric target:** >= 1.4x optimizer throughput and max tangent-norm error <= 1e-6; max relative error <= 1e-4 for numeric paths and exact match 100% for discrete paths

### GAP-0154 (P0, original wave 2)

- **File:** `src/wubu_riemann_opt.c`
- **Weakness:** Tangent clipping converts to Euclidean space and back, and Muon orthogonalization does not account for the metric at the current point. No deterministic malformed-input fuzz or regression fixture is wired into the gate for wubu_riem_muon_step, wubu_riem_riemannian_grad, wubu_riem_clip_tangent.
- **Fix:** Implement metric-aware orthogonalization and a single-pass tangent clip with exact conformal scaling. Add a deterministic fuzz corpus and fast regression fixture for wubu_riem_muon_step, wubu_riem_riemannian_grad, wubu_riem_clip_tangent to scripts/wubu_regression_eval.sh.
- **Metric target:** >= 1.4x optimizer throughput and max tangent-norm error <= 1e-6; fuzz and regression gate 100% pass in <= 2 s per suite with 0 leaks or sanitizer findings

## Required gates (run inside this worktree)

- `make clean && make -j4 all && make -j4 fast` (0 warnings, `-Werror`)
- `make -j4 test` (100% pass)
- `make -j4 san` (ASan + UBSan + LSan, 0 leaks, 0 UB)
- `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` (100% pass)
- `python3 scripts/wubu_gap_orchestrator.py --self-test`

Commit cleanly on your branch. Do not push. Do not rewrite history.
