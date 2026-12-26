# WuBu Swarm Wave Lane wave_09_lane_2

Wave: `wave_09`  |  Lane: 2  |  Priority mix: {"P0": 2, "P1": 8, "P2": 0}

## File locks (exclusive, conflict-free)

You may ONLY modify these paths:

- `src/wubu_riemann_opt.c`

Do NOT edit `Makefile`, `src/wubu_main.c`, `include/wubu_model.h`, or
`scripts/wubu_regression_eval.sh` unless that exact path is listed above.
Shared integration files are reserved for the lane that owns them in this wave;
cross-lane edits are the #1 cause of merge conflicts and are forbidden here.

## Gaps assigned to this lane

### GAP-0163 (P0, original wave 2)

- **File:** `src/wubu_riemann_opt.c`
- **Weakness:** SOAP runs a dense Jacobi eigensolver every step with a fixed sweep count and no warm-started eigenbasis transport between steps. There is no independent differential or brute-force oracle for wubu_riem_soap_step, wubu_riem_jacobi_eigh, wubu_riem_transport_frame, so silent drift from the reference math is undetected.
- **Fix:** Warm-start the eigenbasis, transport it through the tangent frame, and adapt the sweep count. Add finite-difference or brute-force reference tests for wubu_riem_soap_step, wubu_riem_jacobi_eigh, wubu_riem_transport_frame over multiple seeds with tolerance assertions.
- **Metric target:** >= 40% eigensolve time reduction and eigenvalue residual <= 1e-6; max relative error <= 1e-4 for numeric paths and exact match 100% for discrete paths

### GAP-0164 (P0, original wave 2)

- **File:** `src/wubu_riemann_opt.c`
- **Weakness:** SOAP runs a dense Jacobi eigensolver every step with a fixed sweep count and no warm-started eigenbasis transport between steps. No deterministic malformed-input fuzz or regression fixture is wired into the gate for wubu_riem_soap_step, wubu_riem_jacobi_eigh, wubu_riem_transport_frame.
- **Fix:** Warm-start the eigenbasis, transport it through the tangent frame, and adapt the sweep count. Add a deterministic fuzz corpus and fast regression fixture for wubu_riem_soap_step, wubu_riem_jacobi_eigh, wubu_riem_transport_frame to scripts/wubu_regression_eval.sh.
- **Metric target:** >= 40% eigensolve time reduction and eigenvalue residual <= 1e-6; fuzz and regression gate 100% pass in <= 2 s per suite with 0 leaks or sanitizer findings

### GAP-0145 (P1, original wave 3)

- **File:** `src/wubu_riemann_opt.c`
- **Weakness:** Riemannian Adam rebinds curvature by resetting moments without transport, and decoupled decay has no projection back into the ball. The wubu_riem_adam_step, wubu_riem_adam_rebind_curvature, wubu_riem_decoupled_weight_decay hot path remains scalar with no runtime AVX2/AVX-512 dispatch or blocked reduction.
- **Fix:** Parallel-transport first and second moments across curvature changes and project decayed parameters back into the ball. Add AVX2 and AVX-512 kernels behind runtime ISA dispatch, keep a scalar oracle, and block loops for cache reuse.
- **Metric target:** 0 boundary violations and <= 1e-4 moment transport relative error over 10k rebinds; >= 2.0x throughput vs current scalar path on a representative 4M-element workload

### GAP-0146 (P1, original wave 3)

- **File:** `src/wubu_riemann_opt.c`
- **Weakness:** Riemannian Adam rebinds curvature by resetting moments without transport, and decoupled decay has no projection back into the ball. The wubu_riem_adam_step, wubu_riem_adam_rebind_curvature, wubu_riem_decoupled_weight_decay path repeatedly reads unpacked, unaligned buffers and allocates scratch per call, increasing cache misses and RSS.
- **Fix:** Parallel-transport first and second moments across curvature changes and project decayed parameters back into the ball. Pack operands into 64-byte-aligned tiled buffers, hoist invariants, and use caller-provided bounded scratch.
- **Metric target:** 0 boundary violations and <= 1e-4 moment transport relative error over 10k rebinds; >= 30% lower peak RSS and >= 1.5x cache efficiency on a 4096-token batch

### GAP-0155 (P1, original wave 3)

- **File:** `src/wubu_riemann_opt.c`
- **Weakness:** Tangent clipping converts to Euclidean space and back, and Muon orthogonalization does not account for the metric at the current point. The wubu_riem_muon_step, wubu_riem_riemannian_grad, wubu_riem_clip_tangent hot path remains scalar with no runtime AVX2/AVX-512 dispatch or blocked reduction.
- **Fix:** Implement metric-aware orthogonalization and a single-pass tangent clip with exact conformal scaling. Add AVX2 and AVX-512 kernels behind runtime ISA dispatch, keep a scalar oracle, and block loops for cache reuse.
- **Metric target:** >= 1.4x optimizer throughput and max tangent-norm error <= 1e-6; >= 2.0x throughput vs current scalar path on a representative 4M-element workload

### GAP-0156 (P1, original wave 3)

- **File:** `src/wubu_riemann_opt.c`
- **Weakness:** Tangent clipping converts to Euclidean space and back, and Muon orthogonalization does not account for the metric at the current point. The wubu_riem_muon_step, wubu_riem_riemannian_grad, wubu_riem_clip_tangent path repeatedly reads unpacked, unaligned buffers and allocates scratch per call, increasing cache misses and RSS.
- **Fix:** Implement metric-aware orthogonalization and a single-pass tangent clip with exact conformal scaling. Pack operands into 64-byte-aligned tiled buffers, hoist invariants, and use caller-provided bounded scratch.
- **Metric target:** >= 1.4x optimizer throughput and max tangent-norm error <= 1e-6; >= 30% lower peak RSS and >= 1.5x cache efficiency on a 4096-token batch

### GAP-0165 (P1, original wave 3)

- **File:** `src/wubu_riemann_opt.c`
- **Weakness:** SOAP runs a dense Jacobi eigensolver every step with a fixed sweep count and no warm-started eigenbasis transport between steps. The wubu_riem_soap_step, wubu_riem_jacobi_eigh, wubu_riem_transport_frame hot path remains scalar with no runtime AVX2/AVX-512 dispatch or blocked reduction.
- **Fix:** Warm-start the eigenbasis, transport it through the tangent frame, and adapt the sweep count. Add AVX2 and AVX-512 kernels behind runtime ISA dispatch, keep a scalar oracle, and block loops for cache reuse.
- **Metric target:** >= 40% eigensolve time reduction and eigenvalue residual <= 1e-6; >= 2.0x throughput vs current scalar path on a representative 4M-element workload

### GAP-0166 (P1, original wave 3)

- **File:** `src/wubu_riemann_opt.c`
- **Weakness:** SOAP runs a dense Jacobi eigensolver every step with a fixed sweep count and no warm-started eigenbasis transport between steps. The wubu_riem_soap_step, wubu_riem_jacobi_eigh, wubu_riem_transport_frame path repeatedly reads unpacked, unaligned buffers and allocates scratch per call, increasing cache misses and RSS.
- **Fix:** Warm-start the eigenbasis, transport it through the tangent frame, and adapt the sweep count. Pack operands into 64-byte-aligned tiled buffers, hoist invariants, and use caller-provided bounded scratch.
- **Metric target:** >= 40% eigensolve time reduction and eigenvalue residual <= 1e-6; >= 30% lower peak RSS and >= 1.5x cache efficiency on a 4096-token batch

### GAP-0147 (P1, original wave 4)

- **File:** `src/wubu_riemann_opt.c`
- **Weakness:** Riemannian Adam rebinds curvature by resetting moments without transport, and decoupled decay has no projection back into the ball. Only an f32 path exists for wubu_riem_adam_step, wubu_riem_adam_rebind_curvature, wubu_riem_decoupled_weight_decay; there is no error-bounded fp16/int8/ternary or compact-encoding variant for edge deployment.
- **Fix:** Parallel-transport first and second moments across curvature changes and project decayed parameters back into the ball. Add quantized or compact variants with per-row scales and measure error against the f32 or canonical oracle.
- **Metric target:** 0 boundary violations and <= 1e-4 moment transport relative error over 10k rebinds; <= 2% relative error, 100% bit-exact roundtrip, and >= 1.5x throughput at reduced bytes

### GAP-0148 (P1, original wave 4)

- **File:** `src/wubu_riemann_opt.c`
- **Weakness:** Riemannian Adam rebinds curvature by resetting moments without transport, and decoupled decay has no projection back into the ball. Thresholds in wubu_riem_adam_step, wubu_riem_adam_rebind_curvature, wubu_riem_decoupled_weight_decay are literal constants with no WuBuConfig field, CLI parsing, or range validation.
- **Fix:** Parallel-transport first and second moments across curvature changes and project decayed parameters back into the ball. Move every threshold into WuBuConfig, parse a CLI override, validate ranges, and include it in the config fingerprint.
- **Metric target:** 0 boundary violations and <= 1e-4 moment transport relative error over 10k rebinds; 0 hardcoded thresholds in the audited path and 100% config/CLI roundtrip pass

## Required gates (run inside this worktree)

- `make clean && make -j4 all && make -j4 fast` (0 warnings, `-Werror`)
- `make -j4 test` (100% pass)
- `make -j4 san` (ASan + UBSan + LSan, 0 leaks, 0 UB)
- `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` (100% pass)
- `python3 scripts/wubu_gap_orchestrator.py --self-test`

Commit cleanly on your branch. Do not push. Do not rewrite history.
