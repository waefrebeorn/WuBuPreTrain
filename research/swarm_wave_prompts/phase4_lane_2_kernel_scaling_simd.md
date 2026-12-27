# Phase 4 Lane 2: Close Gate S Charges D16 and D18 (Large-Shape Scaling + Hot-Path SIMD RMSNorm/Softmax)
Owned files (disjoint): `src/wubu_kernels.c`, `include/wubu_kernels.h`, `src/wubu_model.c`, `tests/test_kernels.c`, `docs/CPU_TRAINING_SPEEDUP.md`, `scripts/wubu_kernel_scaling_gate.py` (new).
Shared hot-file anchors (append-only, unique to this lane): `Makefile` phony target `eval-kernel-scaling`; `scripts/wubu_regression_eval.sh` Gate `W` (`gate_W`, `[W]="E"`, `GATE_ORDER`/`SCHEDULE_ORDER` entry) and `CONFIG_SPEC` keys `gate_w_*`.
Goal:
1. D16 (`NEEDS_STRONGER_GATE`, GEMM scaling): Add a deterministic large-shape throughput benchmark for `wubu_kfast_gemm_f32` at roughly 1.2M-parameter and 8M-parameter shapes, measured 1 worker vs 4 workers on the same host; fail if 4-worker throughput does not scale.
2. D18 (`NEEDS_STRONGER_GATE`, scalar bottleneck): Wire `wubu_krmsnorm_f32` and the fused SIMD softmax kernel into the `src/wubu_model.c` hot path (no scalar transcendental fallback on the hot path), and add a `tests/test_kernels.c` micro-benchmark that compares kernel vs scalar reference with numeric parity.
3. `scripts/wubu_kernel_scaling_gate.py` runs both benchmarks, emits strict JSON, and exits non-zero when any threshold is missed; `docs/CPU_TRAINING_SPEEDUP.md` records the before/after numbers.
Strict numeric failing gates (fail loudly, never warn):
- Fail if `speedup_4w(1.2M) < gate_w_scale_ratio_1m` (default `1.5`) or `speedup_4w(8M) < gate_w_scale_ratio_8m` (default `2.0`).
- Fail if 4-worker per-core throughput drops more than `gate_w_contention_max_drop` (default `0.10`) versus 1-worker per-core throughput on either shape.
- Fail if RMSNorm or softmax kernel speedup over the scalar reference is below `gate_w_simd_speedup_min` (default `1.5`) or max relative error exceeds `gate_w_parity_max_rel` (default `1e-5`).
- Fail if the wired hot path still executes more than `gate_w_scalar_transcendental_max_calls` (default `5`) scalar `exp`/`log` calls per model forward on the benchmark shape.
- Fail on any NaN/Inf in benchmark outputs and on any sanitizer finding.
Sources / graph-hop (real URLs found via `keenable`):
- BLIS level-3 large-matrix multithreaded performance methodology — https://raw.githubusercontent.com/flame/blis/master/docs/Performance.md
- MarkFuse: fused kernels for RMSNorm/softmax-style Transformer ops — https://arxiv.org/pdf/2612.37354v1
Exit criteria: `make clean && make -j4 all && make -j4 fast` (0 warnings under `-Werror`), `make -j4 test`, `make -j4 san`, and `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` 100% PASS; commit cleanly on branch. Do not implement anything outside the owned files.
