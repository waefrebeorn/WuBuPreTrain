# Phase 2 Lane 2: Close Gate S Charges D16 & D18 (1.2M/8M Scaling + Hot-Path SIMD RMSNorm/Softmax)
Owned files (disjoint): `src/wubu_kernels.c`, `include/wubu_kernels.h`, `src/wubu_model.c`, `tests/test_kernels.c`.
Goal:
1. D16 (`NEEDS_STRONGER_GATE`): Add a deterministic 1.2M-param / 8M-param throughput benchmark (1 vs 4 workers) verifying positive scaling and no regression under contention.
2. D18 (`NEEDS_STRONGER_GATE`): Wire `wubu_krmsnorm_f32` and fused SIMD softmax kernels into `src/wubu_model.c` hot path (replacing scalar transcendental loops) and add a micro-benchmark in `tests/test_kernels.c` proving verified SIMD speedup over scalar reference with exact numeric parity (`< 1e-5`).
Exit criteria: `make -j4 test`, `make -j4 san`, and `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` 100% PASS; commit cleanly on branch.
