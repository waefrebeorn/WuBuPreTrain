# Phase 2 Lane 4: Close Gate S Charge D22 (Multi-Layer Chained MLA Analytical Backward < 1e-6 FD)
Owned files (disjoint): `tests/test_mla_canvas.c`, `src/wubu_ball_attn.c`.
Goal:
1. D22 (`NEEDS_STRONGER_GATE`): Add a multi-layer chained MLA finite-difference gradient check at non-trivial curvature (`c != 0`) and `mla_rank > 0` in `tests/test_mla_canvas.c`.
2. Tighten the analytical-vs-FD tolerance gate to `< 1e-6` and fix any analytical gradient discrepancy found in `src/wubu_ball_attn.c`.
Exit criteria: `make -j4 test`, `make -j4 san`, and `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` 100% PASS; commit cleanly on branch.
