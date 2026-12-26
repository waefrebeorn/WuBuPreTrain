# Phase 2 Lane 3: Close Gate S Charge D19 (3-Cycle Bidirectional Physics Grow/Shrink Stability)
Owned files (disjoint): `tests/test_physics_scale.c`, `src/wubu_space.c`.
Goal:
1. D19 (`NEEDS_STRONGER_GATE`): Add a strict 3-cycle `grow -> train -> shrink -> train -> grow -> train -> shrink` regression in `tests/test_physics_scale.c`.
2. Assert bounded loss drift, zero NaN/Inf, interior ball closure (`bn2 < 0.80`), exact parameter count restoration, and zero ASan/LSan memory leaks across all 3 cycles.
Exit criteria: `make -j4 test`, `make -j4 san`, and `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` 100% PASS; commit cleanly on branch.
