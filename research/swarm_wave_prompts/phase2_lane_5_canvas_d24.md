# Phase 2 Lane 5: Close Gate S Charge D24 (2D Canvas Diffusion Monotonic Conditional Log-Likelihood)
Owned files (disjoint): `src/wubu_flex_infer.c`, `tests/test_flex_infer.c`.
Goal:
1. D24 (`NEEDS_STRONGER_GATE`): Record mean conditional log-likelihood after each unmasking step in 2D Canvas masked diffusion (`src/wubu_flex_infer.c`).
2. Add a strict test in `tests/test_flex_infer.c` asserting non-decreasing conditional log-likelihood across unmasking steps (proving generative likelihood improvement rather than a heuristic).
Exit criteria: `make -j4 test`, `make -j4 san`, and `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` 100% PASS; commit cleanly on branch.
