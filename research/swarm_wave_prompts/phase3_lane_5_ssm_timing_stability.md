# Phase 3 Lane 5: Eliminate Wall-Clock Preemption Flake in test_ball_ssm.c:1432 Without Loosening Bounds
Owned files (disjoint): `tests/test_ball_ssm.c`.
Goal:
1. Keep the strict `ratio < 8.0` O(N) complexity bound in `test_hybrid_model_linear_scaling` (`tests/test_ball_ssm.c:1432`), do NOT loosen the bound.
2. Replace single-sample ~2 ms wall-clock timing with `CLOCK_THREAD_CPUTIME_ID` (or median-of-5 runs with warmup) so 5-worker CPU contention never causes spurious OS-preemption flakes while any real O(N^2) regression still fails immediately.
3. Verify 10/10 back-to-back runs pass 227/227 under load.
Exit criteria: `make -j4 test`, `make -j4 san`, and `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` 100% PASS; commit cleanly on branch.
