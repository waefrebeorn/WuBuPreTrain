# Phase 3 Lane 1: Wire arXiv:2610.12582 ELR Full Features into wubu_ball_moe.c & wubu_fast
Owned files (disjoint): `src/wubu_ball_moe.c`, `include/wubu_ball_moe.h`, `tests/test_ball_moe.c`, `include/wubu_elastic_loop.h`.
Goal:
1. Implement MoE cross-loop route replay, `--elr-one-loop-frac 0.33` training schedule hook, and recursive WuBu-in-WuBu ball nesting inside `wubu_ball_moe.c` and `wubu_elastic_loop.h`.
2. Verify load-balance `CV < 0.05`, excess `MaxVio < 0.15`, and measurable loop-depth quality gain in `tests/test_ball_moe.c`.
Exit criteria: `make -j4 test`, `make -j4 san`, and `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` 100% PASS; commit cleanly on branch.
