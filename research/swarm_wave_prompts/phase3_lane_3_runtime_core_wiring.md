# Phase 3 Lane 3: Wire Island Core Subsystems into Live wubu_main.c (No Island Modules)
Owned files (disjoint): `src/wubu_main.c`, `include/wubu_model.h`.
Goal:
1. Wire tested core headers (`wubu_ball_ttc.h`, `wubu_curriculum.h`, `wubu_elastic_loop.h`, `wubu_riemann_opt.h`) into live `wubu_main.c` CLI flags (`--elr-one-loop-frac`, `--riemann-opt`, `--curriculum`, `--ttc-budget`) with real runtime execution paths (zero stubbed flags).
2. Prove end-to-end 200-step BPC convergence and `max_bn2 < 0.80` on live `wubu_fast`.
Exit criteria: `make -j4 all && make -j4 fast && make -j4 test && make -j4 san && STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` 100% PASS; commit cleanly on branch.
