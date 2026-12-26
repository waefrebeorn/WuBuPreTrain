# Phase 3 Lane 2: Wire wubu_gpu_backend.c & test_wubu_gpu_backend into Makefile & Regression Gate
Owned files (disjoint): `Makefile`, `scripts/wubu_regression_eval.sh`, `tests/test_wubu_gpu_backend.c`.
Goal:
1. Wire `src/wubu_gpu_backend.c` into `Makefile` (`SRCS` / `TEST_SUITES`) so `test_wubu_gpu_backend` compiles under `-Werror`, `make test`, and `make san` (ASan/UBSan/LSan) automatically.
2. Add GPU backend CPU-fallback parity + AetherHub orchestrator unit test verification (`tests/test_wubu_gpu_orchestrator.py`) to `scripts/wubu_regression_eval.sh`.
Exit criteria: `make -j4 test`, `make -j4 san`, and `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` 100% PASS; commit cleanly on branch.
