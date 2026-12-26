# Phase 3 Lane 4: Wire KVFS Pager, Hive Mesh, and Plato Absorb into Live CLI & Integration Tests
Owned files (disjoint): `src/wubu_kvfs_pager.c`, `src/wubu_hive_mesh.c`, `src/wubu_plato_absorb.c`, `tests/test_kvfs_pager.c`.
Goal:
1. Expose clean single-entry runtime hooks for `wubu_kvfs_pager`, `wubu_hive_mesh`, and `wubu_plato_absorb` and verify end-to-end integration against a real `.wubu` checkpoint without island-only mocks.
2. Verify zero leaks under `make san` and `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh`.
Exit criteria: `make -j4 test`, `make -j4 san`, and `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` 100% PASS; commit cleanly on branch.
