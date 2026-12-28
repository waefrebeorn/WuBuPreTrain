# Merge lane: integrate Gate AH fastpath kernel fusion (phase7_l3) into main

You are in a fresh git worktree on branch `merge/phase7-l3` created from main (72286be, which has Gates A1..Z, AA..AE incl. X, AC, AE and the Phase 6 red-team audit) of ~ WuBu ~ (C11).

Goal: merge `feat/phase7-l3-fastpath-kernel-fusion` (7be3531: include/wubu_fastpath.h, src/wubu_fastpath.c, WuBuConfig.fastpath routing in src/wubu_model.c, tests/test_fastpath.c, scripts/wubu_fastpath_gate.py, docs/FASTPATH.md, Gate AH) into this branch.

Rules:
- Known conflicts: Makefile, scripts/check_all_headers.sh, scripts/wubu_regression_eval.sh. Resolve by UNION: keep every target, test suite, header (both wubu_fastgemm.h AND wubu_fastpath.h, wubu_wizard_train.h, etc.), and gate (A1, A2, AA, AB, AC, AD, AE, AH, B..Z incl. U and X). Never drop a gate or test. JSON stays valid. No gate-letter collisions; every gate stays numerically fail-closed.
- Check src/wubu_model.c auto-merge for semantic correctness (fastpath=0 must preserve exact prior path; fastpath=1 must cover RMSNorm fwd/bwd and CE/softmax sites that exist on main).
- No version numbers in names, no hardcoded hyperparameters, no secrets, no built binaries committed. Remove untracked test_* binaries before finishing.
- Update README.md (status section, docs index, headline benchmarks with measured Gate AH numbers and honest caveats: CPU-only, measured on this box's ISA, not yet red-team audited) and docs/FASTPATH.md as needed.
- Verify: `make clean && make -j4 all && make -j4 fast` (0 warnings), `make -j4 test`, `make -j4 san` (0 findings), `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` (all gates pass), `scripts/check_all_headers.sh --json` (ok). Fix real failures; never loosen gates.
- Commit "Merge Gate AH fastpath kernel fusion (phase7_l3)". Do NOT push. Final report: commit SHA, exact pass counts, caveats.
