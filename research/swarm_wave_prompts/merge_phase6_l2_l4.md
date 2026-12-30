# Merge lane: integrate phase6_l2 (Gate AB) + phase6_l4 (Gate AD)

You are in a fresh git worktree on branch `merge/phase6-l2-l4` created from main (8a51424, which has Gate AA) of ~ WuBu ~ (C11).

Goal: union-merge these two finished branches into this branch:
1. `feat/phase6-l2-fastgemm-hyperbolic` (27d61f7): Gate AB, fused BitBall GEMM + Flash-Hyperbolic attention
2. `feat/phase6-l4-wubuos-agentic-kvfs` (9e31174): Gate AD, wubuos persistent agentic filesystem KV-cache + multi-turn tool use

Rules:
- Resolve by UNION. Keep every target, test suite, gate (A1..Z, AA, AB, AD), header, and docket entry from all sides. Never drop a gate or test. JSON stays valid. No gate-letter collisions; keep each gate failing numerically. Note that a parallel lane merges Gates X and AC into main, so do not reuse letters X or AC.
- No version numbers in names, no hardcoded hyperparameters, no secrets, no built binaries committed. Remove untracked test_* binaries before finishing.
- Verify: `make clean && make -j4 all && make -j4 fast` (0 warnings), `make -j4 test`, `make -j4 san` (0 findings), `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` (all gates pass), `scripts/check_all_headers.sh --json` (ok). Fix real failures; never loosen gates.
- Commit "Merge phase6_l2 (Gate AB) + phase6_l4 (Gate AD)". Do NOT push. Final report: commit SHA, exact pass counts, caveats.
