# Merge lane: integrate phase4_l3 + phase5_l3 into main

You are in a fresh git worktree on branch `merge/phase4l3-phase5l3` created from current `main` (70e50d7) of ~ WuBu ~ (C11).

Goal: merge `feat/phase5-l3-redteam-convergence-audit` (which already contains `feat/phase4-l3-wizard-native-train` and phase4_l1) into this branch, resolving ALL conflicts.

Known conflicts: Makefile, docs/DEVILS_ADVOCACY_REPORT.md, research/devils_advocacy_docket.json, scripts/check_all_headers.sh, scripts/wubu_devils_advocate.py, possibly scripts/wubu_regression_eval.sh.

Rules:
- Resolve by UNION: keep every target, test suite, gate, docket entry and header from BOTH main (phase5 l2/l4/l5 work) and the branch. Never drop a gate or test. JSON must stay valid (python3 -m json.tool). Gate letters in wubu_regression_eval.sh must not collide; renumber the newcomer if two gates share a letter, and keep each gate failing numerically.
- No version numbers in names, no hardcoded hyperparameters, no secrets, no built binaries committed.
- Then run: `make clean && make -j4 test`, `make -j4 san` (only the pre-existing WUBU_SAN_KNOWN_DEFECTS=byte_patch allowed), `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` — ALL must pass. Fix real failures; do not loosen gates.
- Commit with message "Merge phase4_l3 wizard-native train + phase5_l3 red-team audit into main". Do NOT push. Leave the tree clean.
- Write a short final report with exact pass counts.
