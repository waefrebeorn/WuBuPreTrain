# Merge lane: integrate Gate X + Gate AC union (merge/phase45-phase6l3), Gate AE (phase6_l5), and red-team Phase 6 audit

You are in a fresh git worktree on branch `merge/p45-p6l35-redteam` created from main (e5bfa81, which has Gates A1..Z, AA, AB, AD) of ~ WuBu ~ (C11).

Goal: union-merge these three finished branches into this branch, in this order:
1. `merge/phase45-phase6l3` (4262a0a): Gate X wizard-native train + Phase 3/4 red-team audit + Gate AC live bidirectional Parquet autoscaling, plus the deterministic created_unix wizard reload fix.
2. `feat/phase6-l5-aether-sync-omni-curator` (23990f5): Gate AE multi-pool AetherHub sync + Omni curation.
3. `audit/redteam-phase6` (9a5ef7e): red-team audit of Phase 6 gates AA/AB/AC (research/REDTEAM_PHASE6.md, findings JSON, and its created_unix fix — dedupe with #1's equivalent fix, keep one correct implementation).

Rules:
- Expected conflicts: Makefile, scripts/check_all_headers.sh, scripts/wubu_regression_eval.sh. Resolve by UNION. Keep every target, test suite, gate (A1..Z, AA, AB, AC, AD, AE), header, and docket entry from all sides. Never drop a gate or test. JSON stays valid. No gate-letter collisions; keep each gate failing numerically.
- No version numbers in names, no hardcoded hyperparameters, no secrets, no built binaries committed. Remove untracked test_* binaries before finishing.
- Update README.md and relevant docs/ to reflect Gates X, AC, AE and the red-team caveats honestly.
- Verify: `make clean && make -j4 all && make -j4 fast` (0 warnings), `make -j4 test`, `make -j4 san` (0 findings), `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` (all gates pass), `scripts/check_all_headers.sh --json` (ok). Fix real failures; never loosen gates.
- Commit "Merge Gate X + AC + AE + Phase 6 red-team audit". Do NOT push. Final report: commit SHA, exact pass counts, caveats.
