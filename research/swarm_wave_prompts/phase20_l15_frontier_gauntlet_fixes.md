# Phase 20 Lane 15: Fix confirmed frontier-gauntlet validator weaknesses

Work in /workspace/WuBuPreTrain-phase20-l15 on branch feat/phase20-l15-frontier-gauntlet-fixes, starting from finished commit 245e91e on feat/phase20-l11-redteam-frontier-gauntlet.

## Goal
Phase 20 Lane 11 confirmed weaknesses against frontier baseline b8aecbd and added strict regressions. Fix the confirmed fail-open behavior without weakening those regressions:

- RT-L11-1: the frontier validator never recomputes Wilson from correct/n.
- RT-L11-2: parse_lm_eval_records passes the same number for random and constant controls.
- RT-L11-3: planted gate is fail-open for planted_failure {} and statistical false.
- RT-L11-4: Qwen multipl_e macro pass_at_1 is paired with a micro Wilson denominator.
- RT-L11-5: Qwen JSONL scorecard rows carry no checkpoint digest.
- RT-L11-6: replay_manifest ignores the manifest checkpoint binding.

Re-run the red-team tests and record which now fail closed. Do not claim a frontier score. The offline smoke baseline remains near zero and is not a frontier win.

Use /home/box/.cargo/bin/keenable search and keenable fetch only if a statistical definition is unclear. Do not fabricate sources.

## Rules
- Never touch main, never push, never run full scripts/wubu_regression_eval.sh.
- Do not touch the running merge train or phase20-l13.
- Do not edit the phase20-l11 worktree.
- Timeless C11 naming only. No hardcoded manifold constants.
- Keep D10/D11/D12 and long-context NIAH 2/4 = 50%, p = 0.2617 as CONFIRMED_WEAKNESS.
- FAST FEATURE VERIFICATION only: build with -Werror, ./scripts/check_all_headers.sh, and only the frontier/Qwen contract and red-team tests you modify.
- Update README.md and docs/DEVILS_ADVOCACY_REPORT.md with exact results.
- Remove untracked test binaries before committing. Commit cleanly on this branch only.
