# Phase 20 Lane 17: Independent red-team of frontier-gauntlet fixes

Work in /workspace/WuBuPreTrain-phase20-l17 on branch feat/phase20-l17-redteam-frontier-fixes, starting from finished commit b7dd60d on feat/phase20-l15-frontier-gauntlet-fixes.

## Goal
Independently red-team b7dd60d. Do not trust its self-report.

Lane 15 said it closed six fail-open weaknesses from Lane 11 against frontier baseline b8aecbd: Wilson bounds not recomputed, identical random and constant controls, fail-open planted checks, macro pass_at_1 paired with a micro Wilson denominator, scorecard rows without a checkpoint digest, and manifest replay ignoring the checkpoint binding. It reported tests/test_frontier_gauntlet_redteam.py 8/8 PASS. It also said one red-team fixture was aligned: test_qwen_validator_rejects_score_outside_wilson_interval now writes the micro bounds into the fixed evaluator row before asserting rejection.

Check whether that fixture alignment weakened the regression, whether the six fixes actually fail closed on planted bad reports, whether Lane 9 content was preserved, and whether docs claim more than the rerun shows. Inspect b7dd60d with git show. Do not edit the phase20-l15 worktree.

Measure first. Re-run the red-team and contract tests yourself. Use /home/box/.cargo/bin/keenable search and keenable fetch only if a Wilson or planted-baseline definition is unclear. Do not fabricate sources.

For every confirmed weakness, add a strict permanent regression test on this branch that fails on the bad behavior. Do not weaken any existing gate.

## Rules
- Never touch main, never push, never run full scripts/wubu_regression_eval.sh.
- Do not touch the running merge train merge/train-p16-p20, or running lanes phase20_l13, phase20_l14, and phase20_l16.
- Do not merge finished unmerged commits.
- Timeless C11 naming only. No hardcoded manifold constants.
- Keep D10/D11/D12 and long-context NIAH 2/4 = 50%, p = 0.2617 as CONFIRMED_WEAKNESS.
- FAST FEATURE VERIFICATION only: build with -Werror, ./scripts/check_all_headers.sh, and only your new/modified tests plus the targeted frontier checks.
- Update README.md and docs/DEVILS_ADVOCACY_REPORT.md with exact findings, including what you reran and what you did not.
- Remove untracked test binaries before committing. Commit cleanly on this branch only.
