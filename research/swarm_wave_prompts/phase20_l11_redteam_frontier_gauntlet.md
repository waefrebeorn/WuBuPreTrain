# Phase 20 Lane 11: Adversarial Red-Team of the Frontier Gauntlet Baseline

You are working in an isolated git worktree on branch feat/phase20-l11-redteam-frontier-gauntlet based on main (76f736d).

## Goal
Independently red-team the finished but unmerged frontier-baseline commit b8aecbd on feat/phase20-l9-frontier-gauntlet-baseline. Do not trust its self-report.

The worker reported exact Wilson 95% bounds, AIME 2024/2025 adapters, fail-closed random/constant planted-baseline checks, manifest-bound JSONL scorecards, and an offline smoke baseline on a fresh 107,842-parameter wubu_fast checkpoint: MMLU-Pro 0/8, GPQA-Diamond 1/8, AIME24/25 0/8, LiveCodeBench-style 0/8, RULER 1/2, GSM8K 0/8, IFEval-style 0/8. It said external harnesses are absent, so no official frontier score is claimed.

Hunt for toy or tautological tests, planted controls that cannot fail, Wilson bounds computed on the wrong denominator, scorecards that are not actually bound to the checkpoint hash, replay paths that ignore the manifest, and any wording that implies a frontier result the measurements do not support. Inspect the commit with git show b8aecbd. Do not edit the phase20-l9 worktree.

Before judging the eval design, do online research with /home/box/.cargo/bin/keenable search and keenable fetch on Wilson score intervals for small-n benchmark accuracy and on fail-closed planted baselines for MMLU-Pro / GPQA / AIME-style evals. Do not fabricate sources.

For every confirmed weakness, add a strict permanent regression test on this branch that fails on the bad behavior. Do not weaken any existing gate.

## Rules
- Never touch main, never push, never run full scripts/wubu_regression_eval.sh.
- Do not interfere with running lanes: Poincare ablation (phase20_l1), self-teacher gain diagnosis (phase20_l8), or wizard-lane red-team (phase20_l10).
- Do not merge finished unmerged feature commits. Do not touch the merge-train worktree merge/train-p13-p16 at ba6c37d.
- Timeless C11 naming only. No hardcoded manifold constants.
- Keep D10/D11/D12 and long-context NIAH 2/4 = 50%, p = 0.2617 as CONFIRMED_WEAKNESS.
- FAST FEATURE VERIFICATION only: build with -Werror, ./scripts/check_all_headers.sh, and only your new/modified unit + sanitizer tests and the targeted gauntlet checks.
- Update README.md and docs/DEVILS_ADVOCACY_REPORT.md with exact findings, including what you reran and what you did not.
- Remove untracked test binaries before committing. Commit cleanly on this branch only.
