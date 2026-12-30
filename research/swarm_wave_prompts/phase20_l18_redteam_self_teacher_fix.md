# Phase 20 Lane 18: Independent red-team of the self-teacher quality gate

Work in /workspace/WuBuPreTrain-phase20-l18 on branch feat/phase20-l18-redteam-self-teacher-fix, starting from finished commit a154e20 on feat/phase20-l14-wizard-self-teacher-fix.

## Goal
Independently red-team a154e20. Do not trust its self-report.

Lane 14 added a verified teacher-quality gate and reported matched seed-42 tiny-preset results: 40-step student BPC 1.145275215 to 1.125722322, gain -0.01178733888 to +0.00776555372; 120 steps +0.01135063785; 200 steps +0.01835490528. Its seed sweep at 40 steps said every seed improved versus ungated, but seed 43 was -0.001490 and seed 44 was -0.000093 versus the baseline. Check whether "improved versus ungated" is being used to hide a remaining loss versus baseline, whether the gate uses held-out labels in a way that leaks evaluation answers, and whether tests are tautological.

Inspect a154e20 with git show. Do not edit the phase20-l14 worktree. Measure first and record exact BPC, gain, gate kept/skipped counts, and leak count.

Use /home/box/.cargo/bin/keenable search and keenable fetch only if needed. Do not fabricate sources.

For every confirmed weakness, add a strict permanent regression test on this branch. Do not weaken any existing gate.

## Rules
- Never touch main, never push, never run full scripts/wubu_regression_eval.sh.
- Do not touch the running merge train merge/train-p16-p20.
- Timeless C11 naming only. No hardcoded manifold constants.
- Keep D10/D11/D12 and long-context NIAH 2/4 = 50%, p = 0.2617 as CONFIRMED_WEAKNESS.
- FAST FEATURE VERIFICATION only: build with -Werror, ./scripts/check_all_headers.sh, and only your new/modified tests plus the matched self-teacher comparison.
- Update README.md and docs/DEVILS_ADVOCACY_REPORT.md with exact findings.
- Remove untracked test binaries before committing. Commit cleanly on this branch only.
