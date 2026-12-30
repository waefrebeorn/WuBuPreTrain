# Phase 20 Lane 14: Fix the privileged self-teacher held-out BPC regression

Work in /workspace/WuBuPreTrain-phase20-l14 on branch feat/phase20-l14-wizard-self-teacher-fix, starting from finished commit 741b552 on feat/phase20-l8-wizard-self-teacher-gain.

## Goal
Phase 20 Lane 8 diagnosed the privileged self-teacher but did not produce a held-out win. Its measured matched run, seed 42, tiny preset, 40 steps: baseline_bpc 1.133487876 to student_bpc 1.145275215, gain -0.01178733888. Longer runs got worse: 120 steps -0.0781, 200 steps -0.1461. It attributed the regression to teacher quality: over 259 distilled answer positions, oracle-byte NLL was 1.590609069 nats for the privileged teacher vs 1.570008446 for the student.

Implement a real C11 fix so the privileged self-teacher improves held-out BPC on the same matched comparison, without changing the baseline definition, hiding the regression, or loosening a gate. Measure first. Keep the diagnosis honest if a candidate fix does not win.

Do not duplicate the marker-leak guard fix already in 741b552 and in phase20-l10 commit 6af3dfe, except to preserve it.

Use /home/box/.cargo/bin/keenable search and keenable fetch if you need references on privileged distillation or outcome-calibrated teachers. Do not fabricate sources.

## Rules
- Never touch main, never push, never run full scripts/wubu_regression_eval.sh.
- Do not touch the running merge train merge/train-p16-p20 or phase20-l13.
- Do not edit the phase20-l8 worktree.
- Timeless C11 naming only. No hardcoded manifold constants.
- Keep D10/D11/D12 and long-context NIAH 2/4 = 50%, p = 0.2617 as CONFIRMED_WEAKNESS.
- FAST FEATURE VERIFICATION only: make -j4 all && make -j4 fast with -Werror, ./scripts/check_all_headers.sh, and only your new/modified unit + sanitizer tests plus the matched self-teacher comparison.
- Update README.md and docs/WIZARD_PRIVILEGED_SELF_TEACHER.md with exact before/after numbers.
- Remove untracked test binaries before committing. Commit cleanly on this branch only.
