# Phase 20 Lane 22: Fix remaining self-teacher seed losses

Work in /workspace/WuBuPreTrain-phase20-l22 on branch feat/phase20-l22-self-teacher-seed-losses, starting from finished commit e69bbc7 on feat/phase20-l18-redteam-self-teacher-fix.

## Goal
Lane 18 reproduced the seed-42 gain +0.00776555372, but seeds 43 and 44 still lose to their own baselines at the zero-margin default: seed 43 gain -0.001490430, seed 44 gain -0.000093462, both exit 1. It also found that part of the seed-42 gain is weight-decay drift: a zero-kept control still gained +0.002358926, and only +0.005406628 was gate distillation.

Fix the remaining baseline losses on seeds 43 and 44 if a real C11 change does so, without hiding losses, changing the baseline, or loosening a gate. Separate weight-decay drift from distillation gain in the reported numbers. If the losses remain, record them as CONFIRMED_WEAKNESS.

Measure first on seeds 42, 43, 44, 7, and 99.

Use /home/box/.cargo/bin/keenable search and keenable fetch only if needed. Do not fabricate sources.

## Rules
- Never touch main, never push, never run full scripts/wubu_regression_eval.sh.
- Do not touch the running merge train or running lanes phase20_l20 and phase20_l21.
- Do not edit the phase20-l18 worktree.
- Timeless C11 naming only. No hardcoded manifold constants.
- Keep D10/D11/D12 and long-context NIAH 2/4 = 50%, p = 0.2617 as CONFIRMED_WEAKNESS.
- FAST FEATURE VERIFICATION only: build with -Werror, ./scripts/check_all_headers.sh, and only your new/modified tests plus the matched self-teacher comparisons.
- Update README.md and docs/WIZARD_PRIVILEGED_SELF_TEACHER.md with exact before/after numbers.
- Remove untracked test binaries before committing. Commit cleanly on this branch only.
