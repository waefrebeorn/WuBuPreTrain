# Phase 20 Lane 13: Independent red-team of the Poincare ablation fix

You are working in an isolated git worktree on branch feat/phase20-l13-redteam-poincare-ablation based on main (ba6c37d).

## Goal
Independently red-team finished but unmerged commit c7f4622 on feat/phase20-l1-poincare-ablation-fix. Do not trust its self-report.

The worker reported that curvature started near 0.10 and barely moved, so the hyperbolic arm was effectively rescaled Euclidean. It added config/CLI curv_init_frac and ran the showcase Poincare arm with --tangent-beta 4.0 --curv-init-frac 0.55. It claimed, on a tiny 107,842-parameter model, seed 42: quick 120 steps Poincare 3.4592 vs Euclidean 3.5120 (delta +0.0528), full 400 steps Poincare 2.9639 vs Euclidean 2.9803 (delta +0.0164), and 5/5 seeds winning at 400 steps (mean delta +0.0144). It also said Poincare still costs about 1.15-1.5x wall time per token.

Check whether the comparison is compute-matched, whether the Euclidean control was left unmodified and fair, whether the win depends on showcase-only flags, whether seed selection or step count cherry-picks the result, and whether tests are tautological. Inspect c7f4622 with git show. Do not edit the phase20-l1 worktree.

Before judging, measure first. Re-run the matched comparison yourself and record exact BPC, steps, wall time, max_bn2, and curvature. Use /home/box/.cargo/bin/keenable search and keenable fetch if you need Riemannian optimization or Poincare initialization references. Do not fabricate sources.

For every confirmed weakness, add a strict permanent regression test on this branch that fails on the bad behavior. Do not weaken any existing gate. Do not change the Poincare training fix itself unless a confirmed bug makes the measurement invalid; prefer a regression that records the honest result.

## Rules
- Never touch main, never push, never run full scripts/wubu_regression_eval.sh.
- Do not touch /workspace/WuBuPreTrain-merge-train-p16-p20 or any running lane: phase20_l8, phase20_l10, phase20_l11.
- Do not merge finished unmerged commits.
- Timeless C11 naming only. No hardcoded manifold constants.
- Keep D10/D11/D12 and long-context NIAH 2/4 = 50%, p = 0.2617 as CONFIRMED_WEAKNESS.
- FAST FEATURE VERIFICATION only: build with -Werror, ./scripts/check_all_headers.sh, and only your new/modified unit + sanitizer tests plus the targeted ablation command.
- Update README.md and docs/DEVILS_ADVOCACY_REPORT.md with exact findings, including what you reran and what you did not.
- Remove untracked test binaries before committing. Commit cleanly on this branch only.
