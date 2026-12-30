# Phase 20 Lane 20: Equal-wall-clock Poincare comparison

Work in /workspace/WuBuPreTrain-phase20-l20 on branch feat/phase20-l20-poincare-wallclock, starting from finished commit b94e23d on feat/phase20-l13-redteam-poincare-ablation.

## Goal
Lane 13 remeasured c7f4622 and confirmed the published step-matched numbers, but found the "compute-matched" win is step-matched only. Equal-wall-clock Euclidean, 568 steps vs 400, reached 2.8973 BPC vs Poincare 2.9639, and Euclidean also won on seeds 0/1/2/3. Seed 3 at 400 steps lost. Wall-time overhead was about 1.42x.

Make the comparison honest and, if a real C11 speed or optimization fix exists, improve Poincare so it can win at equal wall-clock without handicapping Euclidean, skipping steps unfairly, or loosening a gate. If it still loses at equal wall-clock, record that loss. Do not relabel a step-matched win as compute-matched.

Measure first. Record BPC, steps, wall time, tokens/sec, max_bn2, and curvature for both arms.

Use /home/box/.cargo/bin/keenable search and keenable fetch if useful for Poincare kernel overhead. Do not fabricate sources.

## Rules
- Never touch main, never push, never run full scripts/wubu_regression_eval.sh.
- Do not touch the running merge train or the phase20-l13 worktree.
- Timeless C11 naming only. No hardcoded manifold constants.
- Keep D10/D11/D12 and long-context NIAH 2/4 = 50%, p = 0.2617 as CONFIRMED_WEAKNESS.
- FAST FEATURE VERIFICATION only: build with -Werror, ./scripts/check_all_headers.sh, and only your new/modified tests plus the ablation commands.
- Update README.md and docs/PUBLIC_BENCHMARKS.md or the Poincare ablation doc with exact numbers.
- Remove untracked test binaries before committing. Commit cleanly on this branch only.
