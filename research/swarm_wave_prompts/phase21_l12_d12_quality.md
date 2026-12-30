# Phase 21 Lane 12: D12 still at or below chance after the curriculum fallback

Work in /workspace/WuBuPreTrain-phase21-l12 on branch feat/phase21-l12-d12-quality, starting from feat/phase21-l6-d10-d12-quality at fd78c90.

Do not build another sandbox wrapper. Do not touch the running merge train or other lane worktrees.

## Goal
Phase 21 Lane 6 committed fd78c90. Its report says the curriculum fallback raised D10 to 68.3% and D11 to 71.7 / 76.7 / 68.3%, but D12 went from 60.0% (p = 0.078) to 51.7% (p = 0.449). The static sniff suite at 1000 steps still reported passed: false, with D10 33.3%, D11 54.2% / 50.0%, and D12 40.0%. D10/D11/D12 remain CONFIRMED_WEAKNESS.

Measure first. Reproduce the D12 curriculum-fallback and static-sniff scores if the commands exist. Do not invent numbers.

Then make one concrete change aimed at the measured D12 failure, and report before/after D10, D11, and D12. Do not claim the weakness is closed unless your rerun clears chance on D12 and does not regress D10/D11 below chance. Do not weaken the chance gate added by Lane 6.

Use Keenable for live research if needed: /home/box/.cargo/bin/keenable search and keenable fetch. Do not fabricate sources.

## Rules
- Never touch main, never push, never run the full scripts/wubu_regression_eval.sh.
- Timeless C11 naming only. No hardcoded manifold constants or hyperparameters.
- Keep long-context NIAH as CONFIRMED_WEAKNESS unless you measure otherwise.
- FAST FEATURE VERIFICATION only: build with -Werror, ./scripts/check_all_headers.sh, and only your new/modified tests plus the targeted gate.
- Update README.md and docs/RL_D10_D12_CURRICULUM.md with exact before/after numbers and honest caveats.
- Remove untracked test binaries before committing. Commit cleanly on this branch only.
