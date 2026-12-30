# Phase 21 Lane 6: D10/D11/D12 chance-level quality blocker

Work in /workspace/WuBuPreTrain-phase21-l6 on branch feat/phase21-l6-d10-d12-quality.

Start from feat/phase20-l3-rl-d10-d12-curriculum at f708eb4 if that commit is the latest curriculum work. Do not start a new sandbox wrapper.

## Goal
The whole-repo devil's advocacy audit (0a63690, docs/FULL_DEVILS_ADVOCACY_AUDIT.md) ranks this first: stop shipping new wrappers until D10/D11/D12 clear chance on a real checkpoint. Reported scores were about 0%, 42.5%, and 45%, at or below chance. The live sniff gate still returned passed.

Measure first. Find the actual D10/D11/D12 evaluation entry points, the checkpoint they load, and the recorded scores. Reproduce the scores if a local checkpoint and command exist. If no shipped checkpoint exists, say so and do not invent numbers.

Then make one concrete, tested improvement that attacks the measured failure, not a new demo wrapper:
- If the suite is too small, proxy-labeled, or scoring below chance because of a bug, fix that bug and add a strict regression that fails on the old behavior.
- If the model genuinely fails, add a curriculum or training-path fix that can be verified on a short CPU run, and report before/after accuracy honestly. Do not claim the weakness is closed unless the rerun clears the stated chance bar.
- Keep D10/D11/D12 marked CONFIRMED_WEAKNESS unless your own rerun clears chance.

Use Keenable for any live research: /home/box/.cargo/bin/keenable search and keenable fetch. Do not fabricate sources.

## Rules
- Never touch main, never push, never run the full scripts/wubu_regression_eval.sh.
- Do not touch the running merge train merge/train-p20-p21 or other lanes' worktrees.
- Timeless C11 naming only. No hardcoded manifold constants or hyperparameters.
- Keep long-context NIAH 2/4 = 50%, p = 0.2617 as CONFIRMED_WEAKNESS unless you measure otherwise.
- FAST FEATURE VERIFICATION only: build with -Werror, ./scripts/check_all_headers.sh, and only your new/modified tests plus the targeted gate.
- Update README.md and the relevant docs with exact before/after numbers and honest caveats.
- Remove untracked test binaries before committing. Commit cleanly on this branch only.
