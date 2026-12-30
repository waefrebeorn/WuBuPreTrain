# Phase 21 Lane 7: paged long-context NIAH recall

Work in /workspace/WuBuPreTrain-phase21-l7 on branch feat/phase21-l7-paged-niah-recall.

Start from feat/phase20-l4-longctx-niah-retrieval at a4d3616 if that is the NIAH lane tip. Do not build another sandbox wrapper.

## Goal
The devil's advocacy audit (0a63690, docs/FULL_DEVILS_ADVOCACY_AUDIT.md) item 2: make long-context recall actually paged. Replace the depth-label proxy with a paged execution harness that evicts pages, reloads them, and reports resident versus evicted recall. Keep 2/4 = 50%, p = 0.2617 as CONFIRMED_WEAKNESS until a real paged checkpoint clears chance.

Measure first. Find the current NIAH harness, what it actually executes, and the recorded 2/4 result. Reproduce that result if the command and checkpoint exist. If the current test never evicts or reloads pages, record that.

Then implement the smallest real paged harness: eviction, reload, and separate resident vs evicted recall counts. Add a strict regression that fails if the harness only checks a depth label and never evicts. Report the numbers you measure. Do not claim NIAH is fixed unless evicted recall clears chance on a real run.

Use Keenable for live research if needed: /home/box/.cargo/bin/keenable search and keenable fetch. Do not fabricate sources.

## Rules
- Never touch main, never push, never run the full scripts/wubu_regression_eval.sh.
- Do not touch merge/train-p20-p21 or other lanes' worktrees.
- Timeless C11 naming only. No hardcoded manifold constants or hyperparameters.
- Keep D10/D11/D12 as CONFIRMED_WEAKNESS unless you measure otherwise.
- FAST FEATURE VERIFICATION only: build with -Werror, ./scripts/check_all_headers.sh, and only your new/modified tests plus the targeted gate.
- Update README.md and docs/LONGCTX_NIAH_RETRIEVAL.md with exact before/after numbers and honest caveats.
- Remove untracked test binaries before committing. Commit cleanly on this branch only.
