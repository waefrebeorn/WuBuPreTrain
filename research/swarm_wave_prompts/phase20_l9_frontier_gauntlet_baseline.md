# Phase 20 Lane 9: Unmodified External Frontier Gauntlet Verification & Honest Baseline Scorecard

You are working in an isolated git worktree on branch `feat/phase20-l9-frontier-gauntlet-baseline` based on `main` (`76f736d`).

## Goal
Audit, harden, and run an honest baseline evaluation of `scripts/wubu_frontier_gauntlet.py` and `scripts/wubu_qwen_eval.py` against the real `wubu_fast` binary and existing checkpoint (or deterministic fresh checkpoint if none is present), ensuring:
1. Every external benchmark adapter (`MMLU-Pro`, `GPQA-Diamond`, `AIME`, `LiveCodeBench`, `SWE-bench`, `RULER`, Qwen standards) uses unmodified prompts/scoring, records exact Wilson 95% confidence intervals, SHA-256 checkpoint manifests, and fail-closed planted-failure checks (random/constant baseline must NOT pass).
2. Fix any real bugs, broken CLI invocations, or schema mismatches between `wubu_fast`, `scripts/wubu_frontier_gauntlet.py`, and `scripts/wubu_qwen_eval.py`.
3. Add a clean C11/Python contract test covering planted-failure rejection, manifest sealing/verification, and deterministic JSONL scorecard output.
4. Record the honest baseline scorecard numbers in `docs/FRONTIER_GAUNTLET_BASELINE.md` and `README.md` (keep D10/D11/D12 and NIAH `CONFIRMED_WEAKNESS` caveats strictly honest; never claim a benchmark win that was not measured).

## Rules
- Never touch `main`, never push, never run full `scripts/wubu_regression_eval.sh` (that belongs to the single merge train).
- Timeless naming only. Use real failing assertions (`check`/`assert`).
- Run targeted checks only: `make -j4 wubu_fast`, `./scripts/check_all_headers.sh`, `scripts/wubu_frontier_gauntlet.py` self-test + baseline run, `scripts/wubu_qwen_eval.py --self-test`, and any new/updated unit/contract tests.
- Remove untracked binaries before committing. Commit cleanly to this branch only.
