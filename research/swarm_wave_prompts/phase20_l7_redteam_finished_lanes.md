# Phase 20 Lane 7: Adversarial Red-Team of Finished Phase 20 Lanes 2, 3, and 4

You are working in an isolated git worktree on branch `feat/phase20-l7-redteam-finished-lanes` based on `main` (`76f736d`).

## Goal
Independently red-team three finished but unmerged Phase 20 commits. Do not trust their self-reports.

- `1e70f50` on `feat/phase20-l2-gpu-dory-readiness`: GPU backend build, AetherHub sync gate, Dory ripper paths. The worker says no live GPU run happened.
- `f708eb4` on `feat/phase20-l3-rl-d10-d12-curriculum`: live hyper-RL gain and procedural D10/D11/D12 curriculum. The worker reports mean held-out gain +13.54 pp, and says D10/D11/D12 remain CONFIRMED_WEAKNESS.
- `a4d3616` on `feat/phase20-l4-longctx-niah-retrieval`: hyperbolic YaRN/NTK and salience-preserving paged-KV. The worker says live NIAH remains 2/4 = 50%, p = 0.2617.

Hunt for toy or tautological tests, unwired code, loosened thresholds, hardcoded answers, and claims the measured output does not support. Use Kevin Bacon hops with `/home/box/.cargo/bin/keenable search` only if a claimed technique needs an external check.

For every confirmed weakness, add a strict permanent regression test on this branch that fails on the bad behavior. Do not weaken any existing gate. Do not edit the three source worktrees. You may inspect those commits with `git show` / `git diff`.

## Rules
- Never touch `main`, never push, never run full `scripts/wubu_regression_eval.sh`.
- Do not interfere with running lanes: Poincaré ablation, privileged self-teacher, wizard trace ingest, or the merge-train Gate R repair.
- Timeless C11 naming only. No hardcoded manifold constants.
- Keep D10/D11/D12 and long-context NIAH documented as CONFIRMED_WEAKNESS unless a real trained checkpoint clears them at p < 0.05. Do not claim that happened.
- Targeted checks only: build with `-Werror`, `./scripts/check_all_headers.sh`, and only your new/modified unit + sanitizer tests.
- Update `README.md` and `docs/DEVILS_ADVOCACY_REPORT.md` with exact findings, including what you reran and what you did not.
- Remove untracked test binaries before committing. Commit cleanly on this branch only.
