# Phase 20 Lane 10: Adversarial Red-Team of Finished Wizard Lanes 5 and 6

You are working in an isolated git worktree on branch `feat/phase20-l10-redteam-wizard-lanes` based on `main` (`76f736d`).

## Goal
Independently red-team two finished but unmerged wizard commits. Do not trust their self-reports.

- `feb5f7b` on `feat/phase20-l5-wizard-privileged-self-teacher`: privileged self-teacher. The worker reported held-out BPC worsening from `1.133487876` to `1.145275215` (gain `-0.01178733888`), 75 of 320 rollouts accepted, and `feedback_leak_count = 0`.
- `872e41a` on `feat/phase20-l6-wizard-trace-ingest`: verified wizard-trace ingestion. The worker reported 73/73 tests, tampered traces rejected, and a synthetic-fixture BPC gain of `6.6910` that it said proves the path is live, not general model quality.

Hunt for toy or tautological tests, unwired CLI paths, leaked privileged feedback, accepted tampered traces, and claims the measured output does not support. You may inspect those commits with `git show`. Do not edit their worktrees. `phase20_l8` is already diagnosing the Lane 5 BPC regression, so do not duplicate that training fix; audit the tests and wiring instead.

For every confirmed weakness, add a strict permanent regression test on this branch that fails on the bad behavior. Do not weaken any existing gate.

## Rules
- Never touch `main`, never push, never run full `scripts/wubu_regression_eval.sh`.
- Do not interfere with running lanes: Poincaré ablation, self-teacher gain diagnosis, frontier gauntlet baseline, or the merge-train Gate R repair.
- Timeless C11 naming only. No hardcoded manifold constants.
- Keep D10/D11/D12 and long-context NIAH 2/4 = 50%, p = 0.2617 as CONFIRMED_WEAKNESS.
- Targeted checks only: build with `-Werror`, `./scripts/check_all_headers.sh`, and only your new/modified unit + sanitizer tests.
- Update `README.md` and `docs/DEVILS_ADVOCACY_REPORT.md` with exact findings, including what you reran and what you did not.
- Remove untracked test binaries before committing. Commit cleanly on this branch only.
