# Phase 20 Lane 8: Diagnose the Privileged Self-Teacher Held-Out BPC Regression

You are working in an isolated git worktree on branch `feat/phase20-l8-wizard-self-teacher-gain`, based on finished commit `feb5f7b` (`feat/phase20-l5-wizard-privileged-self-teacher`), not on current main alone.

## Goal
Phase 20 Lane 5 committed `feb5f7b` and reported that the privileged self-teacher short run made held-out BPC worse: `1.133487876 → 1.145275215` (gain `-0.01178733888`), while the existing wizard baseline improved `8.12571062 → 3.3519013`. Those baselines are not the same starting BPC, so do not treat the baseline gain as a matched comparison.

Measure first. Reproduce the self-teacher held-out BPC before and after on the same seed and geometry. Diagnose why the update worsened held-out BPC: learning rate, outcome-weight scale, rejected-trajectory starvation (75 accepted of 320), teacher refresh, or a sign error in the distillation gradient.

Fix a real cause in C11 if you find one. Keep privileged-feedback isolation, truncation rejection, and outcome-based weighting. Do not loosen tests or hide the regression.

Report exact before/after held-out BPC. If it still does not improve, say so. Do not claim a win unless the measured number shows it.

## Rules
- Never touch `main`, never push, never modify `/workspace/WuBuPreTrain-phase20-l5`, never run full `scripts/wubu_regression_eval.sh`.
- Do not interfere with running lanes: Poincaré ablation, wizard trace ingest, red-team of lanes 2–4, or the merge-train Gate R repair.
- Timeless C11 naming only. No hardcoded manifold constants.
- Keep D10/D11/D12 and long-context NIAH 2/4 = 50%, p = 0.2617 as CONFIRMED_WEAKNESS.
- Targeted checks only: build with `-Werror`, `./scripts/check_all_headers.sh`, `test_wizard_self_teacher` and its sanitizer build, plus the short live self-teacher comparison.
- Update `README.md` and `docs/WIZARD_PRIVILEGED_SELF_TEACHER.md` with the exact measured numbers.
- Remove untracked test binaries before committing. Commit cleanly on this branch only.
