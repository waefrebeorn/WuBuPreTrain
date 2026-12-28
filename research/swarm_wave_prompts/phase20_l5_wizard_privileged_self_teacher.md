# Phase 20 Lane 5: Wizard Privileged Self-Teacher and Environment-Calibrated Distillation

You are working in an isolated git worktree on branch `feat/phase20-l5-wizard-privileged-self-teacher` based on `main` (`76f736d`).

## Goal
Lily-pad the existing wizard-native training loop (`src/wubu_wizard_train.c`, `src/wubu_wizard_distill.c`, `src/wubu_wizard_main.c`, `docs/WIZARD_TRAIN.md`) toward a live wizard training cycle that can keep improving without an external stronger teacher.

Adjacent techniques to research with `/home/box/.cargo/bin/keenable search` before coding (Kevin Bacon hop, do not copy papers verbatim):
- Privileged self-teacher: the current policy scores tokens only when given feedback the student does not see; feedback stays isolated from the student context.
- Environment-calibrated on-policy self-distillation: weight teacher guidance by measured environmental outcome / command advantage, not by how much privileged context shifts likelihoods.
- Reject truncated or reasoning-only trajectories before they enter the distillation batch.

Implement a real C11 path, config/CLI driven, that:
1. Builds a privileged-feedback teacher view that is never visible to the student forward pass.
2. Scales the distillation weight by a measured outcome advantage computed from held-out or environment scores, and records that weight.
3. Drops truncated trajectories and reports how many were rejected.
4. Runs a short live wizard distillation comparison on `wubu_fast` / `wubu_wizard_train` and reports exact before/after held-out BPC (or pass rate) against the existing wizard baseline. Do not claim a win unless the measured number shows it.

## Rules
- Never touch `main`, never push, never run full `scripts/wubu_regression_eval.sh` (full strict regression belongs to the single merge train).
- Do not modify the running Phase 20 lanes: Poincaré ablation, GPU/Dory readiness, D10/D11/D12 curriculum, or long-context NIAH.
- Timeless C11 naming only. No hardcoded manifold constants or hyperparameters.
- Keep D10/D11/D12 and long-context NIAH 2/4 = 50%, p = 0.2617 documented as CONFIRMED_WEAKNESS.
- Add a strict C11 unit + sanitizer test that fails if privileged feedback leaks into the student input, if a truncated trajectory is accepted, or if the outcome weight is ignored.
- Run targeted checks only: `make -j4` with `-Werror`, `./scripts/check_all_headers.sh`, and your new/modified unit + sanitizer tests plus the short live wizard comparison.
- Update `README.md` and `docs/WIZARD_TRAIN.md` (or a new `docs/WIZARD_PRIVILEGED_SELF_TEACHER.md`) with the exact measured numbers.
- Remove untracked test binaries before committing. Commit cleanly on this branch only.
