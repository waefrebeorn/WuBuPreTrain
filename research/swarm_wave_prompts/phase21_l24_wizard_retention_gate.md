You are an Agentastic Swarm worker for ~ WuBu ~ (`WuBuPreTrain`).
MANDATORY INVARIANTS (read AGENTS.md first):
1. ZERO version coding (no numeric version suffixes or dotted version tags) anywhere in filenames, binaries, C structs/functions/macros, or code.
2. ZERO hardcoded manifold constants or hyperparameters — everything must be config/CLI/tensor-driven.
3. For any live web research, use `/home/box/.cargo/bin/keenable search "..."` and `keenable fetch` (and `/home/box/.local/bin/fxread` for X URLs).
4. Before finishing, run the fast feature gates in this worktree and fix any failure:
   - `make -j4 all && make -j4 fast` (0 warnings under `-Werror`)
   - `./scripts/check_all_headers.sh`
   - targeted tests for the files you change
5. Commit cleanly on this branch (do NOT push to GitHub, do NOT touch `/workspace/WuBuPreTrain` main).

--- TASK ---
# Phase 21 Lane 24: fail-closed wizard distillation retention gate

Work in `/workspace/WuBuPreTrain-phase21-l24` on branch
`feat/phase21-l24-wizard-retention-gate`, starting from
`feat/phase21-l16-wizard-teacher-adapt` at `aa77689` (same wizard base as the
running `phase21_l21` lane).

Do not touch main, push, or use another lane's worktree. Do not edit wizard seed
losses (`phase21_l21`, which owns `src/wubu_wizard_distill.c` and the
self-teacher path), the continual locality canary (`phase21_l22`), loss-adaptive
scaling (finished `phase21_l17`), BLT compute-matched quality (finished
`phase21_l19`), or the bare `--live` write barrier (finished `phase21_l20`). Do
not add another sandbox wrapper. Do not run the full
`scripts/wubu_regression_eval.sh`.

## Measured weakness (independently reproduced on the current tree)

`wubu_wizard_train_run()` compares a distillation run only against a
random-init control, never against the model it actually started from:

- `src/wubu_wizard_train.c:781-784`: the "Random-init control" is built from
  `wubu_init(&control, &scfg, cfg->seed)` unconditionally, even when
  `--warm-start` loads a trained checkpoint at `:809-815`.
- `src/wubu_wizard_train.c:840-845`: `absorbed_bpc` is measured on the
  post-absorb / pre-distillation student and reported, but never gated.
- `src/wubu_wizard_train.c:882`: `local.bpc_gain = local.control_bpc - student_bpc`
  and `:931` gates only `bpc_gain >= min_bpc_gain`.
- There is no config field for a retention margin and no `--warm-start` test
  anywhere in `tests/` (grep returns no wizard warm-start coverage).

Reproduction on a fresh tiny-preset checkpoint (same geometry the gate uses,
`base.wubu` saved from a 20-step run):

```bash
./wubu_wizard_train --teacher teacher.safetensors \
  --warm-start base.wubu --report ws.json \
  --steps 1 --batch 2 --teacher-steps 10 --warmup 1 \
  --lr 0.05 --lr-min 0.05 --seed 42 --max-kl 100
```

That step destroyed the warm-start model and the run still reported success
(`status: 0`):

| field | value |
|---|---:|
| `absorbed_bpc` (pre-distillation warm-start) | `2.61285854` |
| `student_bpc` (after distillation) | `7.27152401` (**+4.6587 BPC regression**) |
| `control_bpc` (random init) | `8.24698236` |
| `bpc_gain` | `0.975458347` (`>= min_bpc_gain=0.05` → PASS) |

So a warm-started student can be destroyed and the hard gate still passes,
because the reference is random init instead of the pre-distillation model.

## Research hop (Keenable primary sources)

Use `/home/box/.cargo/bin/keenable search` / `keenable fetch` for any additional
live research; do not fabricate citations. Already-verified starting points:

- **Tune for Retention, Not Just Gain: SFT Forgets Far Less than You Think**,
  <https://arxiv.org/html/2611.34579v1> — a gain-only criterion selects
  hyperparameters that induce catastrophic forgetting; retention must be
  measured jointly with the new-task gain.
- **Self-Distillation Enables Continual Learning (SDFT)**,
  <https://arxiv.org/pdf/2601.19897> — sequential fine-tuning regresses prior
  capability unless the update is checked against the model it started from.
- **Teaching an agent new tools without forgetting the old ones**,
  <https://ev-sys.github.io/evsys-sdk/research> — a warm-start snapshot is the
  teacher/baseline that represents what the model already knew.

## Goal

1. **Add a measured retention baseline to `WuBuWizardTrainConfig`.** Treat the
   post-absorb / pre-distillation student (`absorbed_bpc`) as the retention
   baseline. Add a config/CLI field (for example `min_retention_bpc_gain`,
   default `0.0` = no regression allowed, range-validated) and report
   `retention_bpc_gain = absorbed_bpc - student_bpc` alongside the existing
   fields. Everything comes from config/CLI; do not hardcode a margin.
2. **Gate on retention fail-closed.** Commit/return success only when the
   existing target gate AND `retention_bpc_gain >= min_retention_bpc_gain`.
   Keep the current random-init `bpc_gain` metric and its gate untouched.
   Preserve all existing report fields (only add fields).
3. **Expose it in the CLI** (`src/wubu_wizard_main.c` train path):
   `--min-retention-bpc-gain F` and the equivalent `--config` key. Keep
   `--warm-start` working; a warm-started run that improves or holds must still
   pass, and the default gate fixture (no warm-start) must still pass.
4. **Extend the gate** `scripts/wubu_wizard_distill_gate.py` so it requires the
   new report fields on the normal run, enforces the retention threshold, and
   has a planted-failure self-test proving a regression report is rejected.
5. **Add regression tests** in `tests/test_wizard_train.c`:
   - the measured warm-start regression above is now rejected (`status != 0`,
     retention gate fails);
   - a warm-start run that improves retention passes;
   - config validation rejects a NaN/negative retention margin;
   - the report contains finite `retention_bpc_gain` and
     `min_retention_bpc_gain` and preserves `absorbed_bpc` / `bpc_gain`.
6. **Measure before and after** and report exact numbers: the two rows above
   (before) and the same command rejected after; plus one passing warm-start
   case and the unchanged `eval-wizard-train` gate result.
7. Keep D10/D11/D12 and long-context NIAH (`2/4 = 50%`, one-sided
   `p = 0.2617`) as `CONFIRMED_WEAKNESS` unless a real checkpoint beats chance
   at `p < 0.05`.

## Documentation

Update `README.md` and `docs/WIZARD_TRAIN.md` with the new gate, CLI, exact
before/after numbers, and the honest caveat that the retention baseline is the
post-absorb pre-distillation student (not the original raw base checkpoint).
Keep the Lane 16/21 self-teacher documentation accurate; do not claim the
self-teacher seed losses are fixed.

## Required feature verification (fast only)

Run only focused checks; never run the full `scripts/wubu_regression_eval.sh`.

- `make -j4 all && make -j4 fast` with `-Werror` clean.
- `./scripts/check_all_headers.sh`
- `./test_wizard_train` (and its ASan/UBSan build if you add cases), plus
  `make eval-wizard-train` and the new gate self-test.
- NEVER run the full `scripts/wubu_regression_eval.sh`.

## Rules

- Timeless names only; no numeric version suffixes or dotted version tags in
  filenames, binaries, structs, functions, macros, or code.
- No hardcoded manifold constants or hyperparameters.
- Do not edit `src/wubu_wizard_distill.c` (owned by `phase21_l21`), continual
  training, BLT, or scaling files.
- Do not touch `/workspace/WuBuPreTrain` main, do not push, and do not run the
  full regression script.
- Remove untracked test binaries and temporary checkpoints before committing,
  inspect the staged diff for secrets and unrelated changes, and commit cleanly
  on `feat/phase21-l24-wizard-retention-gate` only.
