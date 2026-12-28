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
# Phase 21 Lane 27: measure and gate knowledge loss from teacher absorption itself

Work in `/workspace/WuBuPreTrain-phase21-l27` on branch
`feat/phase21-l27-wizard-absorb-baseline`, starting from the finished
`phase21_l24_wizard_retention_gate` commit `8d2ad92`
(`feat/phase21-l24-wizard-retention-gate`).

Do not touch main, push, or use another lane's worktree. Do not duplicate the
running `phase21_l21` wizard seed-loss lane (which owns
`src/wubu_wizard_distill.c` and the self-teacher path), the running
`phase21_l25` continual `locality_ok` fix, the running merge train, or any
sandbox wrapper. Do not relaunch finished/queued lanes (l17-l24). Do not run
the full `scripts/wubu_regression_eval.sh`.

## Measured weakness (verified on `8d2ad92`)

Lane 24 added a retention gate between the post-absorb and post-distill
student, and documented the remaining hole: the baseline is *after* teacher
absorption. Absorption itself is never measured against the model that was
loaded, so knowledge lost during the absorption step is invisible to every
gate.

Code evidence on `8d2ad92`:

- `src/wubu_wizard_train.c:814-820` — `--warm-start` loads the student weights.
- `src/wubu_wizard_train.c:824-840` — absorption runs immediately, before any
  held-out evaluation of the loaded student.
- `src/wubu_wizard_train.c:842-847` — the first held-out BPC measured is
  `absorbed_bpc`, i.e. post-absorb.
- `WuBuWizardTrainConfig` (`include/wubu_wizard_train.h:76`) has only
  `min_retention_bpc_gain` (`absorbed_bpc - student_bpc`); there is no
  pre-absorption baseline field, no `absorb_bpc_gain`, and no
  `--min-absorb-bpc-gain` CLI flag. `WuBuWizardTrainReport` reports
  `absorbed_bpc`, not the loaded student's BPC.

Measured on `8d2ad92` with the gate geometry
(`--d-model 32 --layers 2 --heads 4 --d-ff 64 --ctx 16 --teacher-dim 64
--batch 2 --teacher-steps 60 --warmup 10 --lr 0.003 --lr-min 0.001`,
synthetic train/val), for seeds 42/43/44/7/99: train 20 steps and save the
student, then reload it with `--warm-start` (same seed) and read the
post-absorption `absorbed_bpc`. The saved student's own held-out BPC is the
pre-absorption `student_bpc` of the 20-step run:

| seed | pre-absorption BPC | post-absorption BPC | absorption delta |
|---|---:|---:|---:|
| 42 | `5.613963` | `5.626137` | `+0.012174` |
| 43 | `5.382477` | `5.391427` | `+0.008950` |
| 44 | `5.532330` | `5.540265` | `+0.007935` |
| 7 | `5.343375` | `5.347634` | `+0.004259` |
| 99 | `5.559392` | `5.570272` | `+0.010880` |

All five seeds regress during absorption, and the run has no field or gate that
shows it. The only visible check is post-absorb -> post-distill retention, so a
warm-started model can quietly lose knowledge on the way into absorption and
still clear every present gate as long as distillation recovers.

## Research hop (Keenable primary sources)

Use `/home/box/.cargo/bin/keenable search` / `keenable fetch` for any additional
live research; do not fabricate citations. Already-fetched starting points:

- **Weight Averaging Silently Drops Exclusive Knowledge: Retention and
  Allocation in Language Model Merging**,
  <https://arxiv.org/abs/2612.30467v1> — aggregate loss and strong overall
  scores mask selective forgetting; retained capability has to be audited
  against the pre-merge model, not just the merged score.
- **Off-Policy Merging Beats On-Policy Self-Distillation for Continual
  Learning**, <https://arxiv.org/pdf/2610.05872> — weight updates interfere
  with existing capability, and the size/direction of the interference must be
  measured rather than assumed.
- **The Arithmetic of LLM Post-Training: Merging and Distillation on a Moving
  Recipient**, <https://arxiv.org/pdf/2612.17722> — transferring an update into
  a mature checkpoint can degrade it while helping an early one, so the
  recipient's pre-transfer state is the necessary baseline.

The design lesson for WuBu: record the held-out score of the student *before*
absorption and gate the absorption delta separately from the distillation delta.

## Goal

1. **Measure the pre-absorption baseline.** In `wubu_wizard_train_run()`,
   evaluate the student's held-out BPC right after init/`--warm-start` loading
   and before `wubu_wizard_train_absorb()`. Add `base_bpc` to
   `WuBuWizardTrainReport` and add
   `absorb_bpc_gain = base_bpc - absorbed_bpc`. Preserve every existing field
   and its meaning (keep `absorbed_bpc` = post-absorb, `retention_bpc_gain` =
   `absorbed_bpc - student_bpc`).
2. **Gate the absorption delta fail-closed.** Add a config/CLI field (for
   example `min_absorb_bpc_gain`, default `0.0` = no absorption regression,
   NaN rejected) and fail the run when
   `absorb_bpc_gain < min_absorb_bpc_gain`, separately from the existing
   `min_bpc_gain` and `min_retention_bpc_gain` gates. Document how users may
   relax it for a warm-start if they deliberately accept absorption drift
   (e.g. a negative threshold) — the mechanism must stay config-driven; do not
   hardcode a margin. Verify that the default (non-warm-start) Gate X fixture
   still passes: random-init `base_bpc` should be worse than `absorbed_bpc`.
3. **Expose it in the CLI** (`src/wubu_wizard_main.c`): `--min-absorb-bpc-gain F`
   and the equivalent `--config` key, plus emit `base_bpc`,
   `absorb_bpc_gain`, and `min_absorb_bpc_gain` in the JSON report.
4. **Extend the gate** `scripts/wubu_wizard_distill_gate.py` so the normal Gate
   X run requires the new report fields and enforces the absorption threshold,
   and add a `--self-test` planted failure whose `absorb_bpc_gain` is below the
   threshold (while still passing `bpc_gain` and retention) so the gate is
   proven to reject silent absorption loss.
5. **Add regression tests** in `tests/test_wizard_train.c`:
   - the five-seed warm-start regression is detected (`absorb_bpc_gain < 0`,
     `min_absorb_bpc_gain = 0.0` rejects it);
   - a warm-start run that improves or holds absorption passes;
   - config validation rejects NaN for the new margin;
   - the report has finite `base_bpc`, `absorb_bpc_gain`,
     `min_absorb_bpc_gain`, `absorbed_bpc`, and `retention_bpc_gain`, and the
     existing retention gate still works.
6. **Measure before and after** with exact commands/numbers: the five-seed
   table above (before) and the same runs rejected/annotated after, plus the
   unchanged `make eval-wizard-train` gate result.
7. Keep D10/D11/D12 and long-context NIAH (`2/4 = 50%`, one-sided
   `p = 0.2617`) as `CONFIRMED_WEAKNESS` unless a real checkpoint beats chance
   at `p < 0.05`.

## Documentation

Update `README.md` and `docs/WIZARD_TRAIN.md` with the new baseline, gate, CLI,
exact before/after numbers, and the honest caveat that `base_bpc` is measured
on the held-out corpus at the same geometry (not a second independent dataset).
Keep the Lane 24 retention-gate documentation accurate and do not claim the
self-teacher seed losses are fixed (still owned by running `phase21_l21`).

## Required feature verification (fast only)

Run only focused checks; never run the full `scripts/wubu_regression_eval.sh`.

- `make -j4 all && make -j4 fast` with `-Werror` clean.
- `./scripts/check_all_headers.sh`
- `./test_wizard_train` (and its ASan/UBSan build if you add cases),
  `make eval-wizard-train`, and the new gate self-test.
- NEVER run the full `scripts/wubu_regression_eval.sh`.

## Rules

- Timeless names only; no numeric version suffixes or dotted version tags in
  filenames, binaries, structs, functions, macros, or code.
- No hardcoded manifold constants or hyperparameters — every threshold comes
  from config/CLI.
- Do not edit `src/wubu_wizard_distill.c` or the self-teacher path (owned by
  running `phase21_l21`), `src/wubu_continual_train.*`, BLT, or scaling files.
- Do not touch `/workspace/WuBuPreTrain` main, do not push, and do not run the
  full regression script.
- Remove untracked test binaries and temporary checkpoints before committing,
  inspect the staged diff for secrets and unrelated changes, and commit cleanly
  on `feat/phase21-l27-wizard-absorb-baseline` only.
