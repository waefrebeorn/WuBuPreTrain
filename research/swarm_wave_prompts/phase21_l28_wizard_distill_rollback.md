You are an Agentastic Swarm worker for ~ WuBu ~ (`WuBuPreTrain`).
MANDATORY INVARIANTS (read AGENTS.md first):
1. ZERO version coding (no numeric version suffixes or dotted version tags) anywhere in filenames, binaries, C structs/functions/macros, or code.
2. ZERO hardcoded manifold constants or hyperparameters — everything must be config/CLI/tensor-driven.
3. For any live web research, use `/home/box/.cargo/bin/keenable search "..."` and `keenable fetch` (and `/home/box/.local/bin/fxread` for X URLs).
4. Before finishing, run the fast feature gates in this worktree and fix any failure:
   - `make -j4 all && make -j4 fast` (0 warnings under `-Werror`)
   - `./scripts/check_all_headers.sh`
   - only the new/modified tests and the targeted gate for this lane
5. Commit cleanly on this branch (do NOT push to GitHub, do NOT touch `/workspace/WuBuPreTrain` main).

--- TASK ---
# Phase 21 Lane 28: best-state rollback so warm-started wizard distillation cannot keep a regression

Work in `/workspace/WuBuPreTrain-phase21-l28` on branch
`feat/phase21-l28-wizard-distill-rollback`, starting from `main` at commit
`aee0891`.

Do not touch main, push, or use another lane's worktree. This lane is disjoint
from the running merge train and from the running lanes:
`phase21_l25_locality_ok_fix` (`src/wubu_continual_train.*`),
`phase21_l26_wubuos_agent_session_persist` (`src/wubu_os_agent.*`,
`src/wubu_os_main.c`), and `phase21_l27_wizard_absorb_baseline`
(`src/wubu_wizard_train.*`, `src/wubu_wizard_main.c`). Do not relaunch or
duplicate finished lanes l17-l24. Do not touch the privileged self-teacher
functions (`wubu_wizard_self_teacher_*`) in `src/wubu_wizard_distill.c` (owned
by the finished `phase21_l21_wizard_seed_losses`). Do not run the full
`scripts/wubu_regression_eval.sh`.

## Measured weakness (verified on `aee0891`)

`wubu_wizard_distill_run()` (Gate AJ, driven by `wubu_fast --wizard-distill`)
snapshots and rolls back only the *merge* step. The on-policy distillation
step runs afterwards with no best-state protection, and `--save` writes the
student before the gates are evaluated. So a warm-started student can be left
strictly worse than the checkpoint it was loaded from, with
`rollback_triggered=false`, and the bad weights are still written to disk.

Code evidence on `aee0891`:

- `src/wubu_wizard_distill.c:1785-1787` — the only snapshot (`pre_merge`) is
  taken before the donor merge.
- `src/wubu_wizard_distill.c:1864-1886` — `rollback` compares only `merge_bpc`
  with `base_bpc` (`cfg->rollback_bpc_tol`); nothing after this point can
  restore weights.
- `src/wubu_wizard_distill.c:1894` — `wizd_distill_loop()` runs after the
  merge rollback decision and takes no snapshot / never restores a best state.
- `include/wubu_wizard_distill.h:211-213` — the report has only the merge
  rollback fields (`rollback_triggered`, `rollback_restored`,
  `rollback_bytes_differ`).
- `src/wubu_wizard_distill.c:1940-1944` — `wubu_save()` runs before
  `wizd_eval_gates()`, so even a gate-failing distillation still rewrites
  `--save`.

Measured before (documented live CLI runs, `docs/LIVE_CLI_WIRING.md` §3, tiny
`d_model=64` checkpoint, 67,600-byte corpus, real `wubu_fast`, CPU):

| run | base BPC | student BPC | teacher BPC | gate result |
| --- | ---: | ---: | ---: | --- |
| 40-step ckpt, 1 donor, 60 steps, 20 teacher steps | `2.0109` | `4.4133` | `4.2747` | `ok=0` (gates reject) |
| 40-step ckpt, 1 donor, 40 steps, 80 teacher steps | `2.0109` | `0.6808` | `0.3766` | `ok=0` (`max_bpc_gap`) |

In the first row distillation more than doubled the held-out BPC
(`2.0109 -> 4.4133`) while `rollback_triggered` stayed `false`, because the
merge did not regress. Reproduce the failure with your own equivalent
warm-start recipe (record the exact commands and numbers):

```sh
./wubu_fast --wizard-distill --load <warm-start.wubu> \
  --train <corpus> --val <val-corpus> \
  --wizard-export-donors 1 --wizard-export-dir <tmpdir> \
  --wizard-steps 60 --wizard-teacher-steps 20 \
  --wizard-report <report.json> --save <out.wubu>
```

## Research hop (Keenable primary sources, fetched live)

- **Student Decisions Also Matter in On-Policy Distillation**,
  <https://arxiv.org/abs/2612.01081> — on-policy distillation can degrade
  competence the student already had, and needs resistance where the teacher
  disagrees with a correct student decision.
- **Agentic-OPD: Recovering Forgotten Agent Capabilities via On-Policy
  Distillation for Agentic Tasks**, <https://arxiv.org/abs/2611.12799> — even a
  good teacher is only locally superior; indiscriminate distillation
  overwrites behaviour the student has already mastered, so the recipient's
  best measured state must be protected.
- **When Does Knowledge Distillation Hurt? Reliability-Aware Distillation for
  Low-Resource Language Summarization**, <https://arxiv.org/abs/2607.19956> —
  ~51.3% of training samples can actively harm student validation loss under
  standard KD; per-sample harm is measurable rather than assumed.

Design lesson for WuBu: a distillation run that is allowed to overwrite a
better student must compare against a measured best state and be able to
restore it bit-exactly, instead of relying only on an end-of-run gate.

## Goal

1. **Snapshot the post-merge student.** After the merge rollback decision and
   immediately before `wizd_distill_loop()`, take a bit-exact snapshot of the
   student weights (reuse the existing `pre_merge` ownership style; do not
   double-free).
2. **Gate distillation against the post-merge baseline.** Add a configurable
   `distill_rollback_bpc_tol` (new field in `WuBuWizardDistillConfig`, default
   fall back to the existing `rollback_bpc_tol` behaviour, validated
   non-negative and finite) plus `--wizard-distill-rollback-tol F` in
   `src/wubu_main.c` (wizard-distill flag parsing only — do not touch
   unrelated `wubu_main.c` paths). If the final held-out `student_bpc`
   regresses past `merge_bpc + distill_rollback_bpc_tol`, restore the post-merge
   snapshot and re-evaluate so the reported `student_bpc` is the restored one.
3. **Report the new state.** Extend `WuBuWizardDistillReport` and the JSON
   report with, at minimum: `distill_rollback_triggered`,
   `distill_rollback_restored`, `distill_rollback_bytes_differ` (0 proves
   bit-exact), plus `distill_bpc_delta = student_bpc - merge_bpc`. Keep every
   existing field and meaning unchanged.
4. **Never persist a gate-failing checkpoint.** Move the `--save` write so it
   only happens after the gates pass (or write the post-rollback weights only
   when the run is accepted). A rejected run must neither overwrite an existing
   `--save` target nor leave a new checkpoint behind.
5. **Add focused regression tests** in `tests/test_wizard_distill.c`:
   - a planted warm-start distillation regression triggers the rollback,
     restores bit-exactly (`distill_rollback_bytes_differ == 0`), and the
     reported `student_bpc` equals `merge_bpc`;
   - an improving run does not roll back (`distill_rollback_triggered == false`);
   - invalid (NaN / negative) `distill_rollback_bpc_tol` is rejected;
   - a rejected run does not create/overwrite the `--save` path.
6. **Extend the gate** `scripts/wubu_wizard_distill_gate.py` to require the new
   report fields and check `student_bpc == merge_bpc` when
   `distill_rollback_restored` is true, and add a `--self-test` planted
   regression that would have shown the old `4.4133`-style loss without the
   rollback.
7. **Measure before and after** with exact commands and numbers: reproduce the
   warm-start regression above, then show the same run now restores the
   post-merge BPC and reports the rollback fields and `ok=0` only if a genuine
   gate still fails. Keep `make eval-wizard-distill` passing.
8. Keep D10/D11/D12 and long-context NIAH (`2/4 = 50%`, one-sided `p = 0.2617`)
   as `CONFIRMED_WEAKNESS` unless a real checkpoint beats chance at `p < 0.05`.

## Documentation

Update `README.md`, `docs/WIZARD_DISTILL.md` and `docs/LIVE_CLI_WIRING.md` §3
with the new rollback field names, CLI flag, exact before/after commands and
numbers, and the honest caveat that the rollback protects the *post-merge*
student, not a held-out dataset that neither the merge nor distillation saw.
Do not claim the self-teacher seed losses or the absorption baseline are fixed
(owned by finished `phase21_l21` and running `phase21_l27`).

## Required feature verification (fast only)

Run only focused checks; never run `scripts/wubu_regression_eval.sh`.

- `make -j4 all && make -j4 fast` with `-Werror` clean.
- `./scripts/check_all_headers.sh`
- `./test_wizard_distill` (and its ASan/UBSan build if available),
  `make eval-wizard-distill`, and the new gate `--self-test`.
- Reproduce the warm-start regression and show the restored result.
- NEVER run the full `scripts/wubu_regression_eval.sh`.

## Rules

- Timeless names only; no numeric version suffixes or dotted version tags in
  filenames, binaries, structs, functions, macros, or code.
- No hardcoded manifold constants or hyperparameters — every threshold comes
  from config/CLI.
- Do not edit `src/wubu_wizard_train.*`, `src/wubu_wizard_main.c`,
  `src/wubu_continual_train.*`, `src/wubu_os_agent.*`, `src/wubu_os_main.c`,
  the self-teacher path, BLT, scaling, or GPU files.
- Do not touch `/workspace/WuBuPreTrain` main, do not push, and do not run the
  full regression script.
- Remove untracked test binaries and temporary checkpoints before committing,
  inspect the staged diff for secrets and unrelated changes, and commit cleanly
  on `feat/phase21-l28-wizard-distill-rollback` only.
