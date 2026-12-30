# Phase 21 Lane 21: close remaining wizard self-teacher seed losses

Work in `/workspace/WuBuPreTrain-phase21-l21` on branch
`feat/phase21-l21-wizard-seed-losses`, starting from
`feat/phase21-l16-wizard-teacher-adapt` at `aa77689`.

Do not touch main, push, or use another lane's worktree. Do not edit
loss-adaptive scaling (running `phase21_l17`), BLT compute-matched quality
(running `phase21_l19`), the bare `--live` write barrier (running
`phase21_l20`), or the running merge train. Do not add another sandbox wrapper.
Do not run the full `scripts/wubu_regression_eval.sh`.

## Measured weakness (independently rerun on `aa77689`)

Lane 16 added opt-in privileged teacher adaptation. Default
`teacher_adapt_steps = 0` stays the Lane 3 consensus path. With
`--teacher-adapt-steps 2 --teacher-adapt-lr 0.0003 --teacher-adapt-kl-weight 1.0`,
the 40-step tiny self-teacher sweep was rerun independently and matched the
lane report:

| seed | consensus before (`teacher_adapt_steps=0`) | adapted after |
|---|---|---|
| 42 | `+0.003032532262` | `+0.001360536827` |
| 43 | `+0.001401590046` | `+0.00619722746` |
| 44 | `-0.0005533763655` | `-7.094650589e-05` |
| 7 | `-0.005329191841` | `-0.001753275515` |
| 99 | `-0.002154107729` | `-0.0005386774801` |

Adaptation improves seeds 43, 44, 7, and 99, but seed 42 gets worse, and seeds
44, 7, and 99 remain below their matched baselines. The self-teacher gate
exits nonzero on those three seeds. Teacher oracle NLL did fall on every
adapted seed, including the ones whose student BPC gain stayed negative, so a
lower teacher NLL is not a student win. `test_wizard_self_teacher` passed
174/174. This remains `CONFIRMED_WEAKNESS`. Do not retune the consensus
threshold just to flip the sign, and do not change the default away from
`teacher_adapt_steps = 0` unless a measured five-seed result beats the matched
baseline on every seed without regressing seed 42 or 43.

Recipe used:

```sh
./wubu_wizard_train --self-teacher \
    --steps 40 --batch 8 \
    --warmup-steps 60 --warmup-lr 0.003 --lr-warmup-steps 4 \
    --lr 0.00002 --lr-min 0.00002 --temperature 2.0 \
    --max-trajectory-tokens 4 --min-outcome-tokens 2 --feedback-tokens 3 \
    --outcome-weight-base 1.0 --outcome-weight-scale 0.5 \
    --outcome-weight-min 0.0 --outcome-weight-max 2.0 \
    --teacher-gate-margin 0.0 \
    --consensus-samples 3 --consensus-threshold 0.5 \
    --eval-tokens 20000 --seed <seed> --report <out.json>
```

## Research hop

Use `/home/box/.cargo/bin/keenable search` and `keenable fetch` for live
research. Do not invent citations. Start from the Lane 16 sources already in
`docs/WIZARD_PRIVILEGED_SELF_TEACHER.md` (π-Distill, PAST, GATES) and hop to
adjacent work on when privileged distillation hurts the student, including
cases where teacher NLL improves while student held-out BPC regresses.

## Goal

Find and fix the remaining student-side loss on seeds 44, 7, and 99, and the
seed-42 regression caused by adaptation, without hiding a loss by changing the
metric, the seed set, or the gate threshold.

1. Measure first. Reproduce the table above on `aa77689` before editing.
2. Diagnose why teacher oracle NLL improves while student `bpc_gain` stays
   negative, using the recorded drift/distill split.
3. Implement a config-driven, fail-closed change. Keep timeless names. Do not
   hardcode manifold constants or hyperparameters.
4. Keep `teacher_adapt_steps = 0` able to reproduce the Lane 16 default
   numbers unless you document a deliberate, measured reason.
5. Rerun all five seeds before and after. Report exact `bpc_gain`, drift,
   distill, and whether the self-teacher gate passed.
6. If any of seeds 42, 43, 44, 7, or 99 is still below its matched baseline,
   keep `CONFIRMED_WEAKNESS`. Do not claim the wizard teacher is fixed.
7. Add a focused regression test for whatever invariant you actually fix.
8. Update `README.md` and the wizard docs with the exact before/after numbers
   and the honest verdict.

Commit on the lane branch only. Leave the worktree clean of untracked binaries.
