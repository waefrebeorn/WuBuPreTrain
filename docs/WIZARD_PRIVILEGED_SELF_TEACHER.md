# Wizard Privileged Self-Teacher and Environment-Calibrated Distillation

Phase 20 Lane 5 adds a privileged self-teacher to the wizard-native training
loop: the current policy scores the student's own rollouts while conditioning
on privileged environment feedback that the student forward pass never sees.
The distillation weight is driven by a **measured outcome advantage** (byte
match against the environment oracle), not by the likelihood shift induced by
the privileged context. Truncated and reasoning-only trajectories are dropped
before they enter the distillation batch.

Everything is config/CLI driven via `WuBuWizardSelfTeacherConfig`
(`include/wubu_wizard_distill.h`); no manifold constant or hyperparameter is
baked into the code.

## Mechanism

1. **Privileged teacher view (isolated).**
   `wubu_wizard_self_teacher_build_views()` builds two non-aliasing buffers:
   - `student_view` = the prompt only (the exact bytes handed to the student
     forward pass),
   - `teacher_view` = `[privileged_marker][feedback bytes][prompt]`, where the
     feedback is the held-out environment oracle continuation.
   The builder fails closed and reports `WUBU_WIZARD_FEEDBACK_LEAK_OVERLAP`
   (shared storage) or `WUBU_WIZARD_FEEDBACK_LEAK_CONTENT` (marker/feedback
   visible in the student bytes). The run increments `feedback_leak_count` and
   aborts if the externally supplied student view (the prompt) contains the
   marker, so leakage is a hard gate failure, not a warning. Bytes the student
   sampled itself are ordinary vocabulary symbols — the marker byte is a legal
   token — and are never counted as a leak (Phase 20 Lane 10 fix).
   `report.student_view_digest` and `report.teacher_view_digest` record the
   two views.
2. **Outcome-calibrated weight.**
   Each accepted rollout is scored against the oracle continuation
   (byte match accuracy mapped to `[-1, 1]`), group-normalised into an
   advantage (GRPO-style mean/std, `advantage_eps` floor), and mapped to a
   distillation weight `clamp(base + scale * advantage, min, max)` by
   `wubu_wizard_self_teacher_outcome_weight()`. The loop records the mean,
   min and max weight (`outcome_weight_*`) and the mean/min/max advantage
   (`outcome_advantage_*`). The teacher's likelihood shift never enters the
   weight.
3. **Trajectory rejection.**
   The student samples up to `max_trajectory_tokens` bytes and stops when it
   emits `outcome_terminator`. `wubu_wizard_self_teacher_classify_trajectory()`
   rejects:
   - **truncated**: the token cap was reached without the terminator,
   - **reasoning-only**: fewer than `min_outcome_tokens` answer bytes before
     the terminator, or an all-whitespace answer.
   Accept, truncated and reasoning-only counts are all reported.
4. **On-policy distillation.** The frozen copy of the current policy scores the
   student's accepted tokens from the privileged view; the student gradient
   uses `wubu_seq_distill_target_grad` over the student-only sequence, weighted
   per trajectory, then applies the interior-ball-guarded AdamW step.

## CLI

```sh
./wubu_wizard_train --self-teacher \
    --steps 40 --batch 8 \
    --warmup-steps 60 --warmup-lr 0.003 --lr-warmup-steps 4 \
    --lr 0.00002 --lr-min 0.00002 --temperature 2.0 \
    --max-trajectory-tokens 4 --min-outcome-tokens 2 --feedback-tokens 3 \
    --outcome-weight-base 1.0 --outcome-weight-scale 0.5 \
    --outcome-weight-min 0.0 --outcome-weight-max 2.0 \
    --eval-tokens 20000 --seed 42 --report self_teacher_report.json
```

All options are also accepted as `key=value` via `--config`. The report uses
schema `wubu.wizard_self_teacher.report/1`. A gate miss (including
`feedback_leak_count != 0` or `bpc_gain < min_bpc_gain`) returns exit status 1
after the report is written.

## Unit + sanitizer test

`tests/test_wizard_self_teacher.c` (built as `test_wizard_self_teacher` and
`test_wizard_self_teacher_san`) asserts:

- an isolated pair yields a prompt-only student view with no marker/feedback;
  shared storage and marker-tainted prompts are flagged as leaks;
- a complete trajectory is accepted while length-cap, missing-terminator and
  whitespace-only trajectories are rejected;
- a higher measured outcome advantage yields a larger distillation weight,
  zero `outcome_weight_scale` collapses the weights (ignored-weight guard),
  non-finite advantages are rejected;
- a short full run has `feedback_leak_count == 0`, `feedback_isolated == true`,
  distinct view digests, accounted accept/reject totals, varying weights when
  advantages vary, `max_bn2 <= bn2_max`, and zero NaN/Inf.

## Measured live comparison (CPU, tiny preset, seed 42)

Geometry: `d_model=64 layers=2 heads=8 d_ff=128 ctx=64 vocab=256` (the
`WUBU_SCALE_TINY` preset, i.e. the self-teacher defaults), `eval_tokens=20000`,
`curvature=0.5`.  The geometry previously printed here (`d_model=32 layers=2
heads=4 d_ff=64 ctx=16`) was the unit-test configuration, not the run that
produced the numbers below (Phase 20 Lane 10 correction).

Unrelated, non-matched baseline (`wubu_wizard_train --teacher ...`, 200 steps,
batch 2, teacher_steps 60, warmup 10, lr 0.003 / 0.001): it starts from a
different BPC and a different recipe, so its gain is listed for reference only
and is never treated as a matched comparison.

| metric | value |
| --- | --- |
| control_bpc | `8.12571062` |
| absorbed_bpc | `8.08350409` |
| student_bpc | `3.3519013` |
| bpc_gain | `4.77380933` |
| max_bn2 | `0.582775884` |

Matched before/after (same seed, same geometry, same held-out window; the
`baseline_bpc` is measured immediately before the self-teacher loop starts):

```sh
./wubu_wizard_train --self-teacher \
    --steps 40 --batch 8 \
    --warmup-steps 60 --warmup-lr 0.003 --lr-warmup-steps 4 \
    --lr 0.00002 --lr-min 0.00002 --temperature 2.0 \
    --max-trajectory-tokens 4 --min-outcome-tokens 2 --feedback-tokens 3 \
    --outcome-weight-base 1.0 --outcome-weight-scale 0.5 \
    --outcome-weight-min 0.0 --outcome-weight-max 2.0 \
    --eval-tokens 20000 --seed 42 --report self_teacher_report.json
```

| metric | value |
| --- | --- |
| initial_bpc (random init) | `8.187802776` |
| baseline_bpc (after CE warmup, before self-teacher) | `1.133487876` |
| student_bpc (after self-teacher) | `1.145275215` |
| bpc_gain | `-0.01178733888` |
| trajectories_total | `320` |
| trajectories_accepted | `75` |
| truncated_rejected | `160` |
| reasoning_only_rejected | `85` |
| outcome_score_mean | `0.06` |
| outcome_weight_mean / min / max | `1.000723937` / `0` / `1.866025404` |
| mean_kl | `0.001336779338` |
| student_oracle_nll / teacher_oracle_nll | `1.570008446` / `1.590609069` (259 positions) |
| max_bn2 | `0.511959195` |
| feedback_leak_count | `0` |
| student_view_digest / teacher_view_digest | `cbea935b2cfe69b8` / `d7b278cf335cf9c7` |

## Diagnosis of the held-out BPC regression (Phase 20 Lane 8)

Each hypothesis was measured against the same seed/geometry before any code
change:

| hypothesis | measurement | verdict |
| --- | --- | --- |
| sign error in the distillation gradient | finite-difference check on `wubu_seq_distill_target_grad`: a `-1e-6*g` step lowers KL `0.147949079 → 0.147947211`; `+1e-6*g` raises it `0.147950928` | ruled out |
| learning rate | seed-42 sweep `1e-6` `-0.000606967`, `5e-6` `-0.003493161`, `2e-5` `-0.011787339`, `1e-4` `-0.314376655` | scales with lr; sign never flips |
| outcome-weight scale | uniform weights (`--outcome-weight-scale 0`): `-0.007360340`; all-zero weight (Adam/weight-decay only): `-0.000015` | not the cause |
| rejected-trajectory starvation | `--max-trajectory-tokens 8`: `175/320` accepted, `-0.001725382`; `--sample-temperature 0.5`: `96` accepted, `-0.018042273` | not the cause |
| teacher refresh | frozen teacher at CE-warmup: seeds 42/43/44/7/99 `-0.004673657` / `-0.005885307` / `-0.002264889` / `-0.005092144` / `-0.000922933`; refreshed teacher `-0.011787339` / `-0.010071068` / `-0.003422388` / `-0.004605598` / `-0.001050712` | compounds drift; freezing still regresses |
| seed noise | seeds 42/43/44/7/99 gains `-0.011787339` / `-0.010071068` / `-0.003422388` / `-0.004605598` / `-0.001050712` | systematic, not noise |

Root cause: the privileged view does not produce a better teacher on this
checkpoint.  Across the 259 distilled answer positions of the seed-42 run the
teacher conditioned on `[marker][feedback][prompt]` has a mean oracle-byte NLL
of `1.590609069` nats vs the student's own `1.570008446` nats (teacher better
on 141/259 positions = 54.4%).  The tiny CE-warmed byte model never learned to
condition on an out-of-distribution 4-byte prefix, so `KL(teacher || student)`
pulls the held-out distribution away from its optimum.  Longer runs make this
monotonically worse (`120` steps `-0.0781`, `200` steps `-0.1461`), and
temperature does not move the optimum (the KL minimum is the teacher's own
distribution: `T=1` `-0.017117`, `T=4` `-0.011622`, `T=8` `-0.014295`).

A separate C11 defect was found while diagnosing: the marker-leak guard scanned
the whole student sequence (prompt + sampled trajectory), so a student sample
that happened to emit the marker byte was counted as privileged-feedback
leakage and aborted the run (reproducible with `--max-trajectory-tokens 12`,
`feedback_leak_count = 1`).  The guard now scans only the student-visible
prompt prefix; the isolation invariant is unchanged.

**Verdict (honest):** in the matched short run the privileged self-teacher
still does **not** beat the before baseline on held-out BPC — it regresses by
`0.01178733888` BPC (`1.133487876 → 1.145275215`).  The mechanism (isolated
privileged view, outcome-calibrated weight, truncated/reasoning-only
rejection) is implemented and passes its hard invariants, but no win is
claimed for the distillation outcome here.

## Known weaknesses (unchanged)

- D10/D11/D12 and long-context NIAH `2/4 = 50%`, one-sided `p = 0.2617` remain
  `CONFIRMED_WEAKNESS`.
- The "held-out" validation corpus is still same-generator synthetic text.
- The privileged feedback is an oracle continuation from a random synthetic
  corpus, which the tiny untrained channel cannot yet exploit usefully; the
  measured negative BPC delta above is the result of this run, not a claim of
  improvement.

## Phase 20 Lane 10 red-team audit

- Re-ran the published command with the tiny preset geometry and reproduced
  every number in the table above byte-for-byte (initial `8.187802776`,
  baseline `1.133487876`, student `1.145275215`, `75/160/85` rollouts,
  `feedback_leak_count = 0`, `outcome_weight_mean = 1.000723937`).
- Re-running the same command at the geometry that was previously printed
  (`d_model=32, heads=4, d_ff=64, ctx=16`) exposed a false-positive leak: the
  run aborted at step 10 with `feedback_leak_count = 1` because the student
  sampled the marker byte `0x1F` as an ordinary token while the leak guard
  scanned the whole student sequence (prompt + sampled trajectory). The guard
  now scans only the externally supplied prompt (`src/wubu_wizard_distill.c`);
  a marker that really sits in the prompt still fails closed.
- New regression tests in `tests/test_wizard_self_teacher.c`: `[6]` runs the
  `32/4/64/16` geometry for 12 steps and requires `feedback_leak_count == 0`,
  `feedback_isolated == true` and `steps_run == distill_steps`; `[7]` feeds a
  marker-tainted training corpus and requires the run to abort with
  `feedback_leak_count > 0` and `feedback_isolated == false`.
- The geometry line in this document is corrected to the tiny preset used for
  the measured run.
