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
4. **Teacher-quality gate (verified-before-distill).** At every answer
   position the loop evaluates the oracle-byte negative log-likelihood under
   both the student's and the privileged teacher's logits and calls
   `wubu_wizard_self_teacher_gate_position()`. The teacher's distribution is
   copied into the distillation target only when
   `teacher_nll + teacher_gate_margin < student_nll`; otherwise the target
   keeps the student's own row (zero KL pull at that position). This prevents
   the KL term from dragging the student toward a privileged view that is
   worse than its own on the answer bytes. `teacher_gate_positions_kept` /
   `teacher_gate_positions_skipped` and the
   `student_oracle_nll` / `teacher_oracle_nll` diagnostics make the decision
   auditable.
5. **On-policy distillation.** The frozen copy of the current policy scores the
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
    --teacher-gate-margin 0.0 \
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
- the teacher-quality gate keeps a position only when the privileged
  teacher's oracle-byte NLL beats the student's by at least
  `teacher_gate_margin`, rejects ties, within-margin improvements, negative
  margins and non-finite NLLs;
- a short full run has `feedback_leak_count == 0`, `feedback_isolated == true`,
  distinct view digests, accounted accept/reject totals, varying weights when
  advantages vary, kept + skipped == oracle positions, `max_bn2 <= bn2_max`,
  and zero NaN/Inf.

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
    --teacher-gate-margin 0.0 \
    --eval-tokens 20000 --seed 42 --report self_teacher_report.json
```

| metric | value |
| --- | --- |
| initial_bpc (random init) | `8.187802776` |
| baseline_bpc (after CE warmup, before self-teacher) | `1.133487876` |
| student_bpc (after self-teacher, **before the gate fix**) | `1.145275215` |
| bpc_gain (before the gate fix) | `-0.01178733888` |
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

**Verdict before the fix (Phase 20 Lane 8, honest):** in the matched short run
the ungated privileged self-teacher did **not** beat the before baseline on
held-out BPC — it regressed by `0.01178733888` BPC
(`1.133487876 → 1.145275215`).

## Fix: verified teacher-quality gate (Phase 20 Lane 14)

The Lane 8 diagnosis says the KL target was pulling toward a privileged
distribution that was worse than the student's own on the oracle bytes.  The
fix keeps the privileged view, the outcome-calibrated weight and the
trajectory rejection unchanged, and adds one rule at the answer positions:
distill from the teacher only where its oracle-byte NLL actually beats the
student's.

```c
/* wubu_wizard_self_teacher_gate_position() */
teacher_nll + cfg->teacher_gate_margin < student_nll
```

- Rejected positions keep the student's own row in the target, so the KL at
  that position is `KL(student || student) = 0` (no gradient).  There is no
  new hyperparameter to tune: `teacher_gate_margin` defaults to `0.0` and is
  settable through `--teacher-gate-margin`.
- The gate is not a rollback or a hidden re-run: the loop still counts every
  accepted trajectory, every answer position, and both the student and the
  teacher oracle NLL; `teacher_gate_positions_kept` and
  `teacher_gate_positions_skipped` are reported, and a run that distills zero
  positions fails the gate.

Matched before/after on the same seed-42 comparison (identical geometry,
warmup, held-out window and `baseline_bpc`):

| metric | value |
| --- | --- |
| initial_bpc (random init) | `8.187802776` |
| baseline_bpc (after CE warmup, before self-teacher) | `1.133487876` |
| student_bpc (after self-teacher) | `1.125722322` |
| bpc_gain | **`+0.00776555372`** |
| trajectories_total | `320` |
| trajectories_accepted | `70` |
| truncated_rejected | `170` |
| reasoning_only_rejected | `80` |
| outcome_score_mean | `0.04285714286` |
| outcome_weight_mean / min / max | `1` / `0.08144134646` / `1.790569415` |
| mean_kl | `0.000459710887` |
| student_oracle_nll / teacher_oracle_nll | `1.578730663` / `1.580097867` (242 positions) |
| teacher_gate_positions_kept / skipped | `114` / `128` |
| max_bn2 | `0.511959195` |
| feedback_leak_count | `0` |
| student_view_digest / teacher_view_digest | `cbea935b2cfe69b8` / `d7b278cf335cf9c7` |

The raw teacher is still slightly worse than the student in aggregate (the
honest Lane 8 finding is preserved), but the gate restricts distillation to
the 114 of 242 positions where the privileged teacher measurably wins.

Longer matched runs now improve monotonically instead of degrading:

| steps (seed 42) | before the gate | after the gate |
| --- | --- | --- |
| 40 | `-0.01178733888` | `+0.00776555372` |
| 120 | `-0.0781` | `+0.01135063785` |
| 200 | `-0.1461` | `+0.01835490528` |

Seed sweep (40 steps, `teacher_gate_margin = 0.0`):

| seed | before | after |
| --- | --- | --- |
| 42 | `-0.011787339` | `+0.007765554` |
| 43 | `-0.010071068` | `-0.001490430` |
| 44 | `-0.003422388` | `-0.000093462` |
| 7 | `-0.004605598` | `+0.000087586` |
| 99 | `-0.001050712` | `+0.001238377` |

The gate moves each seed's 40-step gain up relative to the ungated run, but
that is not the same as beating the baseline: seeds 43 (`-0.001490430`) and 44
(`-0.000093462`) still regress vs. baseline at the zero-margin default and
return exit status 1 under `min_bpc_gain = 0`; only seeds 42, 7 and 99 beat
baseline.  A small margin (`--teacher-gate-margin 0.01`) also turns seeds 43
and 44 positive (`+0.005849` / `+0.000321` / `+0.000635` on 42/43/44) at the
cost of a smaller seed-42 gain; the reported matched comparison uses the
zero-margin default.

## Independent red-team of the teacher-quality gate (Phase 20 Lane 18)

Re-measured `a154e20` on the tiny preset (seed 42, 40 steps): the matched
seed-42 numbers reproduce exactly (`baseline_bpc = 1.133487876`,
`student_bpc = 1.125722322`, `bpc_gain = +0.00776555372`,
`teacher_gate_positions_kept = 114`, `skipped = 128` of `242` oracle
positions, `feedback_leak_count = 0`).  120 steps (`+0.01135063785`) and
200 steps (`+0.01835490528`) also reproduce.

Confirmed weaknesses:

1. **"Improved vs. ungated" hides a remaining baseline loss.**  The 40-step
   seed sweep is not a universal win: seed 43 gains `-0.001490430` and seed
   44 gains `-0.000093462` vs. baseline (both exit status 1 under the default
   `min_bpc_gain = 0`).
2. **The gate is answer-conditioned on training labels.**  It selects a
   position from `oracle[j + 1 - prompt_len]` (the training ground-truth
   answer byte) rather than the on-policy token
   `traj[j + 1 - prompt_len]` the student actually predicts there.  It never
   reads the held-out validation corpus: replacing `--val` leaves
   `teacher_gate_positions_kept` / `skipped` unchanged at `114` / `128`
   (`feedback_leak_count = 0`), so this is label-conditioned training, not an
   evaluation-answer leak.
3. **The reported gain includes weight-decay drift.**  With an unreachable
   `teacher_gate_margin` (`kept = 0`, `skipped = 263`, `mean_kl = 0`, exit
   status 1) the 40-step AdamW loop alone moves seed-42 BPC from
   `1.133487876` to `1.131128950` (`bpc_gain = +0.002358926`).  Only
   `+0.005406628` of the seed-42 gain is gate distillation.  The zero-kept
   control on seeds 43/44/7/99 was `+0.001837679` / `-0.018788506` /
   `+0.000551610` / `-0.022119482`.
4. **The original tests were partly tautological.**  `test_teacher_gate` only
   exercised the standalone predicate, and `kept + skipped ==
   oracle_nll_positions` holds by construction.  Lane 18 adds regression
   tests for fail-closed zero-kept behaviour, zero-KL skipped rows,
   held-out-corpus independence, and the doc truthfulness above.

## Drift/distillation separation and remaining seed losses (Phase 20 Lane 22)

Lane 18 folded the non-distillation drift into the single `bpc_gain` number.
The report now measures both components explicitly by rerunning the exact
same CE warmup and optimizer schedule with the teacher gate suppressed (an
unreachable `teacher_gate_margin`, so `kept = 0`, `skipped == oracle
positions`, `mean_kl = 0`) and publishing the new metrics:

| report field | definition |
| --- | --- |
| `control_bpc` | BPC of the matched zero-kept control run |
| `drift_gain` | `baseline_bpc - control_bpc` (non-distillation drift) |
| `distill_gain` | `control_bpc - student_bpc` (gate distillation) |
| `drift_control_ran` | whether the control loop was actually measured |

`bpc_gain == drift_gain + distill_gain` by construction, and a run that
already keeps zero positions reuses itself as its own control. The control is
on by default (`cfg->drift_control`, CLI `--drift-control 0|1`).

Measured before any behaviour change (40 steps, `teacher_gate_margin = 0.0`,
identical geometry/warmup/held-out window, tiny preset):

| seed | baseline_bpc | control_bpc | student_bpc | bpc_gain | drift_gain | distill_gain | kept / positions |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | `1.133487876` | `1.131128950` | `1.125722322` | `+0.00776555372` | `+0.002358925555` | `+0.005406628165` | `114 / 242` |
| 43 | `1.051631547` | `1.049793868` | `1.053121977` | `-0.001490430028` | `+0.001837679219` | `-0.003328109248` | `138 / 284` |
| 44 | `0.9416795609` | `0.9604680671` | `0.941773023` | `-0.00009346214747` | `-0.01878850623` | `+0.01869504409` | `116 / 232` |
| 7 | `0.9452495576` | `0.9446979478` | `0.9451619714` | `+0.00008758624804` | `+0.0005516098532` | `-0.0004640236052` | `82 / 184` |
| 99 | `1.062549122` | `1.084668604` | `1.061310745` | `+0.001238377308` | `-0.02211948197` | `+0.02335785928` | `106 / 224` |

The two remaining baseline losses have opposite causes: seed 43 loses because
gate distillation itself is negative (`distill_gain = -0.003328109248`) while
drift happens to offset part of it, whereas seed 44 gains `+0.01869504409`
from distillation but loses `-0.01878850623` to drift.

A follow-up diagnostic corrects the Lane 18 label "weight-decay drift": with
`student.cfg.lambda_conf` zeroed for the distillation gradient only (baseline
unchanged at `1.133487876`), the 40-step zero-kept control moves seed-42 BPC to
`1.133503126` (`bpc_gain = -1.525006654e-05`). The observed zero-kept drift is
therefore dominated by the `lambda_conf` ball-confinement gradient that
`wubu_seq_distill_target_grad` applies over every position, not by AdamW
weight decay alone. The reported field is named `drift_gain` for that reason.

Attempts to remove the remaining seed-43/44 losses with a real C11 change
(same geometry, same baseline, no gate loosening and no seed-specific
tuning):

| change | 42 | 43 | 44 | 7 | 99 | verdict |
| --- | --- | --- | --- | --- | --- | --- |
| none (current default) | `+0.007766` | `-0.001490` | `-0.000093` | `+0.000088` | `+0.001238` | 2 losses |
| pure-KL gradient (no `lambda_conf`) | `+0.004789` | `-0.003779` | `+0.001858` | `-0.001063` | `+0.001240` | fixes 44, breaks 7, deepens 43 |
| `teacher_gate_margin = 0.005` | `+0.008365` | `-0.001414` | `+0.000793` | `-0.000374` | `+0.000100` | breaks 7 |
| `teacher_gate_margin = 0.01` | `+0.005849` | `+0.000321` | `+0.000635` | `-0.000542` | `-0.001271` | breaks 7 and 99 |
| `teacher_gate_margin = 0.02` | `+0.008750` | `-0.001338` | `-0.000314` | `-0.000796` | `-0.000636` | breaks 44, 7, 99 |
| gate on the on-policy token | `-0.008331` | `-0.003293` | `-0.001084` | `-0.001140` | `+0.001785` | worse on four seeds |
| gate also requires teacher top-1 == oracle | `-0.000114` | `-0.001784` | `+0.003231` | `+0.004316` | `+0.002572` | breaks 42 and 43 |
| gate also requires on-oracle student prefix | `-0.010351` | `-0.001591` | `+0.001880` | `+0.004287` | `+0.002320` | breaks 42 and 43 |

None of these is a fix: they trade one seed's loss for another's and were
rejected rather than tuned to the measured seeds.

**CONFIRMED_WEAKNESS (Phase 20 Lane 22):** at the zero-margin default, seeds
43 (`bpc_gain = -0.001490430028`) and 44 (`bpc_gain = -0.00009346214747`)
still regress vs. their matched baseline and return exit status 1 under
`min_bpc_gain = 0`. Seed 7 is net positive (`+0.00008758624804`) but its
distillation component is negative (`-0.0004640236052`). No seed-sweep claim
of universal improvement is made. 120/200-step seed-42 monotonic gains and
the seed-42 default result (`+0.00776555372`, of which
`+0.005406628165` is gate distillation and `+0.002358925555` is drift) are
unchanged.

## Consensus-gated privileged self-teacher (Phase 21 Lane 3)

Primary sources:

- **GATES** — *Self-Distillation under Privileged Context with Consensus
  Gating* (arXiv:2602.20574, <https://arxiv.org/abs/2602.20574>): sample `k`
  tutor rollouts per question, keep a question only when at least `tau` of
  them agree on the same final answer, and let questions below threshold
  contribute zero loss.
- **OPSD** — *On-Policy Self-Distillation* (arXiv:2601.18734,
  <https://arxiv.org/abs/2601.18734>): a single model is both teacher (with
  privileged context) and student (question only), and the per-token
  divergence is minimised along the student's own rollouts. This is the
  on-policy KL this loop already applies; consensus gating is layered on top
  of it.

Mechanism in this repo:

- `WuBuWizardSelfTeacherConfig::consensus_samples` (`k`) and
  `consensus_threshold` (modal fraction in `(0, 1]`) are config/CLI fields
  (`--consensus-samples`, `--consensus-threshold`). `k < 2` disables the
  gate. Defaults are `k = 3` and `threshold = 0.5`, i.e. at least 2 of 3
  tutor rollouts must agree on the same answer.
- Before an accepted student trajectory is distilled, the frozen teacher
  samples `k` rollouts from the privileged view
  (`[marker][feedback][prompt]`), stopping on `outcome_terminator`. Tutor
  sampling uses its own deterministic RNG stream derived from `seed`, so the
  student's rollout stream is unchanged. Incomplete or
  reasoning-only tutor rollouts (cap hit, missing terminator, fewer than
  `min_outcome_tokens` answer bytes, or all whitespace) abstain.
- `wubu_wizard_self_teacher_consensus_gate()` passes a question only when the
  modal answer group covers at least `ceil(threshold * k)` rollouts and at
  least two rollouts agree; non-finite or out-of-range thresholds fail
  closed.
- Questions without consensus keep the student's own target row at every
  answer position (zero KL pull). Inside a consensus-passed question the
  existing teacher-quality gate (`teacher_nll + margin < student_nll`) still
  decides position by position, so the zero-kept control (`--teacher-gate-margin
  1e9`, `kept = 0`, `mean_kl = 0`) and the `control_bpc` / `drift_gain` /
  `distill_gain` split are unchanged. `teacher_gate_positions_kept` counts
  positions that pass both gates, and `kept + skipped == oracle_nll_positions`
  still holds. The report adds `consensus_questions_total/passed/rejected` and
  `consensus_positions_passed/rejected`.

CLI example (default gate on; add `--consensus-samples 0` to reproduce L22):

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
    --eval-tokens 20000 --seed 42 --report self_teacher_report.json
```

### Measured before/after (tiny preset, 40 steps, `teacher_gate_margin = 0.0`)

Before = L22 default (single-rollout gate, consensus disabled via
`--consensus-samples 0`; reproduced bit-for-bit on all five seeds).
After = consensus gate on (`--consensus-samples 3 --consensus-threshold 0.5`).
Identical geometry, warmup, steps, held-out window and seeds; no baseline
was changed.

| seed | arm | baseline_bpc | control_bpc | student_bpc | bpc_gain | drift_gain | distill_gain | consensus q | kept / positions |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | before | `1.133487876` | `1.13112895` | `1.125722322` | `+0.00776555372` | `+0.002358925555` | `+0.005406628165` | — | `114 / 242` |
| 42 | consensus | `1.133487876` | `1.13112895` | `1.130455344` | `+0.003032532262` | `+0.002358925555` | `+0.0006736067073` | `24 / 78` | `36 / 271` |
| 43 | before | `1.051631547` | `1.049793868` | `1.053121977` | `-0.001490430028` | `+0.001837679219` | `-0.003328109248` | — | `138 / 284` |
| 43 | consensus | `1.051631547` | `1.049793868` | `1.050229957` | `+0.001401590046` | `+0.001837679219` | `-0.0004360891727` | `20 / 84` | `30 / 291` |
| 44 | before | `0.9416795609` | `0.9604680671` | `0.941773023` | `-0.00009346214747` | `-0.01878850623` | `+0.01869504409` | — | `116 / 232` |
| 44 | consensus | `0.9416795609` | `0.9604680671` | `0.9422329372` | `-0.0005533763655` | `-0.01878850623` | `+0.01823512987` | `27 / 70` | `41 / 249` |
| 7 | before | `0.9452495576` | `0.9446979478` | `0.9451619714` | `+0.00008758624804` | `+0.0005516098532` | `-0.0004640236052` | — | `82 / 184` |
| 7 | consensus | `0.9452495576` | `0.9446979478` | `0.9505787495` | `-0.005329191841` | `+0.0005516098532` | `-0.005880801694` | `11 / 52` | `12 / 177` |
| 99 | before | `1.062549122` | `1.084668604` | `1.061310745` | `+0.001238377308` | `-0.02211948197` | `+0.02335785928` | — | `106 / 224` |
| 99 | consensus | `1.062549122` | `1.084668604` | `1.06470323` | `-0.002154107729` | `-0.02211948197` | `+0.01996537424` | `22 / 73` | `37 / 250` |

`bpc_gain == drift_gain + distill_gain` holds for every row. `--consensus-samples 0`
reproduces the L22 before numbers exactly for all five seeds, so the
single-rollout path and the matched zero-kept control remain compatible.

**CONFIRMED_WEAKNESS (Phase 21 Lane 3):** consensus gating does **not** fix the
remaining seed losses. Under the default consensus gate, seeds 44
(`bpc_gain = -0.0005533763655`), 7 (`-0.005329191841`) and 99
(`-0.002154107729`) regress vs. their matched baselines and return exit
status 1 under `min_bpc_gain = 0`; seed 44's loss grew from
`-0.00009346214747` and seeds 7 and 99 flipped from small wins to losses.
Seed 43's loss is fixed (`-0.001490430028` → `+0.001401590046`) and seed 42
remains positive but smaller (`+0.00776555372` → `+0.003032532262`). The
consensus gate also cuts the number of distilled positions (seed 42:
`36 / 271` vs `114 / 242`), and the agreement signal is weak for this tiny
byte model because the privileged view is still out of distribution (the
Lane 8 diagnosis is unchanged): agreement among tutor rollouts does not
imply the privileged teacher is better than the student. A spot check of
`k = 4` and `k = 8` at threshold `0.5` on seed 42 gave `+0.001273550389` and
`-0.006179653457` (both below `k = 3`); no seed sweep was run for those
settings and they were not adopted.

## Privileged teacher adaptation (Phase 21 Lane 16)

The Lane 3 consensus gate fixes the *selection* of teacher targets but not the
teacher itself: the privileged teacher is a fresh copy of the student that was
only ever trained with plain CE on unprivileged text, so the
`[marker][feedback][prompt]` view is out of distribution.  Lane 16 teaches the
privileged copy how to use its privileged view before the consensus/quality
gates see it.

Primary sources:

- **π-Distill — Privileged Information Distillation for Language Models**
  (arXiv:2602.04942, <https://arxiv.org/abs/2602.04942>): a non-frontier model
  cannot reliably use privileged information and must explicitly learn to do
  so, while controlling the teacher–student distribution gap.
- **PAST — Privileged Adaptation from Complete Student Trajectories for
  On-Policy Self-Distillation** (arXiv:2608.08726,
  <https://arxiv.org/abs/2608.08726>): adapt the privileged teacher while
  regularizing it toward the frozen student, then freeze the adapted teacher
  and distill onto the student's own prefixes.
- **GATES — Self-Distillation under Privileged Context with Consensus Gating**
  (arXiv:2602.20574, <https://arxiv.org/abs/2602.20574>): the existing
  consensus gate; it is kept unchanged.

Mechanism in this repo:

- Config/CLI: `teacher_adapt_steps` (`--teacher-adapt-steps`, default `0` =
  feature off), `teacher_adapt_lr` (`--teacher-adapt-lr`, default `3e-4`) and
  `teacher_adapt_kl_weight` (`--teacher-adapt-kl-weight`, default `1.0`).  All
  three are `key=value` config keys too.
- `wubu_wizard_teacher_adapt()` is called once per self-teacher step, after the
  frozen teacher copy is taken (`teacher.params = student.params`) and before
  any student/teacher target rows are built.  It runs `teacher_adapt_steps`
  AdamW updates (`wizd_adam_step`, including the interior-ball guard) on the
  **teacher only**; the frozen student snapshot is passed as `const` and is
  never written.
- Each update draws a deterministic adaptation batch from the training corpus
  with its own RNG stream (`splitmix64(seed ^ constant)`), builds the
  privileged view `[marker][feedback][prompt]` and appends the oracle
  continuation, then minimizes

  ```
  CE(teacher, oracle continuation)
      + teacher_adapt_kl_weight * KL(frozen_student || teacher)
  ```

  The proximity term is the PAST/π-Distill anchor toward the frozen student.
  The student-distillation confinement term (`lambda_conf`) is not part of
  this teacher objective and is zeroed for the adaptation gradient; the
  interior-ball (`bn2_max`) guard still applies to every optimizer step.
- Fail-closed acceptance: the teacher parameters are snapshotted before the
  updates.  After the `teacher_adapt_steps` updates the privileged oracle NLL
  is re-measured on the same adaptation batch.  The adaptation is kept only
  when the NLL strictly improved, every value is finite, and the interior-ball
  bound holds; otherwise the snapshot is restored bit-for-bit.  The report
  records `teacher_adapt_calls` / `_calls_accepted`,
  `teacher_adapt_updates_attempted` / `_accepted` / `_rejected` and
  `teacher_adapt_nll_before` / `_after`.
- Determinism and isolation: the adaptation RNG stream is independent of the
  student rollout stream and the consensus tutor stream, so the student's
  rollouts, the consensus decisions and the view digests are bit-for-bit
  unchanged for a given seed (`test_teacher_adapt_full_run` checks this).
  `teacher_adapt_steps = 0` skips the code path entirely and reproduces
  `cf5421a` exactly on all five seeds (and with `--consensus-samples 0`).

CLI example (adaptation on):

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
    --teacher-adapt-steps 2 --teacher-adapt-lr 0.0003 \
    --teacher-adapt-kl-weight 1.0 \
    --eval-tokens 20000 --seed 42 --report self_teacher_report.json
```

### Measured five-seed sweep (tiny preset, 40 steps, `teacher_gate_margin = 0.0`)

Before = Lane 3 consensus arm (`--teacher-adapt-steps 0`, reproduced exactly).
After = consensus arm + privileged teacher adaptation with
`--teacher-adapt-steps 2 --teacher-adapt-lr 0.0003 --teacher-adapt-kl-weight
1.0`.  Identical geometry, warmup, steps, held-out window and seeds; every
adaptation call was accepted on all five seeds (40/40 calls, 80/80 updates).

| seed | arm | baseline_bpc | control_bpc | student_bpc | bpc_gain | drift_gain | distill_gain | consensus q | kept / positions | student / teacher oracle NLL |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | before | `1.133487876` | `1.13112895` | `1.130455344` | `+0.003032532262` | `+0.002358925555` | `+0.0006736067073` | `24 / 78` | `36 / 271` | `1.699506338` / `1.729114698` |
| 42 | adapted | `1.133487876` | `1.13112895` | `1.132127339` | `+0.001360536827` | `+0.002358925555` | `-0.0009983887284` | `25 / 78` | `50 / 270` | `1.469560922` / `1.476221576` |
| 43 | before | `1.051631547` | `1.049793868` | `1.050229957` | `+0.001401590046` | `+0.001837679219` | `-0.0004360891727` | `20 / 84` | `30 / 291` | `1.587868673` / `1.594728278` |
| 43 | adapted | `1.051631547` | `1.049793868` | `1.04543432` | `+0.00619722746` | `+0.001837679219` | `+0.004359548241` | `16 / 85` | `23 / 294` | `1.578725086` / `1.573484384` |
| 44 | before | `0.9416795609` | `0.9604680671` | `0.9422329372` | `-0.0005533763655` | `-0.01878850623` | `+0.01823512987` | `27 / 70` | `41 / 249` | `1.406300143` / `1.397445126` |
| 44 | adapted | `0.9416795609` | `0.9604680671` | `0.9417505074` | `-7.094650589e-05` | `-0.01878850623` | `+0.01871755973` | `28 / 72` | `68 / 256` | `1.450504396` / `1.457643828` |
| 7 | before | `0.9452495576` | `0.9446979478` | `0.9505787495` | `-0.005329191841` | `+0.0005516098532` | `-0.005880801694` | `11 / 52` | `12 / 177` | `1.468796493` / `1.489390099` |
| 7 | adapted | `0.9452495576` | `0.9446979478` | `0.9470028331` | `-0.001753275515` | `+0.0005516098532` | `-0.002304885368` | `8 / 51` | `11 / 173` | `1.575839878` / `1.593676125` |
| 99 | before | `1.062549122` | `1.084668604` | `1.06470323` | `-0.002154107729` | `-0.02211948197` | `+0.01996537424` | `22 / 73` | `37 / 250` | `1.442233911` / `1.438734128` |
| 99 | adapted | `1.062549122` | `1.084668604` | `1.0630878` | `-0.0005386774801` | `-0.02211948197` | `+0.02158080449` | `28 / 73` | `55 / 253` | `1.424147359` / `1.42656163` |

Adaptation acceptance (`teacher_adapt_nll_before → _after`, all 40/40 calls and
80/80 updates accepted): seed 42 `0.6764392179 → 0.5846243109`, 43
`0.7768909936 → 0.678291385`, 44 `0.6368040212 → 0.5545522941`, 7
`0.6835212827 → 0.595328381`, 99 `0.7267910662 → 0.6165536196`.  The adapted
teacher's privileged oracle NLL improved in every call, and `bpc_gain ==
drift_gain + distill_gain` for every row.

**CONFIRMED_WEAKNESS (Phase 21 Lane 16):** privileged teacher adaptation is
**not** a default win.  With the opt-in configuration above, relative to the
Lane 3 consensus arm, adaptation helps four of five seeds (43 `+0.001402 →
+0.006197`, 44 `-0.000553 → -0.000071`, 7 `-0.005329 → -0.001753`, 99
`-0.002154 → -0.000539`) but *degrades* seed 42 (`+0.003033 → +0.001361`,
distillation gain `-0.000998`).  Seeds 44, 7 and 99 still lose to their
matched baselines and exit 1 at `min_bpc_gain = 0`; only seeds 42 and 43 beat
their baselines.  A single-update variant (`--teacher-adapt-steps 1`) was also
mixed (seed 42 `+0.002733`, 43 `+0.000144`, 44 `+0.001429`, 7 `-0.004286`,
99 `-0.003221`) and no setting was found that wins on all five seeds.  The
feature therefore stays **opt-in** (`teacher_adapt_steps = 0` by default) and
no default win is claimed.  The adaptation acceptance criterion (privileged
oracle NLL on the adaptation batch) is only a proxy for held-out BPC: a
strictly better oracle-NLL teacher can still produce a worse distillation
target for the student, which is the measured failure mode above.

## Target compatibility and empty-step no-op (Phase 21 Lane 21)

The Lane 16 five-seed sweep splits every `bpc_gain` into `drift_gain` and
`distill_gain`, and that split identifies two different student-side losses:

- **Seeds 44 and 99 lose to non-distillation drift.**  Their distillation is
  already positive (`+0.01871755973` and `+0.02158080449`), but the matched
  zero-kept control moves the student away from its CE optimum
  (`drift_gain = -0.01878850623` and `-0.02211948197`).  The cause is the
  `lambda_conf` interior-ball regularizer that `wubu_seq_distill_target_grad`
  applies on every position of every accepted trajectory, including steps in
  which the teacher quality gate kept *zero* positions and the KL target is
  the student's own distribution.  The student therefore moves even when
  there is no teacher signal at all.
- **Seed 7 and the adapted seed-42 regression lose in the distillation
  component.**  The per-position gate checks only the oracle-byte NLL
  (`teacher_nll + margin < student_nll`); it does not check that the
  full-vocabulary KL gradient `(q - p)` is compatible with the oracle-byte CE
  gradient `(q - e_y)`.  A teacher that wins on the oracle byte can still push
  the rest of the student distribution in a direction that raises the
  student's oracle-byte cross-entropy.

Research hop (live Keenable searches):

- **BOPD — Bootstrapped On-Policy Distillation** (arXiv:2611.13680,
  <https://arxiv.org/abs/2611.13680>): continued OPSD degrades as the evolving
  reference-free student and the privileged teacher mismatch; privileged
  supervision must be transferred without reference conditioning.
- **More Informed Teachers, Less Reliable Supervision** (arXiv:2611.36826,
  <https://arxiv.org/html/2611.36826>): a more informed teacher can select
  correct answers more often yet assign incompatible credit to answer tokens;
  compatibility-aware token selection is the relevant fix.
- **Rethinking On-Policy Self-Distillation for Thinking Models**
  (arXiv:2607.05184, <https://arxiv.org/pdf/2607.05184>): privileged context
  can reshape learning at forking positions and reverse on-policy gains even
  when the teacher is better informed.

These results motivate a fail-closed student-side change:

- `teacher_gate_compatibility` (`--teacher-gate-compatibility 0|1`, default
  `0`): in addition to the existing oracle-NLL gate, require the KL step to
  satisfy `(q - e_y) · (q - p) > 0`, where `q` and `p` are the temperature-scaled
  student and teacher distributions.  When this is false the position keeps
  the student's own row (zero KL pull).  The helper is
  `wubu_wizard_self_teacher_target_compatible()`; non-finite inputs fail
  closed.
- `distill_empty_step_noop` (`--distill-empty-step-noop 0|1`, default `0`):
  trajectories with no kept target position contribute no gradient, and a step
  that kept zero teacher target positions performs no student optimizer update
  (reported as `distill_steps_skipped_empty`).  The matched zero-kept control
  is then a true no-op (`drift_gain == 0`) rather than a confinement-gradient
  drift.

Both flags default to `0`, so `teacher_adapt_steps = 0` still reproduces the
Lane 16 numbers bit-for-bit (verified on seed 42: consensus
`+0.003032532262`, adapted `+0.001360536827`).

### Measured before/after (tiny preset, 40 steps, adapted arm)

Before = `aa77689` with `--teacher-adapt-steps 2 --teacher-adapt-lr 0.0003
--teacher-adapt-kl-weight 1.0` (reproduced exactly).  After = the same recipe
plus `--teacher-gate-compatibility 1 --distill-empty-step-noop 1`.  Identical
geometry, warmup, held-out window and seeds.

| seed | arm | baseline_bpc | control_bpc | student_bpc | bpc_gain | drift_gain | distill_gain | kept / positions | passed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | before | `1.133487876` | `1.13112895` | `1.132127339` | `+0.001360536827` | `+0.002358925555` | `-0.0009983887284` | `50 / 270` | true |
| 42 | after | `1.133487876` | `1.133487876` | `1.126467615` | `+0.0070202611` | `0` | `+0.0070202611` | `43 / 272` | true |
| 43 | before | `1.051631547` | `1.049793868` | `1.04543432` | `+0.00619722746` | `+0.001837679219` | `+0.004359548241` | `23 / 294` | true |
| 43 | after | `1.051631547` | `1.051631547` | `1.051318094` | `+0.0003134528` | `0` | `+0.0003134528` | `26 / 291` | true |
| 44 | before | `0.9416795609` | `0.9604680671` | `0.9417505074` | `-7.094650589e-05` | `-0.01878850623` | `+0.01871755973` | `68 / 256` | false |
| 44 | after | `0.9416795609` | `0.9416795609` | `0.937101455` | `+0.0045781060` | `0` | `+0.0045781060` | `40 / 235` | true |
| 7 | before | `0.9452495576` | `0.9446979478` | `0.9470028331` | `-0.001753275515` | `+0.0005516098532` | `-0.002304885368` | `11 / 173` | false |
| 7 | after | `0.9452495576` | `0.9452495576` | `0.946079966` | `-0.0008304083` | `0` | `-0.0008304083` | `19 / 178` | false |
| 99 | before | `1.062549122` | `1.084668604` | `1.0630878` | `-0.0005386774801` | `-0.02211948197` | `+0.02158080449` | `55 / 253` | false |
| 99 | after | `1.062549122` | `1.062549122` | `1.060371823` | `+0.0021772998` | `0` | `+0.0021772998` | `43 / 219` | true |

`bpc_gain == drift_gain + distill_gain` holds for every row.  The two new flags
improve all five seeds relative to the Lane 16 adapted arm, fix the adapted seed-42
regression, and turn seeds 44 and 99 from losses into wins (`+0.0045781060`
and `+0.0021772998`).

Consensus arm (`--teacher-adapt-steps 0`) with the same two flags, for
completeness: 42 `-0.0004110116`, 43 `-0.0009775971`, 44 `+0.0028635104`,
7 `+0.0004620622`, 99 `-0.0001050448` (44 and 7 pass; 42, 43 and 99 fail).
The default path stays at `teacher_adapt_steps = 0` and the flags stay off, so
the Lane 16 default numbers are unchanged.

**CONFIRMED_WEAKNESS (Phase 21 Lane 21):** seed 7 remains below its matched
baseline in the adapted arm even after the compatibility gate and the
empty-step no-op (`bpc_gain = -0.0008304083`, `distill_gain = -0.0008304083`,
self-teacher gate failed).  On seed 7 the privileged teacher's on-policy
oracle NLL is only marginally better in aggregate
(`student_oracle_nll = 1.549338`, `teacher_oracle_nll = 1.545634` over the
sweep) and the selected targets still do not transfer to held-out BPC, so the
remaining loss is a teacher-quality limit, not an optimizer-drift artifact.
The fix is **not** claimed to close all five seeds; a five-seed universal win is
still not established.

## Hard oracle targets for gated positions (Lane 97)

The Lane 21 diagnosis left seed 7 as the only remaining loss: the
compatibility gate checked that the privileged teacher's KL step agreed with
the oracle-byte CE gradient, but the distilled row was still a copy of the
privileged teacher's full-vocabulary distribution.  For this tiny byte model
that distribution is off the student's local predictive support (the model
never learns the out-of-distribution `[marker][feedback][prompt]` channel),
so a position can pass every gate and still move held-out BPC the wrong way.
On seed 7 the L21 recipe kept `19 / 178` positions and regressed
`bpc_gain = -0.0008304083`.

Live Keenable research:

- **Beyond Absolute Imitation: Anchored Residual Guidance for Privileged
  On-Policy Distillation** (arXiv:2606.10385,
  <https://arxiv.org/html/2606.10385>): a privileged on-policy teacher's
  full-view distribution can lie outside the student's causal predictive
  support; monolithic imitation of that distribution induces privileged
  leakage and late-stage drift.  The paper separates the locally reachable
  anchor from the destination-directed oracle signal and includes hard
  next-token labels among the valid distillation target forms.
- **What Should a Self-Teacher See? Privileged Context Design for On-Policy
  Self-Distillation** (arXiv:2609.25623, <https://arxiv.org/abs/2609.25623>):
  more privileged context is not always a better teacher; answer-only
  conditioning remains competitive with a full reference path.

Mechanism in this repo:

- `teacher_target_oracle` (`--teacher-target-oracle 0|1`, default `0`): a
  position that already passed the consensus, teacher-quality and
  target-compatibility gates is distilled against a hard one-hot target on
  the oracle byte (`wubu_wizard_self_teacher_oracle_target_row`) instead of
  copying the privileged teacher's full-vocabulary row.  The logit peak is
  `oracle_target_gap * temperature`, where `oracle_target_gap`
  (`--oracle-target-gap F`, default `40`) is the configurable oracle-vs-zero
  gap at temperature `1`; no logit gap is hardcoded.  The helper fails closed
  (returns `false`, aborting the run) when the configured peak is non-finite
  or underflows to a zero `float`, so a tiny `--temperature` cannot silently
  produce an all-zero (uniform) target.  The gates themselves are not changed
  and not weakened: the consensus gate, `teacher_nll + margin < student_nll`,
  and the `(q - e_y) · (q - p) > 0` compatibility gate all still run per
  position, and a run that keeps zero positions still fails closed.
- The default (`0`) reproduces the Lane 21 path bit-for-bit; the flag is
  opt-in, like the other Lane 16/21 controls.

### Measured before/after (tiny preset, 40 steps, adapted arm)

Before = the Lane 21 recipe (`--teacher-adapt-steps 2 --teacher-adapt-lr
0.0003 --teacher-adapt-kl-weight 1.0 --teacher-gate-compatibility 1
--distill-empty-step-noop 1`, reproduced exactly).  After = the same recipe
plus `--teacher-target-oracle 1`.  Identical geometry, warmup, held-out
window and seeds; no gate threshold was changed.

| seed | arm | baseline_bpc | student_bpc | bpc_gain | kept / positions |
| --- | --- | --- | --- | --- | --- |
| 42 | before | `1.1334878760` | `1.1264676150` | `+0.0070202611` | `43 / 272` |
| 42 | oracle | `1.1334878760` | `1.1279118360` | `+0.0055760397` | `44 / 248` |
| 43 | before | `1.0516315470` | `1.0513180940` | `+0.0003134528` | `26 / 291` |
| 43 | oracle | `1.0516315470` | `1.0503835900` | `+0.0012479568` | `34 / 297` |
| 44 | before | `0.9416795609` | `0.9371014548` | `+0.0045781060` | `40 / 235` |
| 44 | oracle | `0.9416795609` | `0.9350581331` | `+0.0066214277` | `40 / 259` |
| 7 | before | `0.9452495576` | `0.9460799659` | `-0.0008304083` | `19 / 178` |
| 7 | oracle | `4.2931282186` | `4.2917093630` | `+0.0014188556` | `85 / 181` |
| 99 | before | `1.0625491220` | `1.0603718230` | `+0.0021772998` | `43 / 219` |
| 99 | oracle | `1.0625491220` | `1.0594772580` | `+0.0030718643` | `35 / 234` |

All five seeds now pass `min_bpc_gain = 0`; four of five improve over the
Lane 21 arm.  Seed 42 remains a win but is smaller (`+0.0070202611` →
`+0.0055760397`).  The seed-7 loss is **not** fixed by loosening a gate:
the gate thresholds and every per-position filter are unchanged, and seed 7
keeps fewer positions (`12 / 196`) because the student rollouts diverge once
the first hard target is applied.

**All-on re-baseline (2027-01-02).**  With the all-on default design set the
tiny preset warmup reaches `4.2931282186` BPC after 60 steps (pre-all-on:
`0.9452495576`), so the 3-rollout consensus gate rejects every question
(`0 / 52` questions pass, thresholds unchanged).  The matched seed-7
hard-oracle regression fixture therefore runs with `--consensus-samples 0`
(consensus coverage stays in tests `[10]` consensus gate and `[11]`
consensus-gated full run, which still fail closed on zero consensus).  The
re-measured seed-7 row is the one in the table above: baseline
`4.2931282186`, student `4.2917093630`, gain `+0.0014188556`, kept
`85 / 181` — the hard-oracle target is still a positive matched win with no
gate threshold changed.  The other four oracle rows in the table are the
pre-all-on Lane 97 measurement and are kept for the historical record; the
pre-all-on seed-7 oracle row was baseline `0.9452495576`, student
`0.9431822145`, gain `+0.0020673432`, kept `12 / 196`.

Performance / efficiency at matched tokens, params and seed (tiny preset,
`d_model=64`, 2 layers, 8 heads, `d_ff=128`, `ctx=64`, vocab 256; the same
matched five-seed sweep, one before and one oracle run per seed):

| metric | before (Lane 21) | oracle (Lane 97) |
| --- | --- | --- |
| params | `107842` | `107842` |
| resident bytes (median max RSS, 5 seeds) | `19600 KiB` | `19652 KiB` |
| disk footprint | checkpoint `437144` bytes + report `~2.43 KiB` | checkpoint `437144` bytes + report `~2.43 KiB` |
| wall time (median of 5 seeds, shared host) | `77.56 s` | `59.49 s` |
| CPU time user+sys (median of 5 seeds) | `31.57 s` | `31.85 s` |
| latency per model token (approx. 111k tokens) | `0.28 ms` CPU | `0.29 ms` CPU |
| energy proxy | `0.28 CPU-ms/token` (no RAPL; joules unavailable) | `0.29 CPU-ms/token` (no RAPL; joules unavailable) |

The change adds no parameters and no extra buffers; it replaces a
`teacher_row` copy with a `memset` plus one store, so the matched pairs use the
same params, tokens, geometry, seeds and held-out window.  Across the five
matched pairs the mean CPU time is `31.56 s` before vs `31.48 s` oracle,
mean max RSS `19596.8 KiB` vs `19599.2 KiB`, and mean `bpc_gain` rises from
`+0.002652` to `+0.003717` (seed 7: `-0.000830` → `+0.002067`).  Wall time was
measured on a shared host (load average ~16) and is reported for completeness
only; the Pareto win is in held-out BPC at matched params, resident bytes,
disk footprint, CPU time per token and seed.  This is a CPU-only tiny-preset
synthetic fixture, so per-domain BPC does not exist beyond the single
synthetic held-out stream; no large-scale model-quality claim is made.

## Known weaknesses (unchanged)

- D10/D11/D12 and long-context NIAH `2/4 = 50%`, one-sided `p = 0.2617` remain
  `CONFIRMED_WEAKNESS`.
- The "held-out" validation corpus is still same-generator synthetic text.
- The privileged feedback is an oracle continuation from a random synthetic
  corpus; the gate only extracts the subset of positions where the tiny
  CE-warmed channel is already better than the student, so the seed-42 gain is
  small and seeds 43/44 remain losses. This is not a general self-teacher win
  and not a claim that the privileged channel has been fully learned.

## Phase 20 Lane 10 red-team audit

- Re-ran the published command with the tiny preset geometry and reproduced
  every ungated number byte-for-byte (initial `8.187802776`, baseline
  `1.133487876`, student `1.145275215`, `75/160/85` rollouts,
  `feedback_leak_count = 0`, `outcome_weight_mean = 1.000723937`).
- Re-running the same command at the geometry that was previously printed
  (`d_model=32, heads=4, d_ff=64, ctx=16`) exposed a false-positive leak: the
  run aborted at step 10 with `feedback_leak_count = 1` because the student
  sampled the marker byte `0x1F` as an ordinary token while the leak guard
  scanned the whole student sequence (prompt + sampled trajectory). The guard
  now scans only the externally supplied prompt (`src/wubu_wizard_distill.c`);
  a marker that really sits in the prompt still fails closed.
- The prompt leak guard now runs before trajectory sampling, so a corpus whose
  prompt bytes carry the privileged marker fails closed at the first step
  instead of only when a sampled trajectory happens to be accepted
  (`tests/test_wizard_self_teacher.c` `[7]`).
- New regression tests in `tests/test_wizard_self_teacher.c`: `[6]` runs the
  `32/4/64/16` geometry for 12 steps and requires `feedback_leak_count == 0`,
  `feedback_isolated == true` and `steps_run == distill_steps`; `[7]` feeds a
  marker-tainted training corpus and requires the run to abort with
  `feedback_leak_count > 0` and `feedback_isolated == false`.
- The geometry line in this document is corrected to the tiny preset used for
  the measured run.
