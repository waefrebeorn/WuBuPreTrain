# Wizard Teacher-Shard Distillation (Merge-Once-Then-Distill)

Phase 7 Lane 5 (Gate `AJ`) implements a teacher-shard distillation pipeline in
pure C11 on top of the existing primitives:

- `include/wubu_wizard_distill.h` / `src/wubu_wizard_distill.c` — the library:
  merge-once geodesic grafting, on-policy logit distillation, the blended
  objective, hard numeric gates, and a bit-exact rollback path.
- `tests/test_wizard_distill.c` — the regression suite and Gate `AJ` report
  generator (`--gate`).
- `scripts/wubu_wizard_distill_gate.py` — validates the Gate `AJ` JSON report
  (`--report`) and remains the Gate `X` driver (`--bin`).
- `Makefile` target `eval-wizard-distill` — runs the full Gate `AJ` check.

**Timeless + config-driven.** No version suffix appears in any filename,
binary, struct, function or macro. Every shape, rank, seed, curvature,
temperature, blend weight, schedule and threshold is supplied through
`WuBuWizardDistillConfig`; nothing is hardcoded.

## Reuse, Not Re-Implementation

The module builds directly on existing primitives:

- `wubu_wizard_shard` — safetensors header/slice reader, BF16/F16 decode, and
  the deterministic spectral projector into the Poincaré ball
  (`wubu_plato_absorb_mother_seed_slice`).
- `wubu_plato_absorb` — geodesic distance, `exp0`/`log0`, clamping, and
  progressive geodesic grafting (`wubu_absorb_graft_step`).
- `wubu_flex_train` / `wubu_rlvr` — deterministic softmax, RNG, and GRPO
  group-normalised advantages.
- `wubu_model_distill_attach` / `wubu_seq_distill_grad` — the attached-teacher
  logit KL primitive.

## The Recipe

1. **Deterministic corpus & teacher** — load the caller's corpus via
   `train_path` / `val_path`, or use the built-in deterministic synthesis
   seeded by `seed`. A reference teacher is trained on the same corpus for
   `teacher_steps`.
2. **Merge once** — each of the `n_donors` teacher shards is decoded,
   spectrally projected into the shared Poincaré ball, and geodesic-grafted
   into the student embedding table. Donors are averaged into a shared
   geometry target for the distillation term.
3. **On-policy distillation** — the student generates samples under
   `sample_temperature`; teacher/student logits are compared with
   `wubu_seq_distill_grad` and weighted by GRPO group advantages
   (`adv_scale`, `advantage_eps`).
4. **Blended objective** — the geodesic weight-space term (`geo_weight`) and
   the logit KL term (`kl_weight`) are combined per step, with warmup+cosine
   learning rate and a ball-interior guard on every Adam commit. When the
   all-design ball-VAE + geodesic readout pushes the shared token table to the
   `bn2_max` boundary, the guard projects the offending embedding rows back
   inside the interior ball and keeps the rest of the update instead of
   discarding the whole step (which used to freeze the run and leak the
   rejected candidate norm into `max_bn2`).
5. **Rollback paths** — two independent bit-exact snapshots protect the best
   measured state. The pre-merge weights are snapshotted before donor
   grafting; if held-out BPC regresses past `rollback_bpc_tol`, the snapshot
   is restored and verified to differ by `0` bytes (`rollback_triggered`,
   `rollback_restored`, `rollback_bytes_differ`). The post-merge weights are
   snapshotted immediately after that decision and immediately before
   on-policy distillation; if the final held-out `student_bpc` regresses past
   `merge_bpc + distill_rollback_bpc_tol`, the post-merge snapshot is restored
   bit-exactly and every weight-dependent metric is re-evaluated
   (`distill_rollback_triggered`, `distill_rollback_restored`,
   `distill_rollback_bytes_differ`, `distill_bpc_delta`). A gate-failing run
   never writes `--save`.
6. **Held-out evaluation** — held-out BPC (base/merge/student/teacher), BPC
   gain and gap, teacher/student top-1 agreement over `eval_tokens`, and
   continuation byte accuracy over `probe_count` probes.

## Hard Numeric Gates (fail loudly)

| Gate | Default | Meaning |
| --- | --- | --- |
| `min_bpc_gain` | `0.01` | `base_bpc - student_bpc >=` this. |
| `max_bpc_gap` | `0.25` | `student_bpc - teacher_bpc <=` this. |
| `min_teacher_agreement` | `0.50` | Top-1 agreement on held-out tokens. |
| `min_cont_accuracy` | `0.55` | Continuation byte accuracy. |
| `max_merge_bpc_delta` | `0.02` | Held-out BPC delta after absorbing donors. |
| `distill_rollback_bpc_tol` | `rollback_bpc_tol` | Post-merge distillation regression bound (finite, non-negative). |
| `bn2_max` | `0.80` | Interior ball guard on every step. |
| `max_sniff_regress_pp` | `0.50` | D10/D11/D12 base-skill regression cap. |
| rollback | `0` bytes | Both rollback paths must restore weights bit-exactly. |
| `nan_inf_count` | `0` | Any NaN/Inf observation aborts the run. |

`distill_rollback_bpc_tol` defaults to the existing `rollback_bpc_tol`
behaviour; `--wizard-distill-rollback-tol F` overrides it from the CLI. NaN,
infinite or negative values are rejected before any work starts.

Report fields added for post-merge protection:

- `distill_rollback_triggered` — true when distillation regressed past
  `merge_bpc + distill_rollback_bpc_tol`.
- `distill_rollback_restored` — true when the post-merge snapshot was
  restored bit-exactly (`distill_rollback_bytes_differ == 0`).
- `distill_rollback_bytes_differ` — byte differences between the restored
  student and the post-merge snapshot (`0` proves bit-exact).
- `distill_bpc_delta` — `student_bpc - merge_bpc` after any restoration.

Failing any gate makes `wubu_wizard_distill_run` return non-zero and
`test_wizard_distill --gate` exit with status 1; there are no warnings.

## Fixtures (unit mode + gate mode)

`tests/test_wizard_distill.c` covers:

- BF16/F16 decode round-trip through `wubu_shard_write` / read.
- Wrong-shape shard rejection.
- Missing shard-file rejection.
- NaN teacher-logit rejection.
- A poisoned-shard rollback fixture (bit-exact restoration).
- A planted warm-start distillation regression (untrained teacher, zero
  tolerance) that triggers the post-merge rollback, restores bit-exactly
  (`distill_rollback_bytes_differ == 0`), and reports
  `distill_pre_rollback_bpc > merge_bpc` (the distillation really regressed
  before the restore) with `rollback_triggered == false` and `geo_loss > 0`
  (the geodesic absorption term was active). The same fixture runs in
  `--gate` mode.
- An improving run that does not trigger the distillation rollback.
- Invalid NaN and negative `distill_rollback_bpc_tol` rejection.
- A gate-failing run that neither creates nor overwrites the `--save` target.
- A held-out teacher/student agreement check and the full numeric gate pass.

## Gate AJ

`Makefile` target `eval-wizard-distill` (and regression Gate `AJ`) runs:

```sh
./test_wizard_distill --gate \
  --donors 2 --eval-tokens 500000 --steps 600 --teacher-steps 120 \
  --min-bpc-gain 0.01 --max-bpc-gap 0.25 \
  --min-teacher-agreement 0.50 --min-cont-accuracy 0.55 \
  --max-merge-bpc-delta 0.02 --bn2-max 0.80 --max-sniff-regress-pp 0.50 \
  --seed 42 --json-out obj/gate/wizard_distill_gate.json

python3 scripts/wubu_wizard_distill_gate.py \
  --report obj/gate/wizard_distill_gate.json --donors 2 --eval-tokens 500000 \
  --min-bpc-gain 0.01 --max-bpc-gap 0.25 \
  --min-teacher-agreement 0.50 --min-cont-accuracy 0.55 \
  --max-merge-bpc-delta 0.02 --bn2-max 0.80 --max-sniff-regress-pp 0.50
```

The validator rejects non-finite JSON constants, missing or non-finite
metrics, inconsistent cross-field metrics, threshold violations, failed
fixtures, and non-bit-exact rollback reports.

All thresholds are overridable through the `WUBU_WIZARD_DISTILL_*` Makefile
variables and the `gate_aj_*` regression configuration keys. The validator also
runs a planted-regression self-test:

```sh
python3 scripts/wubu_wizard_distill_gate.py --self-test
```

It rejects a synthetic old-style report where distillation moved `student_bpc`
from `2.0109` to `4.4133` without a rollback, and accepts the restored report
where `student_bpc == merge_bpc`.

### Curvature-gradient fix that restored Gate AJ (2026-12-31)

With all designs on, `product_head_split` gives heads `0..K-1` a fixed
`c_h = 1e-9`. The attention backward still accumulated those heads' `d_c_h`
into the learnable layer curvature, where a `1 / (2 c_h)` term multiplied the
curvature gradient by ~1e9 (measured: analytic gradient 4.5e9 vs finite
difference -0.005 on `alpha_c`). Global gradient clipping then scaled every
other gradient to ~1e-11 and training stalled. Commit `61c60cc` zeroes those
fixed-curvature split heads' `d_c_h` before alpha propagation (they have no
curvature parameter). Before the fix Gate AJ was `status=-1`,
`agreement=0.1595`, `cont=0.1875`; with the fix it reported `status=0`,
`agreement=1.0000`, `bpc_gain=3.6976`, `bpc_gap=0.0023`, `cont=1.0000`.
Later all-on changes (2027-01-01) made the teacher learn faster than the
student: at the synced tip Gate AJ briefly measured `agreement=0.4529`,
`cont=0.5156` (student 4.25 BPC vs teacher 4.12 after 600 distill steps).
After the all-on forward/backward fixes landed (2027-01-02) Gate AJ is green
again with every design on: `status=0`, `agreement=1.0000`, `cont=1.0000`,
`bpc_gain=3.7931`, `bpc_gap=-0.0042` (student 4.2736 vs teacher 4.2778),
`merge_bpc_delta=-0.0004`, `max_bn2=0.4019`, sniff regression `0.0000` pp
(measured at `41d8877a`).

The planted warm-start rollback fixture also exercises the geodesic
absorption path (`geo_weight` default on): it distils on a constant-byte
poisoned corpus so the update really regresses. It asserts the merge did not
roll back (`rollback_triggered=0`, so the geodesic target stays live) and
`geo_loss > 0`; that the pre-rollback held-out BPC is worse than `merge_bpc`
(reported as `metrics.distill_pre_rollback_bpc`); and that the post-merge
snapshot is then restored bit-exactly (`distill_rollback_triggered=1`,
`distill_rollback_restored=1`, `distill_rollback_bytes_differ=0`). The fixture
runs in both unit mode and `--gate` mode; gate JSON exposes
`fixtures.planted_rollback_triggered/restored/bytes_differ`,
`planted_geo_absorption_exercised` and `planted_pre_rollback_regressed`, and
`scripts/wubu_wizard_distill_gate.py` requires all of them.

`--ball-vae-weight` is now wired into the `--wizard-distill` path:
`WuBuWizardDistillConfig` carries `has_ball_vae_weight` / `ball_vae_weight`,
`wubu_wizard_distill_config_to_model` applies the override (rejecting
negative/non-finite values), and `wubu_fast --wizard-distill` forwards the
parsed global flag (previously it was silently ignored on that subcommand).
The `test_ball_vae_override` unit test asserts the override reaches
`WuBuConfig`.

Open interaction (2027-01-02, still open): the ball-VAE merge (`e448d073`)
makes the default all-on full-recipe fixture abort at the interior-ball
guard: the trained teacher's reported `max_bn2 = 0.8134` exceeds the
`bn2_max = 0.80` default. With the now-wired `--ball-vae-weight 0` the gate
is green again at this commit: `status=0 passed=true agreement=1.0000
bpc_gain=3.7931 bpc_gap=-0.0042 cont=1.0000 merge_delta=-0.0004
max_bn2=0.4019 sniff_regress_pp=0.0000 donors=2 eval_tokens=500000`. The
ball-VAE latent is bounded by the Poincare ball (`c||z||^2 < 1`), so the
`bn2_max` guard and the all-on ball-VAE design need to be reconciled (no gate
was loosened here). At this commit `./test_wizard_distill` is `39 passed,
6 failed`: the six failures are the all-on full-recipe fixture aborting at
that same guard, not the rollback path.

## Measured warm-start regression (before / after)

Tiny `d_model=64` checkpoint trained 40 steps on a 67,600-byte corpus,
1 exported donor, `wizard_steps=60`, `wizard_teacher_steps=20`, real
`wubu_fast` on CPU.

Before (`aee0891`, `rollback_bpc_tol` only covered the merge step):

```sh
./wubu_fast --wizard-distill --load warm.wubu \
  --train corpus.txt --val corpus.txt \
  --wizard-export-donors 1 --wizard-export-dir "$WORK" \
  --wizard-steps 60 --wizard-teacher-steps 20 \
  --wizard-report report.json --save out.wubu
```

`base_bpc = 2.0814`, `merge_bpc = 2.0822`, `student_bpc = 4.4728`,
`distill_rollback_triggered = false`, `ok=0`; the student checkpoint was
written even though the gates rejected it.

After (this worktree, same command with the default
`distill_rollback_bpc_tol = 0.02`):

`base_bpc = 2.0814`, `merge_bpc = 2.0822`, `student_bpc = 2.0822`,
`distill_rollback_triggered = true`, `distill_rollback_restored = true`,
`distill_rollback_bytes_differ = 0`, `distill_bpc_delta = 0.0`, `ok=0` (the
teacher is still worse than the warm-started student, so the genuine
`min_bpc_gain`/agreement/continuation gates reject), and `--save` is not
written because the gates failed.

Running the same recipe with `--wizard-distill-rollback-tol 1000` (rollback
effectively disabled) reproduces the raw regression in this worktree:
`merge_bpc = 2.0822 -> student_bpc = 4.4728`, `distill_bpc_delta = +2.3905`.

## Honest caveats

- Gate AJ runs on CPU with deterministic synthetic corpus and teacher-shard
  fixtures; the reported BPC, agreement, and sniff metrics do not come from a
  trained production checkpoint or real teacher downloads.
- The module is compiled into the library, exercised by `test_wizard_distill`,
  and wired into `wubu_fast` via `--wizard-distill`. That switch can
  warm-start the student from `--load <ckpt.wubu>`, read real `--train` /
  `--val` corpus files, use `--wizard-donor` shards or export teacher shards
  with `--wizard-export-donors`, write a JSON report, and apply the same hard
  numeric gates (see [`docs/LIVE_CLI_WIRING.md`](LIVE_CLI_WIRING.md)).
- Warm-start smoke runs on tiny checkpoints show the gates failing loudly when
  the teacher is under-trained; the reported CLI metrics are still from small
  models and short corpora, not production training.
- The distillation rollback protects the *post-merge* student on the held-out
  dataset the run evaluated. It does not protect a held-out dataset that
  neither the merge nor distillation saw, and it cannot recover a student that
  was already worse than its `--load` checkpoint before the merge.
- The self-teacher seed losses and the absorption baseline are separate
  paths (`phase21_l21`, `phase21_l27`) and are not fixed by this rollback.
- An independent red-team audit (2027-01-02) found and this commit fixed:
  gate mode did not run the planted rollback fixture, the fixture's
  `student_bpc == merge_bpc` / `distill_bpc_delta == 0` checks were
  tautological, the geodesic-path claim was unasserted, and
  `--ball-vae-weight` was silently ignored by `--wizard-distill`.
