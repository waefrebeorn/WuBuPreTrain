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
   learning rate and a ball-interior guard on every Adam commit.
5. **Rollback path** — the pre-merge weights are snapshotted bit-exactly; if
   held-out BPC regresses past `rollback_bpc_tol`, the snapshot is restored and
   verified to differ by `0` bytes.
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
| `bn2_max` | `0.80` | Interior ball guard on every step. |
| `max_sniff_regress_pp` | `0.50` | D10/D11/D12 base-skill regression cap. |
| rollback | `0` bytes | Rollback must restore weights bit-exactly. |
| `nan_inf_count` | `0` | Any NaN/Inf observation aborts the run. |

Failing any gate makes `wubu_wizard_distill_run` return non-zero and
`test_wizard_distill --gate` exit with status 1; there are no warnings.

## Fixtures (unit mode + gate mode)

`tests/test_wizard_distill.c` covers:

- BF16/F16 decode round-trip through `wubu_shard_write` / read.
- Wrong-shape shard rejection.
- Missing shard-file rejection.
- NaN teacher-logit rejection.
- A poisoned-shard rollback fixture (bit-exact restoration).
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
variables and the `gate_aj_*` regression configuration keys.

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
- Gate AJ has not yet received an independent red-team audit.
