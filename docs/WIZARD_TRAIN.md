# Wizard-Native Training Loop

Phase 4 Lane 3 implements a wizard-native distillation loop in pure C11:

- `include/wubu_wizard_train.h` / `src/wubu_wizard_train.c` — the library:
  teacher shard synthesis, thunk-free safetensors round-trip probe, Poincaré
  absorption, distillation, BPC evaluation, and hard numeric gates.
- `src/wubu_wizard_main.c` — the `wubu_wizard_train` CLI front-end.
- `tests/test_wizard_train.c` — the regression suite (enforces every numeric
  gate and runs leak-free under ASan/UBSan/LSan).
- `scripts/wubu_wizard_distill_gate.py` — the end-to-end Gate X driver.

**Timeless + config-driven.** No version suffix appears in any filename,
binary, struct, function or macro. Every shape, schedule, optimizer value,
curvature, norm ratio and threshold is supplied through
`WuBuWizardTrainConfig` (config file or CLI flag); there are no baked-in
manifold constants.

## The Loop

1. **Deterministic corpus & teacher** — either load the caller's corpus via
   `--train` / `--val`, or use the built-in deterministic synthesis seeded by
   `--seed`. A tiny synthetic teacher is trained on the same corpus for
   `--teacher-steps`.
2. **Wizard shard load** — the teacher tensor is read through the existing
   `wubu_wizard_shard` safetensors loader (`wubu_shard_load_header`,
   `wubu_shard_find`).
3. **Interior Poincaré absorption** — the shard slice is projected into the
   student's interior Poincaré ball through
   `wubu_plato_absorb_mother_seed_slice` (curvature, clamp ratio, power
   iterations, row window, and seed are all caller supplied).
4. **Hyperbolic distillation** — the student is trained against the teacher
   with `wubu_seq_distill_grad` using a warmup+cosine schedule and backtracking
   AdamW whose commit is rejected if any probe exceeds the ball guard.
5. **Held-out evaluation** — `wubu_eval_bytes` measures the student right
   after init/`--warm-start` loading (the pre-absorption `base_bpc`), the
   absorbed (pre-distillation) student (`absorbed_bpc`), the distilled student
   (`student_bpc`), and a random-init control built from the same seed and
   geometry. Both the absorption delta (`base_bpc - absorbed_bpc`) and the
   retention delta (`absorbed_bpc - student_bpc`) are kept as fail-closed
   baselines for the gates below.
6. **Checkpoint + verification** — `wubu_save` writes the `.wubu` checkpoint;
   it is reloaded with `wubu_load`, re-saved, and compared byte-for-byte. The
   `created_unix` provenance timestamp is preserved across reload and resave,
   so byte-exact verification is deterministic.
7. **Safetensors round-trip** — F32/F16/BF16 tensors are written and read back
   with `wubu_shard_write` / `wubu_shard_read_tensor_full`.

## Hard Numeric Gates (fail loudly)

| Gate | Default | Meaning |
| --- | --- | --- |
| `min_bpc_gain` | `0.05` | Held-out `control_bpc - student_bpc` must be `>=` this. |
| `min_absorb_bpc_gain` | `0.0` | Held-out `base_bpc - absorbed_bpc` must be `>=` this; prevents teacher absorption itself from silently regressing the loaded/warm-started student. A negative value deliberately relaxes it for accepted drift. |
| `min_retention_bpc_gain` | `0.0` | Held-out `absorbed_bpc - student_bpc` must be `>=` this; prevents a warm-started (or absorbed) student from regressing during distillation. |
| `max_bn2` | `0.80` | Reject if `sqrt(c)·‖x‖²` reaches this at any step; guard margin keeps commit below it. |
| `max_kl` | `0.10` | Mean teacher/student alignment KL must not exceed this. |
| `roundtrip_max_err` | `1e-6` | F32 round-trip error must not exceed this; F16/BF16 must be exact. |
| `nan_inf_count` | `0` | Any NaN/Inf observation aborts the run. |
| byte-exact reload | required | Distilled checkpoint must reload byte-identically through `wubu_load`. |

Failing any gate makes `wubu_wizard_train_run` return non-zero and the CLI exit
with status 1; there are no warnings.

## CLI

```sh
# Synthesize a deterministic teacher shard
./wubu_wizard_train --make-teacher teacher.safetensors --teacher-dtype f32 \
    --d-model 32 --layers 2 --heads 4 --d-ff 64 --ctx 16 --teacher-dim 64

# Absorb + distil and emit a JSON report
./wubu_wizard_train --teacher teacher.safetensors \
    --teacher-tensor model.embed_tokens.weight \
    --save student.wubu --report report.json \
    --steps 200 --seed 42 --curvature 0.5 \
    --d-model 32 --layers 2 --heads 4 --d-ff 64 --ctx 16 --teacher-dim 64 \
    --batch 2 --teacher-steps 60 --warmup 10 --lr 0.003 --lr-min 0.001 \
    --min-bpc-gain 0.05 --min-absorb-bpc-gain 0.0 --min-retention-bpc-gain 0.0 \
    --bn2-max 0.80 --max-kl 0.10 --roundtrip-max-err 1e-6
```

All options may also be supplied through `--config key=value` (CLI flags win).
`--min-absorb-bpc-gain F` maps to the config key `min_absorb_bpc_gain` and
`--min-retention-bpc-gain F` maps to `min_retention_bpc_gain`.

## Gate X

`Makefile` target `eval-wizard-train` (and regression Gate `X`) invoke
`scripts/wubu_wizard_distill_gate.py`, which:

1. synthesizes a teacher shard with the binary itself,
2. runs the full absorption + distillation loop,
3. parses `report.json` while rejecting non-finite JSON constants,
4. enforces BPC gain, absorption BPC gain, retention BPC gain, `max_bn2`,
   alignment KL, round-trip, exactness and byte-exact reload,
5. verifies the checkpoint with `scripts/wubu_ckpt_tool.py` when present.

The gate also requires the `base_bpc`, `absorb_bpc_gain`,
`min_absorb_bpc_gain`, `retention_bpc_gain` and `min_retention_bpc_gain`
report fields and rejects any report where
`absorb_bpc_gain != base_bpc - absorbed_bpc`,
`absorb_bpc_gain < min_absorb_bpc_gain`,
`retention_bpc_gain != absorbed_bpc - student_bpc`, or
`retention_bpc_gain < min_retention_bpc_gain`. `python3
scripts/wubu_wizard_distill_gate.py --self-test` proves the validator rejects a
planted absorption regression
(`absorb_bpc_gain = -0.1` while `bpc_gain` and `retention_bpc_gain` pass) and a
planted retention regression
(`retention_bpc_gain = -4.6587` with a passing random-init `bpc_gain`), and
accepts a valid report.

Defaults are configurable via `WUBU_WIZARD_MIN_BPC_GAIN`,
`WUBU_WIZARD_MIN_ABSORB_BPC_GAIN`, `WUBU_WIZARD_MIN_RETENTION_BPC_GAIN`,
`WUBU_WIZARD_STEPS`, `WUBU_WIZARD_BN2_MAX`, `WUBU_WIZARD_MAX_KL`,
`WUBU_WIZARD_ROUNDTRIP_MAX_ERR`, and `WUBU_GATE_SEED`.

## Warm-Start Retention Gate

The original gate compared a distillation run only against a random-init
control, so a warm-started student (`--warm-start`) could be destroyed and the
run still exited 0. The retention gate adds a second, fail-closed comparison
against the measured pre-distillation student:

```
retention_bpc_gain = absorbed_bpc - student_bpc
```

`absorbed_bpc` is measured on the post-absorb / pre-distillation student, for
both warm-started and cold-started runs. The run returns `status = 0` only when
the existing `min_bpc_gain` gate **and**
`retention_bpc_gain >= min_retention_bpc_gain` both pass. The random-init
`bpc_gain` metric and gate are unchanged.

Measured on a tiny-preset checkpoint (`base.wubu` saved from a 20-step run at
the gate geometry, seed 42) using the reproduction command:

```sh
./wubu_wizard_train --teacher teacher.safetensors \
  --warm-start base.wubu --report ws.json \
  --steps 1 --batch 2 --teacher-steps 10 --warmup 1 \
  --lr 0.05 --lr-min 0.05 --seed 42 --max-kl 100
```

| State | `absorbed_bpc` | `student_bpc` | `control_bpc` | `bpc_gain` | `retention_bpc_gain` | Result |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Before (no retention gate) | `5.5871045` | `6.69929109` | `8.24698236` | `1.54769126` | — | exit `0`, `status: 0` |
| After (same command) | `5.5871045` | `6.69929109` | `8.24698236` | `1.54769126` | `-1.11218659` | exit `1`, `status: -1` |

The random-init gate alone still passes (`bpc_gain = 1.5477 >= 0.05`), so only
the retention gate rejects the destroyed model. A gentle warm-start step on the
same checkpoint (`--lr 0.002 --lr-min 0.002`, other flags unchanged) retains and
improves: `absorbed_bpc = 5.5871045 → student_bpc = 5.5418032`,
`retention_bpc_gain = +0.0453012978`, `bpc_gain = 2.70517915`, exit `0`.

Default gate result is unchanged: `make eval-wizard-train` still passes 200
steps with `control_bpc = 8.12571062`, `base_bpc = 8.12571062`,
`absorbed_bpc = 8.08350409`, `student_bpc = 3.3519013`,
`bpc_gain = 4.77380933`, `absorb_bpc_gain = +0.04220653`,
`retention_bpc_gain = 4.7316`, `max_bn2 = 0.5828`, `mean_kl = 0.0384`.

**Caveat:** the retention baseline is the post-absorb, pre-distillation student,
not the original raw base checkpoint before absorption. Absorption-side
regressions are now caught separately by the absorption baseline gate below;
the retention gate exists to stop distillation from destroying what the
loaded/warm-started model had after absorption.

## Absorption Baseline Gate

Teacher absorption runs immediately after init/`--warm-start`, so a hold-out
measured only after absorption could not see knowledge lost on the way in.
Phase 21 Lane 27 records the loaded student's held-out BPC right after
init/warm-start and before `wubu_wizard_train_absorb()`:

```
base_bpc         = held-out BPC of the loaded (or random-init) student
absor_bpc_gain   = base_bpc - absorbed_bpc
```

`absorb_bpc_gain < min_absorb_bpc_gain` (default `0.0`, config/CLI
`--min-absorb-bpc-gain`, JSON `min_absorb_bpc_gain`) fails the run separately
from `min_bpc_gain` and `min_retention_bpc_gain`. NaN/Inf margins are rejected.
A negative threshold deliberately accepts absorption drift for a warm-start;
nothing is hardcoded.

Five-seed measurement using the gate geometry and one seed-42 teacher shard
(`--d-model 32 --layers 2 --heads 4 --d-ff 64 --ctx 16 --teacher-dim 64
--batch 2 --teacher-steps 60 --warmup 10 --lr 0.003 --lr-min 0.001`), per
student seed `S`: train 20 steps and save, then `--warm-start` the saved
checkpoint with `--steps 1` (same teacher and seed):

```sh
./wubu_wizard_train --make-teacher teacher.safetensors --seed 42 \
    --d-model 32 --layers 2 --heads 4 --d-ff 64 --ctx 16 --teacher-dim 64
for S in 42 43 44 7 99; do
  ./wubu_wizard_train --teacher teacher.safetensors --save base_$S.wubu \
      --steps 20 --seed $S --batch 2 --teacher-steps 60 --warmup 10 \
      --lr 0.003 --lr-min 0.001 --d-model 32 --layers 2 --heads 4 \
      --d-ff 64 --ctx 16 --teacher-dim 64
  ./wubu_wizard_train --teacher teacher.safetensors \
      --warm-start base_$S.wubu --steps 1 --seed $S --batch 2 \
      --teacher-steps 60 --warmup 10 --lr 0.003 --lr-min 0.001 \
      --d-model 32 --layers 2 --heads 4 --d-ff 64 --ctx 16 --teacher-dim 64
done
```

| seed | `base_bpc` (pre-absorb) | `absorbed_bpc` (post-absorb) | `absorb_bpc_gain` | Before | After (`min_absorb_bpc_gain = 0.0`) |
| ---: | ---: | ---: | ---: | --- | --- |
| 42 | `5.613963` | `5.626137` | `-0.012174` | exit `0`, `status: 0` | exit `1`, `status: -1` |
| 43 | `5.382477` | `5.391427` | `-0.008950` | exit `0`, `status: 0` | exit `1`, `status: -1` |
| 44 | `5.532330` | `5.540265` | `-0.007935` | exit `0`, `status: 0` | exit `1`, `status: -1` |
| 7 | `5.343375` | `5.347634` | `-0.004259` | exit `0`, `status: 0` | exit `1`, `status: -1` |
| 99 | `5.559392` | `5.570272` | `-0.010880` | exit `0`, `status: 0` | exit `1`, `status: -1` |

In all five runs `bpc_gain` (e.g. seed 42 `2.664525`) and
`retention_bpc_gain` (seed 42 `+0.164952`) still pass, so the absorption gate
is the only gate rejecting the run. The same seed-42 warm-start still passes
when the drift is explicitly accepted
(`--min-absorb-bpc-gain -0.02 --max-kl 100`); a random-init warm-start whose
absorption improves the loaded student passes at the default `0.0`.

**Honest caveat:** `base_bpc` is measured on the same held-out corpus at the
same geometry as `absorbed_bpc` (not a second independent dataset). It detects
score regression across the absorption step under that measurement, not
generalization to unseen data distributions.

The Lane 24 retention gate remains exactly `absorbed_bpc - student_bpc`. The
Lane 16/21 self-teacher paths (`--self-teacher`) and their seed losses are
untouched by this gate (owned by the separate self-teacher lane); those
documented losses in
[`docs/WIZARD_PRIVILEGED_SELF_TEACHER.md`](WIZARD_PRIVILEGED_SELF_TEACHER.md)
remain `CONFIRMED_WEAKNESS`.

## Privileged Self-Teacher (`--self-teacher`)

The same binary also exposes a privileged self-teacher mode
(`./wubu_wizard_train --self-teacher ...`) that keeps improving the policy
without an external teacher: a frozen copy of the current policy scores the
student's rollouts while conditioning on environment feedback that the
student forward pass never sees, the distillation weight is scaled by a
measured outcome advantage, and truncated / reasoning-only trajectories are
rejected and counted. Consensus gating (`--consensus-samples k`,
`--consensus-threshold F`; default `k = 3`, `F = 0.5`) requires the tutor's
`k` privileged rollouts to agree before a question is distilled; questions
without consensus contribute zero KL. `--consensus-samples 0` disables the
gate and reproduces the single-rollout L22 path. See
[`docs/WIZARD_PRIVILEGED_SELF_TEACHER.md`](WIZARD_PRIVILEGED_SELF_TEACHER.md)
for the API, CLI, invariants, and the exact measured before/after held-out BPC
(short run: `1.133487876 → 1.125722322`, gain `+0.00776555372` with the
teacher-quality gate; `feedback_leak_count = 0`; consensus-gated arm
`1.133487876 → 1.130455344`, gain `+0.003032532262`).

Privileged teacher adaptation is opt-in (`--teacher-adapt-steps N`,
`--teacher-adapt-lr F`, `--teacher-adapt-kl-weight F`; default `0` = off).
When enabled, the frozen teacher copy gets `N` AdamW updates per step on the
oracle continuation under the `[marker][feedback][prompt]` view, regularized
toward the frozen student with the proximity KL; a fail-closed acceptance
check restores the snapshot unless the privileged oracle NLL strictly
improves. It uses its own RNG stream and never updates the student.
`--teacher-adapt-steps 0` reproduces the consensus path exactly. The measured
five-seed sweep with `--teacher-adapt-steps 2 --teacher-adapt-lr 0.0003
--teacher-adapt-kl-weight 1.0` is mixed (seed 43 `+0.001402 → +0.006197`,
seed 42 `+0.003033 → +0.001361`) and is recorded as a `CONFIRMED_WEAKNESS` in
[`docs/WIZARD_PRIVILEGED_SELF_TEACHER.md`](WIZARD_PRIVILEGED_SELF_TEACHER.md);
it is not a default win.
