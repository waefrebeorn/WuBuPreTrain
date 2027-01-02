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

The trainer also guards the absorption step itself: after
`wubu_wizard_train_absorb()`, it probes the student on the training corpus
before and after the embedding update and rolls the absorption back (restoring
the pre-absorption embeddings and mother-seed provenance) when the
post-absorption student scores worse. Absorbed rows therefore only land when
they do not regress on the probe (`absorb_bpc_gain >= 0` for the gate run, and
the regressing teacher slice is rejected with `rows_absorbed = 0`). The
five-seed table below is the pre-guard measurement kept for history; that drift
is what the guard now removes.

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

### All-on regression (2027-01-01): ball-flow checkpoint + shared geodesic readout

`wubu_preset()` now enables every design by default (`docs/ALL_DESIGNS_ON.md`),
including the on-manifold ball-flow auxiliary whose parameters
(`flow_w/flow_b/flow_wt`, `D*D + 2*D` floats) were allocated in `wubu_init` but
never collected by `collect_model_tensors` (commit 7fcb0f3). The checkpoint
round-trip therefore dropped them: `wubu_load` reported `72/72` tensors while
the model had 1088 more parameters, the reloaded rows were zero, and Gate X
failed on `byte_exact_reload=false`. Adding the three tensors to the
checkpoint tensor directory fixes the round-trip (`75/75` tensors,
`byte_exact_reload=true`).
(`flow_w`, `flow_b`, `flow_wt`, `D*D + 2*D` floats) were allocated in
`wubu_init` but never collected by `collect_model_tensors` (commit 7fcb0f3).
The checkpoint round-trip therefore dropped them: `wubu_load` reported `72/72`
tensors while the model had 1088 more parameters, the reloaded rows were zero,
and Gate X failed on `byte_exact_reload=false`. Exporting the three tensors
once under their `flow_w/flow_b/flow_wt` names fixes the round-trip
(`75/75` tensors, `byte_exact_reload=true`); older checkpoints that lack them
load via the deterministic zero default (see
`docs/CHECKPOINT_GROWTH_MIGRATION.md`).

The absorption sub-gate is still red on the all-on default:
`absorb_bpc_gain = -0.094635` (was `+0.04220653` before the all-on default).
Cause: `geodesic_decode` is now ON, so the shared token-embedding table **is**
the vocabulary readout (`logits = -d^2/tau`). `wubu_plato_absorb_mother_seed_slice()`
overwrites those readout anchors with a spectral projection of the synthetic
teacher shard. For a random-init student the anchors were calibrated by
`wubu_init` (row scale `0.04`), and any absorbed spread makes the softmax
confidently wrong (`-0.11` BPC at scale 1, `-0.00` only at <= 0.05x scale),
so the fail-closed `absorb_bpc_gain >= 0.0` gate rejects the run. Settings that
recover a non-negative delta (e.g. `--geodesic-decode 0`) switch a design off
and are not adopted (owner order 2026-12-31). This lane keeps the checkpoint
fix and records the absorption interaction as an open
`CONFIRMED_WEAKNESS` for Gate X.

The Lane 24 retention gate remains exactly `absorbed_bpc - student_bpc`. The
Lane 16/21 self-teacher paths (`--self-teacher`) and their seed losses are
untouched by this gate (owned by the separate self-teacher lane); those
documented losses in
[`docs/WIZARD_PRIVILEGED_SELF_TEACHER.md`](WIZARD_PRIVILEGED_SELF_TEACHER.md)
remain `CONFIRMED_WEAKNESS`.

## Training Receipt (Phase 21 Lane 33)

`wubu_wizard_train` now emits a deterministic SHA-256 receipt that binds a
wizard training run to the exact bytes it consumed and produced. The receipt
records the `base_bpc -> absorbed_bpc -> student_bpc` chain added by Lane 27.

### Report fields

`WuBuWizardTrainReport` (and therefore `write_report_json()`) now carries:

| Field | Meaning |
| --- | --- |
| `train_sha256` / `val_sha256` | SHA-256 of the exact `--train` / `--val` bytes read; all-zero when the corpus is synthesized (`train_synthetic` / `val_synthetic` = `true`) |
| `teacher_sha256` | SHA-256 of the `--teacher` safetensors shard file |
| `warm_start_sha256` | SHA-256 of the `--warm-start` checkpoint; all-zero when absent |
| `checkpoint_sha256` | SHA-256 of the `--save` checkpoint bytes actually written |
| `config_sha256` | SHA-256 over the canonical serialization of every resolved numeric config field plus `seed` |
| `trace_head` | lowercase hex verified trace head carried from `--trace-head` (empty when none) |
| `train_synthetic` / `val_synthetic` | `true` when the corpus was synthesized rather than read from a file |

All existing numeric report fields and gate decisions are unchanged; the new
fields are appended to the report JSON and the no-receipt path emits identical
numeric values (measured below).

### Receipt schema

`--receipt PATH` writes one deterministic JSON line (fixed key order, no
timestamps, no locale-dependent formatting):

```json
{"schema":"wubu_wizard_train","status":0,"seed":42,"control_bpc":0,"base_bpc":0,"absorb_bpc_gain":0,"absorbed_bpc":0,"student_bpc":0,"bpc_gain":0,"retention_bpc_gain":0,"train_synthetic":false,"val_synthetic":false,"train_sha256":"...","val_sha256":"...","teacher_sha256":"...","warm_start_sha256":"...","checkpoint_sha256":"...","config_sha256":"...","trace_head":"..."}
```

A receipt is only written for a passing run (`status = 0`).

### CLI flags

| Flag | Config key | Meaning |
| --- | --- | --- |
| `--receipt PATH` | `receipt` | write the deterministic receipt after a passing run |
| `--trace-head HEX` | `trace_head` | verified trace head (64 hex chars, stored lowercase) |
| `--verify-receipt PATH` | — | offline verification mode; never trains |
| `--expect-train-sha256 HEX` | — | pin the expected training corpus digest while verifying |
| `--expect-checkpoint-sha256 HEX` | — | pin the expected checkpoint digest while verifying |

Verification reuses the training flags (`--teacher`, `--train`, `--val`,
`--warm-start`, `--save`, plus the numeric config/CLI fields) so the verifier
can recompute every digest from the files on disk and reconstruct
`config_sha256`.

### Verification contract (fail closed)

`--verify-receipt` recomputes every digest from the files on disk and exits 0
printing `MATCH <receipt>` only when all of the following hold:

- the receipt parses strictly (flat object, exact required keys, no duplicates,
  no trailing comma, unknown keys rejected, every number finite);
- `schema == "wubu_wizard_train"` and `status == 0`;
- `seed` equals the verifying config seed and the synthetic flags match the
  provided `--train` / `--val` paths;
- the chain identities hold (`absorb_bpc_gain = base_bpc - absorbed_bpc`,
  `retention_bpc_gain = absorbed_bpc - student_bpc`,
  `bpc_gain = control_bpc - student_bpc`);
- `train_sha256`, `val_sha256`, `teacher_sha256`, `warm_start_sha256`,
  `checkpoint_sha256` and `config_sha256` equal the digests recomputed from the
  files on disk (including `--save`);
- if `--trace-head` is supplied, it must equal the receipt's `trace_head`;
- if `--expect-train-sha256` / `--expect-checkpoint-sha256` are supplied, they
  must equal the receipt's digests.

Any mismatch, missing file, malformed receipt or non-finite value prints
`RECEIPT MISMATCH` and exits non-zero. Verification never trains.

The merge train fixed one-shot CLI propagation of `--trace-head`: the flag is
now forwarded both to trace ingestion and to the training config, so the report
and receipt carry the pinned head instead of an empty value. Gate X rejects a
report whose `trace_head` disagrees with the requested pin, and its self-test
locks that regression with a planted empty-head fixture.

### Before / after measurement

Reproduction (tiny geometry, seed 42, deterministic known-byte corpora):

```sh
W=/tmp/l33_repro
mkdir -p "$W"
python3 - <<'PY'
data = ("wubu ball curve tangent loop plato key distill student teacher "
        "shard manifold geodesic token batch seed\n" * 12)[:1024]
open("/tmp/l33_repro/train.txt", "w").write(data)
open("/tmp/l33_repro/val.txt", "w").write(data[::-1][:512])
PY
./wubu_wizard_train --make-teacher "$W/teacher.safetensors" --teacher-dtype f32 \
    --seed 42 --d-model 32 --layers 2 --heads 4 --d-ff 64 --ctx 16 --teacher-dim 64
./wubu_wizard_train --teacher "$W/teacher.safetensors" \
    --train "$W/train.txt" --val "$W/val.txt" \
    --save "$W/student.wubu" --report "$W/report.json" \
    --steps 200 --seed 42 --curvature 0.5 \
    --d-model 32 --layers 2 --heads 4 --d-ff 64 --ctx 16 --teacher-dim 64 \
    --batch 2 --teacher-steps 60 --warmup 10 --lr 0.003 --lr-min 0.001 \
    --min-bpc-gain 0.05 --bn2-max 0.80 --max-kl 100 --roundtrip-max-err 1e-6
```

| | Before (`cba4939`) | After |
| --- | --- | --- |
| report digests | none | `train_sha256=54da5865…b2d615`, `val_sha256=8c4664e1…8155017`, `teacher_sha256=4daadd27…5fa9eec`, `checkpoint_sha256=eddade72…13073e`, `config_sha256=c2c86a96…b486b1f` |
| `trace_head` | absent | carried from `--trace-head` (lowercase) |
| `control_bpc` | `8.23117123` | `8.23117123` (unchanged) |
| `base_bpc` | `8.23117123` | `8.23117123` (unchanged) |
| `absorbed_bpc` | `8.15963518` | `8.15963518` (unchanged) |
| `student_bpc` | `4.71760166` | `4.71760166` (unchanged) |
| `bpc_gain` | `3.51356957` | `3.51356957` (unchanged) |
| `absorb_bpc_gain` | `0.0715360454` | `0.0715360454` (unchanged) |
| `retention_bpc_gain` | `3.44203352` | `3.44203352` (unchanged) |
| checkpoint provenance | `created_unix` only | checkpoint bytes hashed into report + receipt |

The digests were cross-checked with Python `hashlib.sha256` over the same
files (`train.txt`, `val.txt`, `teacher.safetensors`, `student.wubu`). The
checkpoint digest is specific to the saved artifact (the checkpoint still
records `created_unix`), so a re-run produces a different `checkpoint_sha256`;
the receipt binds the exact bytes of the checkpoint that was written.

Add `--receipt "$W/receipt.json" --trace-head <64-hex>` to the train command and
verify offline:

```sh
TRACE_HEAD=8493d501c96f69ddaed48681c499fb59ae5f4ef071d21e9853d70d391d223f02
./wubu_wizard_train ... --receipt "$W/receipt.json" --trace-head "$TRACE_HEAD"
./wubu_wizard_train --verify-receipt "$W/receipt.json" \
    --teacher "$W/teacher.safetensors" --train "$W/train.txt" \
    --val "$W/val.txt" --save "$W/student.wubu" \
    --trace-head "$TRACE_HEAD" ...same numeric flags...
# MATCH /tmp/l33_repro/receipt.json   (exit 0)
```

Planted mismatches (each exits 1 with `RECEIPT MISMATCH`):

| Planted change | Result |
| --- | --- |
| flip one byte of `train.txt` | exit 1, `RECEIPT MISMATCH` |
| flip one byte of `student.wubu` | exit 1, `RECEIPT MISMATCH` |
| verify with a different `--trace-head` | exit 1, `RECEIPT MISMATCH` |
| verify with wrong `--expect-train-sha256` | exit 1, `RECEIPT MISMATCH` |
| flip one byte of `teacher.safetensors` | exit 1, `RECEIPT MISMATCH` (test suite) |

The default gate (`make eval-wizard-train`) still reports the unchanged
numbers (`control_bpc = 8.1257`, `student_bpc = 3.3519`, `bpc_gain = 4.7738`,
`max_bn2 = 0.5828`, `mean_kl = 0.0384`) and now prints
`receipt=MATCH checkpoint_sha256=…` after the binary verifies the receipt it
wrote and rejects a planted tampered checkpoint.

**Honest caveat:** this is a deterministic SHA-256 manifest over the input
bytes, resolved config, verified trace head and output checkpoint. It is not a
cryptographic training proof and it does not prove that the optimizer actually
followed the declared config. D10/D11/D12 and the long-context NIAH result
(`2/4 = 50%`, one-sided `p = 0.2617`) remain `CONFIRMED_WEAKNESS`; this
provenance change makes no model-quality claim.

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

## Warm-start retention regression test after guarded absorption (2027-01-01)

After combining the absorption guard with main `92fd11c`, the previous negative warm-start test at learning rate 0.05 improved retention instead of regressing (`test_wizard_train`: 182 passed, 4 failed). The negative test now uses a learning rate of 0.5 to force a regression. All rejection assertions, retention thresholds, and production training defaults are unchanged. With this stronger negative case, `test_wizard_train` passed 186 checks with 0 failures.

On main `41963808`, learning rate 0.5 also no longer caused the negative warm-start case to regress. The test now tries increasing learning rates (0.05, then 0.5 through 1.0 in steps of 0.05, then 2, 5, and 10) until retention regresses while the legacy random-init gate still passes, then applies the same rejection assertions. If no trial regresses, the test fails. Production training defaults and thresholds are unchanged.

## Gate X re-verification after the audit X failure (2027-01-02)

The audit reported Gate X failing with `bpc_gain=0.000000 ... byte_exact_reload=false` (every numeric field zero, i.e. the run aborted before any metric was measured). Re-running the gate on current main passes the self-test and the strict run:

```
python3 scripts/wubu_wizard_distill_gate.py --self-test
python3 scripts/wubu_wizard_distill_gate.py --bin ./wubu_wizard_train \
  --steps 200 --min-bpc-gain 0.05 --bn2-max 0.80 --max-kl 0.10 \
  --roundtrip-max-err 1e-6 --curvature 0.5 --seed 42 --work-dir /tmp/xgate
```

Report on current main `22e5b0f0` after rebuilding the served `wubu_wizard_train`: `control_bpc=8.1445 base_bpc=8.1445 absorbed_bpc=8.1443 student_bpc=6.2748 gain=1.8697 absorb_gain=0.0002 retention_gain=1.8695 max_bn2=0.1600 mean_kl=0.0552 roundtrip_err=0.00e+00 byte_exact_reload=true`. Earlier runs on `fcfcf9e0` (4.4762 student BPC, gain 3.6544) and `41d8877a` (4.4701 student BPC, gain 3.7158) also passed; the student BPC varies with folds landing on main while every gate margin stays above zero.

Root cause of the audit failure: the binary in the audit worktree was a stale build. That worktree reports the same failure when its prebuilt `wubu_wizard_train` is run directly, while a fresh rebuild of that same source revision (and of current main) passes the identical gate. No threshold, test, or code path was changed.
