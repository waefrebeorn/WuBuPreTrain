# Phase 4 Lane 3 — Wizard-native distillation: merge + flake fix

## 1) Merge with main (`3c28aac`) — union resolution

- `Makefile`: kept main's `sniff` target and this lane's `eval-wizard-train`
  in `.PHONY` and kept both recipes.
- `scripts/check_all_headers.sh`: the regression-gate list now includes both
  `D16` and `X`.
- `scripts/wubu_regression_eval.sh`:
  - `GATE_DEPS` keeps `[D16]="F2"` and `[N]="D16"` and adds `[X]="E"`.
  - `GATE_ORDER=(A1 A2 B C D F1 F2 D16 E G I J K L H M N0 N O P Q R S T U X)`
  - `SCHEDULE_ORDER=(E F1 F2 D16 N O A1 A2 B C D H M N0 T U G I J K L Q P R S X)`

## 2) Root cause of the flaky Gate F2 (`wizard run returns 0 (status=-1)`)

`wubu_save()` embedded a wall-clock timestamp in the self-describing checkpoint
payload: `created_unix = time(NULL)`. `wizard_verify_reload()` writes the
student checkpoint, reloads it, re-saves it and compares the two files byte for
byte. Whenever the wall clock ticked past a second boundary between the two
saves — likely under sanitizer / CPU load because `wubu_load()` of the 28
tensors takes noticeable time — the `created_unix` KV differed and the byte
comparison failed. `wizard_verify_reload()` then returned `-1`, so
`wubu_wizard_train_run()` returned `-1` at stage 5 (checkpoint save/reload)
with `roundtrip_exact` and `byte_exact_reload` left `false` (the follow-on
failures at test lines 185/186).

### Fix

- Removed the wall-clock `created_unix` KV from `wubu_save()` (it was written
  but never read anywhere). Checkpoint bytes are now a pure function of model
  state for a fixed seed, so save -> load -> save is byte-identical regardless
  of load.
- Added `char fail_reason[160]` to `WuBuWizardTrainReport`. Every failing stage
  in `wubu_wizard_train_run()` records why (config, corpus, control, teacher,
  absorption, distillation, KL, save/reload, round-trip, and each numeric
  gate). The CLI surfaces it in the JSON report and on stderr.
- Regression tests (`tests/test_wizard_train.c`): assert
  `fail_reason` empty on success and non-empty on a hard-gate failure, and a
  new case saves the same model twice 2 s apart (crossing a wall-clock second)
  and requires byte-identical checkpoints.

## 3) Gate numbers (measured in this worktree)

| Gate | Result |
|---|---|
| `make clean && make -j4 all && make -j4 fast` | 0 warnings (`-Werror`) |
| `make -j4 test` | 1450 passed, 0 failed; gate-report 27/27 |
| `make -j4 san` | exit 0; gate-report 26/27 (byte_patch is the pre-existing `WUBU_SAN_KNOWN_DEFECTS`), `test_wizard_train_san`: 42 passed, 0 failed |
| 5× `make -j4 san` under parallel load | 5/5 exit 0; `test_wizard_train_san` 42/42 each |
| `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` | 26 passed, 0 failed (738 s), including Gate D16, F2 and X |

Note: a pre-existing timing-sensitive check in `scripts/wubu_qwen_eval.py`
(`parallel_scaling`, speedup > 1.0) flaked twice only while this shared 4-core
host was at load average ~15 and two `make -j4` invocations ran per worktree; it
passes standalone and is unrelated to this lane.
