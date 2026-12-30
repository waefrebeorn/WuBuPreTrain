# Phase 21 Lane 25: Fix `locality_ok` Overwrite on Scale Rollback + Close BLT Quality Override

You are working in an isolated worktree branched from Lane 22 (`825abdf`).

## Goals (ALL required)

### 1. Fix `out->locality_ok` clobbering on scale rollback in `src/wubu_continual_train.c`
- On `825abdf`, when an interaction commits with `locality_ok = true` and `continual_scale_internal()` subsequently attempts a scale and rolls back (with `scale_locality_after = NAN`), lines 667-670 overwrite `out->locality_ok` with `false`!
- As a result, `./wubu_fast --continual-train --scale tiny --continual-steps 2 --seed 42` prints `committed=1 ... locality=8.178244->7.930484 locality_evaluated=1 locality_ok=0` even though locality improved and the interaction committed.
- Fix this cleanly:
  - Keep `out->locality_ok` strictly representing the interaction commit's locality gate result (never overwritten to `false` by a rolled-back scale attempt).
  - Add `bool scale_locality_ok;` to `WuBuContinualResult` (and emit it in JSON / CLI output) for the scale step's own locality check.
  - Also check `docs/CONTINUAL_INTERACTION_TRAINING.md`: verify the exact measured numbers for the built-in disjoint canary and the 220-byte digits-only regressing canary (`8.105606 -> 8.105974` vs documented `8.189601 -> 8.238028`) and align the docs to exact live CLI output.
- Add an explicit regression test in `tests/test_continual_train.c` verifying that a committed interaction whose subsequent scale attempt rolls back still reports `committed=true`, `locality_evaluated=true`, `locality_ok=true`, and `scale_rolled_back=true`.

### 2. Verify & Clean Commit
- Run `make -j4 wubu_fast test_continual_train` with `-Werror`, run `./test_continual_train`, run `make eval-continual-train`, and run the exact CLI command `./wubu_fast --continual-train --scale tiny --continual-steps 2 --seed 42` to confirm `committed=1 ... locality_evaluated=1 locality_ok=1`.
- Update `README.md` / `docs/CONTINUAL_INTERACTION_TRAINING.md` honestly with exact measured numbers.
- Do NOT run the full 15-minute `wubu_regression_eval.sh`.
- Leave worktree clean with all changes committed on `feat/phase21-l25-locality-ok-fix`.
