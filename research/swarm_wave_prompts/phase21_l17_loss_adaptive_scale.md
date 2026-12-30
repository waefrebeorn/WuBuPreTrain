# Phase 21 Lane 17: baseline-calibrated (loss-adaptive) physics pressure for continual scaling

Work in `/workspace/WuBuPreTrain-phase21-l17` on branch
`feat/phase21-l17-loss-adaptive-scale`, starting from
`feat/phase21-l15-continual-live-interaction` at `e7653de`.

Do not touch main, push, or use another lane's worktree. Do not edit BLT BPC
(running `phase21_l10`), D12 curriculum quality (running `phase21_l12`),
wizard privileged-teacher adaptation (running `phase21_l16`), or add another
sandbox wrapper.

## Measured weakness (verified on `e7653de`)

Lane 15 wired continual interactions to the physics-scale controller, but its
own report and docs record that the grow/shrink proof is forced:

- `tests/test_continual_train.c` sets `scale_cfg.eff_rank_high = 0.0`
  (`force_grow_config`) and `scale_cfg.eff_rank_low = 1.0`
  (`force_shrink_config`) instead of letting measured pressure decide; the
  grow/shrink fixture's target and canary BPC changes are `0.000000`.
- `docs/CONTINUAL_INTERACTION_TRAINING.md` says plainly: the grow/shrink proof
  "forces the decision ... That proves the guarded morphism and rollback
  contract, not live pressure-driven scaling." The l15 report repeats the same
  caveat.

The default live path is not neutral either. On a fresh `WUBU_SCALE_TINY`
(107,842 params, `ctx_len` 32, seed 42) after the built-in verified interaction
commits (`target 8.301293 -> 5.259895`, `canary 7.989576 -> 7.102252`),
`wubu_physics_telemetry` on the canary probe (256 bytes, 64 grad bytes)
reports:

- `effective_rank_fraction = 0.0935`
- `entropy = 5.3751` nats
- `max_bn2 = 0.4606`
- `fisher_rao_trace = 1.4019e-4`
- `bpc = 7.1725`

With the default `wubu_scale_config_default` thresholds
(`eff_rank_high = 0.80`, `eff_rank_low = 0.35`, `entropy_high = 2.5`,
`bn2_thresh = 0.65`, `max_bpc_delta = 0.01`), `wubu_scale_decide` returns
`GROW_LOOP` with reason "reasoning entropy high -> spin loop". A 256-byte
vocabulary has entropy in nats with a ceiling of `ln(256) = 5.545`, so the
absolute `2.5` threshold is almost always exceeded and is not calibrated to the
model or vocabulary. The grow-loop attempt then fails and rolls back:
`BPC guard rejected (7.1023 -> 7.1384, delta 0.0362 > 0.0100) -> rollback`.

Consequence: the default continual loop makes a false-positive capacity request
on its first committed interaction, never commits a live scale, and every green
grow/shrink check is forced rather than measured.

## Research hop (Keenable primary sources)

Use `/home/box/.cargo/bin/keenable search` and `keenable fetch` for any
additional live research; do not invent citations.

- **LACE: Loss-Adaptive Capacity Expansion for Continual Learning**,
  <https://arxiv.org/abs/2603.28611>: expand capacity when *sustained loss
  deviation* exceeds a threshold relative to the model's own signal; no labels,
  replay buffers, or external controllers.
- **What Does Model Growth Really Add? Functional Capacity Beyond Parameter
  Count**, <https://arxiv.org/html/2607.14571v2>: parameter count conflates
  capacity; measure effective dimensionality (effective rank) and note that
  growth capacity versus retained function are decoupled.
- **SparseGrow: Overcoming Growth-Induced Forgetting**,
  <https://arxiv.org/abs/2408.10566>: growth must be controlled/guarded or it
  causes growth-induced forgetting; supports keeping the existing verified-win,
  canary and BPC rollback guards rather than loosening them.

## Goal

Add a baseline-calibrated, loss-adaptive pressure mode to the physics-scale
controller and wire it through the continual interaction path, so grow/shrink is
driven by measured change relative to the model's own baseline instead of
absolute thresholds tuned for another model or vocabulary.

1. Add a reusable baseline calibration API in
   `include/wubu_physics_scale.h` / `src/wubu_physics_scale.c`:
   - Capture a caller-supplied probe's `WuBuPhysicsTelemetry` as a baseline
     (`WuBuScaleBaseline` or equivalent) with `wubu_scale_calibrate(...)`.
   - Add config-driven relative margins (at minimum: effective-rank high/low
     margins, entropy high/low margins, Fisher high/low factors, a BN2 margin,
     and a sustained-loss (BPC) deviation threshold plus the number of
     consecutive observations required). Validate every value and fail closed
     on invalid configuration.
   - Add a relative decision path (`wubu_scale_decide` with an optional
     baseline, or a sibling function) that emits HOLD on a neutral model and
     grow/shrink only when live telemetry deviates from the baseline by the
     configured margin in the pressure/redundancy direction. Implement the
     LACE-style sustained loss-deviation trigger here.
   - Nothing is hardcoded: margins, probe sizes, refresh cadence and bounds all
     live in config with loader defaults. When calibration is disabled, the
     existing `wubu_scale_decide` behavior and all `e7653de` numbers must be
     reproduced exactly.
2. Wire the calibrated baseline into the continual loop
   (`src/wubu_continual_train.c`, `include/wubu_continual_train.h`):
   - Store the baseline in the `WuBuContinualSession` (captured lazily from the
     canary probe, or from a configurable probe) and refresh it on a configurable
     cadence; do not rely on caller-managed global state.
   - Feed the session baseline into `continual_scale_internal` so the decision
     compares live telemetry against the model's own measured baseline.
   - Keep the existing shadow-verify-or-rollback contract untouched: target BPC,
     canary BPC, KL, basin/ball ceiling, exact rollback and state hash must
     still gate every commit. Do not loosen any guard to make a scale pass.
   - Extend the JSON report (`wubu_continual_write_report`) with the baseline
     telemetry, calibrated thresholds/margins and observed live telemetry. Keep
     existing field names stable.
3. Make it reachable from the live CLI (`src/wubu_main.c`):
   - Add `--continual-scale-calibrate` and the relative-margin/flags options
     for the continual paths (`--continual-train`, `--interactive`/`--live`, and
     `--infer-mode chat`) and forward existing `--scale-*` settings to the
     continual `WuBuContinualCfg` so the mode can actually be measured from the
     command line.
   - Update `print_usage` and the wiring/plumber checks if they enumerate the
     new flags.
4. Remove the forced-threshold proof in `tests/test_continual_train.c`:
   - Do not set `eff_rank_high = 0.0` or `eff_rank_low = 1.0` to force the
     decision. Calibrate on the model's own baseline and exercise grow/shrink
     through a real, deterministic probe that changes the measured signal.
   - Keep a planted regression that shows the old default (calibration off)
     selects `GROW_LOOP` on the neutral tiny model, while calibrated mode
     returns HOLD (zero false positives).
   - Add cases for: genuine sustained loss/rank pressure -> grow attempt;
     genuine low-pressure/redundant probe -> shrink attempt; invalid margins
     rejected; calibration disabled reproduces `e7653de` exactly; the existing
     admission / canary / rollback cases remain green.
   - Update `scripts/wubu_continual_train_gate.py` only as needed for the new
     measurements; do not weaken its existing bars.

## Required before/after measurements

Measure first, before changing behavior, then after:

| Probe | Baseline / live | `eff_rank_fraction` | `entropy` (nats) | `max_bn2` | `fisher` | `bpc` | decision | params | target/canary BPC | scale committed | scale reason |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |

- Neutral fresh tiny model: default AUTO must be shown producing the
  false-positive `GROW_LOOP`, calibrated AUTO must return HOLD.
- A deterministic pressure probe that genuinely raises the relevant signal
  (and a redundant/low-pressure probe) must drive grow then shrink without
  forced absolute thresholds. Report whether the morphism commits or is
  rejected by the existing guard, with exact numbers.
- Include at least three seeds for the calibrated decision/end-to-end run if
  feasible. If a natural growth/shrink cannot pass the canary/target/BPC
  guard, record it as `CONFIRMED_WEAKNESS` with exact numbers rather than
  loosening the gate. Do not claim live pressure-driven scaling unless the
  measured run supports it.

## Documentation

Update `README.md`, `docs/CONTINUAL_INTERACTION_TRAINING.md`, and
`docs/PHYSICS_BOUNDED_SCALING.md` (and `docs/PHYSICS_BIDIR_LIVE.md` if the
decision semantics change) with the measured before/after tables, the new
configuration/CLI, the LACE/Model-Growth/SparseGrow sources, and the honest
caveats.

## Required feature verification (fast only)

Run only focused checks; never run the full `scripts/wubu_regression_eval.sh`.

- `make -j4 all && make -j4 fast` with `-Werror` clean.
- `./scripts/check_all_headers.sh`
- Your new/modified tests: `./test_continual_train`, `./test_continual_train_san`,
  the targeted physics-scale test (`./test_physics_scale` if it builds) and
  `make eval-continual-train`.
- A narrowly targeted measurement command for the before/after table, not the
  full repo regression suite.

## Rules

- Timeless names only; no version suffixes or `vX.Y` names.
- No hardcoded manifold constants or hyperparameters.
- Do not modify D10/D11/D12 quality or NIAH fixtures. Keep D10/D11/D12 and NIAH
  (`2/4 = 50%`, one-sided `p = 0.2617`) as `CONFIRMED_WEAKNESS` unless separately
  measured.
- Do not touch main, do not push, and do not run the full regression script.
- Remove build artifacts, inspect the staged diff for secrets or unrelated
  changes, and commit cleanly on `feat/phase21-l17-loss-adaptive-scale` only.
