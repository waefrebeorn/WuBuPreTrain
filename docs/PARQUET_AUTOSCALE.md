# Live Bidirectional Physics-Bounded Autoscaling over Parquet Streams (Gate AC)

`scripts/wubu_parquet_autoscale.py` is a live controller that drives the
existing physics-bounded scaling surface (`include/wubu_physics_scale.h`,
`WuBuScaleConfig`, `--physics-scale`, and the `--scale-*` flags parsed in
`src/wubu_main.c`) while training on a token stream.  It never re-implements a
morphism: growth (`widen FFN`, `nest ball`, `spin loop`) and shrink (`fold FFN`,
`merge ball`, `relax loop`) are executed by `wubu_fast` and verified from the
`[WuBu physics-scale]` telemetry line.  Every threshold is CLI / JSON-config
driven and out-of-range hints fail closed before a training process starts.

## Bidirectional policy

The controller runs a small state machine over the live telemetry samples
(`eff_rank_fraction`, `max_bn2`, `fisher_rao_trace`, `bpc`, `bpc_slope`,
`params`):

* **Grow**: `loss_stall_window` consecutive samples with
  `|bpc_slope| < loss_floor` and `eff_rank_fraction >= eff_rank_high`.
  `fisher_high` is an optional upper bound on Fisher pressure while growing
  (`0` disables the guard).  The controller then runs `wubu_fast` with
  `--physics-scale grow`; the C surface applies the grow morphism chosen by
  `wubu_scale_apply` (FFN widen / nested ball / loop spin).
* **Shrink**: `max_bn2 >= bn2_thresh`, or `bpc_slope > 0` for
  `degrade_window` consecutive samples, or (optionally) `fisher_low > 0` with
  `fisher_rao_trace <= fisher_low`.  The controller then runs
  `--physics-scale shrink`; `wubu_scale_apply` snapshots the model, folds /
  merges / relaxes, re-evaluates held-out BPC, and rolls back if the post-event
  BPC delta exceeds `max_bpc_delta`.

A grow/shrink decision is actuated with `wubu_fast --scale-apply-first`: the
forced morphism is applied once at the start of the resumed segment (at the
step where the telemetry decision was made) instead of after an extra
`check_every` training chunk, and the segment then trains under `HOLD`.  Each
actuation segment runs one `check_every` chunk, so one event applies exactly
one morphism and the architecture returns to its starting size after the
matching shrink.

Reference telemetry sample:

```
[WuBu physics-scale] step=15 mode=grow kind=GROW_FFN params=107842->110914 ...
[WuBu physics-scale] step=40 mode=shrink kind=SHRINK_FFN params=110914->107842 ...
```

## Configuration

All thresholds live in `CONFIG_DEFAULTS` and are exposed as both CLI flags and
`--config <json>` keys.  The defaults are:

| Key | Default | Meaning |
| --- | --- | --- |
| `loss_stall_window` | 2 | consecutive stall samples before grow |
| `loss_floor` | 0.05 | `|bpc_slope|` must be below this to count as a stall |
| `degrade_window` | 2 | consecutive positive `bpc_slope` samples before shrink |
| `eff_rank_high` | 0.02 | growth saturation threshold (fraction of `d_model`) |
| `eff_rank_low` | 0.35 | shrink redundancy threshold |
| `bn2_thresh` | 0.60 | boundary pressure shrink trigger |
| `fisher_high` | 0.0 | optional Fisher ceiling for growth (0 = off) |
| `fisher_low` | 0.0 | optional Fisher floor for shrink (0 = off) |
| `energy_floor` | 0.99 | forwarded to `--scale-energy-floor` (fold retention) |
| `max_bpc_delta` | 0.02 | forwarded to `--scale-max-bpc-delta` (rollback guard) |
| `min_params` | 0 | lower parameter budget (0 = no bound) |
| `max_params` | 0 | upper parameter budget (0 = no bound) |
| `check_every` | 5 | telemetry / decision cadence forwarded to `--scale-check-every` |
| `ffn_step`, `min_d_ff` | 8, 120 | FFN width quantum and floor |
| `interior_bound` | 0.80 | strict boundary closure target (`max_bn2`) |
| `entropy_high`, `entropy_low` | 1000, 0 | forwarded entropy thresholds |
| `seed`, `batch`, `workers` | 20261226, 4, 2 | deterministic training seed / hive |

Example:

```bash
python3 scripts/wubu_parquet_autoscale.py --mode live --bin ./wubu_fast \
  --loss-stall-window 2 --loss-floor 0.05 --degrade-window 2 \
  --eff-rank-high 0.02 --eff-rank-low 0.35 --bn2-thresh 0.60 \
  --max-bpc-delta 0.02 --min-params 0 --max-params 0 \
  --check-every 5 --parquet-mode auto --out report.json
```

Malformed or out-of-range inputs (for example `min_params > max_params`, a
negative budget, a negative window or threshold, a non-finite value, or an
unknown key) raise `ConfigError` before any process is spawned and exit with
code 2.  `--reject-fixture` and `--validate-only --config bad.json` expose the
same fail-closed path to the gate and the test suite.

## Deterministic fixtures and provenance

The live run is deterministic and needs no network:

1. A seeded flat-loss observation window on a seeded corpus (pinned with
   `--scale-min-params` = `--scale-max-params` = current parameters so C only
   emits telemetry) triggers the first grow.
2. A seeded high-entropy degradation window drives `bpc_slope > 0` and
   `max_bn2` pressure, triggering the guarded shrink on the original
   distribution so held-out BPC recovers.

A second, binary-free fixture (`--mode fixture`) runs the same policy state
machine over a seeded telemetry stream for fast unit tests.  Both fixtures are
labelled honestly in `provenance`.

When the network is available the controller additionally runs a real
no-download Hugging Face Parquet slice through
`scripts/stream_parquet.py` piped into `wubu_fast --stream-stdin` and records
the emitted bytes, BPC and timing.  If the network is unavailable the probe is
skipped and the report states `"parquet": "offline"`; the numeric gates never
depend on the probe.  (The current `wubu_train_stream` path does not run the
physics-scale decision loop, so the autoscaled training segments drive the
existing `--train` physics-scale surface while the probe exercises the
`--stream-stdin` path.)

## Gate AC

`scripts/wubu_autoscale_gate.py` consumes the controller report and fails
closed on any missing or non-finite metric or violated bound:

* `gate_ac_min_grows` / `gate_ac_min_shrinks` (default 1 / 1): both directions
  must actually be applied; zero of either kind is a failure.
* `gate_ac_stall_trigger_steps` (default 20): the dedicated seeded stall probe
  must trigger the first grow within this many steps.
* `gate_ac_max_bpc_delta` (default 0.02): post-event held-out BPC degradation
  after any grow/shrink event.
* `gate_ac_bn2_max` (default 0.80): `max_bn2` at every telemetry sample.
* `gate_ac_max_runtime_ratio` (default 3.0): autoscaled runtime divided by the
  fixed-schedule baseline measured in the same run (same total steps, same
  telemetry cadence, architecture pinned).
* `gate_ac_min_params` / `gate_ac_max_params` (default 0 = no bound): every
  observed parameter count must remain inside the interval.
* A reject fixture run (`--reject-fixture` and a malformed `--config`) must exit
  non-zero.

The regression runner wires this as Gate `AC` (dependent on Gate `E`):

```bash
make eval-autoscale
STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh
```

## Measured results (seeded live run, offline)

Measured with the tiny preset (`2L, d=64, H=8, d_ff=128`) and the default
configuration:

* Grow event at step 20: `GROW_FFN` `107842 -> 110914`, held-out BPC delta
  `-0.1129` (trigger `loss_stall`).
* Shrink event at step 40: `SHRINK_FFN` `110914 -> 107842`, held-out BPC delta
  `-0.1486` (trigger `bpc_degradation`).
* `max_bn2 = 0.5074 <= 0.80` across all telemetry samples.
* Autoscale runtime ratio `1.38 <= 3.0` (fixed-schedule pinned baseline,
  4.92 s vs 3.56 s).
* Parameter range observed `[107842, 110914]` (symmetric grow/shrink, no
  bound configured).
* Config reject fixture exits with code 2.

## Red-team caveats

The independent Phase 6 audit ([`research/REDTEAM_PHASE6.md`](../research/REDTEAM_PHASE6.md)) confirmed that Gate AC is deterministic controller validation, not a live Parquet training proof:

- autoscaled training and validation use seeded offline corpora; the Hugging Face Parquet probe runs separately and its result does not feed the policy or BPC calculation;
- event BPC deltas come from training telemetry, and the shrink recovery compares a degraded corpus with the original corpus rather than a held-out split;
- the standalone gate parser accepts `--mode fixture` reports without a binary, although the regression runner invokes live mode and requires a build;
- the runtime-ratio ceiling is intentionally loose because repeated offline runs were noisy (`1.047` to `1.824`), and event validation does not require parameter counts to change in the declared grow/shrink direction.

## Sources

* GradMax: growing neural networks using gradient information —
  https://arxiv.org/html/2201.05125v3
* GradMax ICLR 2024 camera-ready —
  https://proceedings.iclr.cc/paper_files/paper/2024/file/d848cb2c84f0bba7f1f73cf232734c40-Paper-Conference.pdf
* Staged training (progressive sizing) — https://arxiv.org/pdf/2203.06211
* Loss deceleration in language model training —
  https://aclanthology.org/2025.acl-long.1366.pdf
* Does LLM Pre-Training Typically Occur at the Edge of Stability? —
  https://arxiv.org/html/2610.36778
* A Scalable Measure of Loss Landscape Curvature —
  https://arxiv.org/pdf/2601.16979v2
* Taming Curvature: Architecture Warm-Up —
  https://arxiv.org/pdf/2606.16768v1
* SPARKLING (width-progressive learning) —
  https://arxiv.org/html/2602.02472
* When is Warmstarting Effective for Scaling Language Models? —
  https://arxiv.org/pdf/2605.13405v1
