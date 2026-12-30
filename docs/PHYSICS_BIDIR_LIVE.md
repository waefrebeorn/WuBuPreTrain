# Live Bidirectional Physics-Bounded Growth & Shrinking in `wubu_fast`

Phase 10 Lane 2 wires the bidirectional physics-bounded morphisms from
`include/wubu_physics_scale.h` (`src/wubu_physics_scale.c`) directly into the
live `wubu_fast` training loop (`src/wubu_main.c`).

Every decision is made between training chunks from live telemetry
(`wubu_physics_telemetry`), applied through the guarded
`wubu_scale_apply` path, and reported per event. No manifold constant or
hyperparameter is baked into the binary: every threshold is a
`WuBuScaleConfig` field exposed on the CLI.

## What the live loop does

For each `--scale-check-every` chunk of `wubu_train` the loop:

1. Measures live telemetry on the held-out slice: effective rank
   (spectral participation ratio), null-space ratio, empirical Fisher-Rao
   trace, boundary pressure `max_bn2`, curvature velocity, entropy, shell
   redundancy, and held-out BPC / BPC slope.
2. Calls `wubu_scale_decide` for one of the growth/shrink morphisms.
3. Calls `wubu_scale_apply`, which snapshots the model, runs the morphism,
   enforces the logit-parity guard and the held-out BPC rollback guard,
   then re-measures BPC.
4. Emits a `[WuBu physics-scale]` line (now including `max_logit_delta`)
   and, when `--scale-json <path>` is set, writes the full JSON telemetry
   document.

### Bidirectional morphisms and their triggers

| Direction | Morphism (`wubu_physics_scale.h`) | Live trigger |
| --- | --- | --- |
| grow | `wubu_scale_nest_ball` (ball nesting) | curvature pressure: `max_bn2 >= --scale-bn2-thresh` |
| grow | `wubu_scale_widen_ffn` (tangent widening / expert-row addition, GradMax-aligned) | effective-rank saturation `eff_rank_fraction >= --scale-eff-rank-high`, Fisher pressure `fisher_rao_trace >= fisher_high`, or loss-curvature stall |
| grow | `wubu_scale_spin_loop` (loop spin) | high predictive entropy `entropy >= --scale-entropy-high` |
| shrink | `wubu_scale_fold_ffn` (Fisher/SVD spectral folding) | effective-rank redundancy `eff_rank_fraction <= --scale-eff-rank-low`, or loss degradation `bpc_slope >= --scale-degrade-slope` |
| shrink | `wubu_scale_merge_ball_best` (geodesic ball-shell fusion) | shell redundancy `shell_redundancy >= redundancy_thresh` |
| shrink | `wubu_scale_relax_loop` (loop relaxation) | low entropy / Fisher: `entropy <= --scale-entropy-low` or `fisher <= fisher_low` |

The **loss-curvature stall** trigger is `|bpc_slope| <= --scale-stall-slope`
with `curvature_velocity >= --scale-stall-curv-vel`; it grows capacity.
**Loss degradation** (`bpc_slope >= --scale-degrade-slope`) shrinks.

These absolute-threshold semantics are unchanged for the live training loop.
The interaction-time continual path uses a baseline-calibrated relative mode
by default (`wubu_scale_calibrate()` + `wubu_scale_decide_calibrated()`):
it compares live telemetry against the session's own captured baseline and
returns `HOLD` on a neutral model, with a LACE-style sustained-loss trigger.
`--continual-scale-calibrate` remains accepted as an explicit request and
`--no-continual-scale-calibrate` restores the legacy `wubu_scale_decide()`
absolute-threshold path. See
[`CONTINUAL_INTERACTION_TRAINING.md`](CONTINUAL_INTERACTION_TRAINING.md) and
[`PHYSICS_BOUNDED_SCALING.md`](PHYSICS_BOUNDED_SCALING.md) for the measured
before/after tables and margins.

### Guards

* **Logit parity (`--scale-parity-tol`, default `1e-4`)** applies to the exact
  growth morphisms (`GROW_BALL`, `GROW_FFN`). The live loop snapshots the
  model, applies the morphism, computes `max_logit_delta` on the probe slice,
  and rolls back if the delta exceeds the tolerance. `wubu_scale_apply` also
  enforces the same guard internally.
* **Held-out BPC guard (`--scale-max-bpc-delta`)** snapshots and rolls back any
  morphism that degrades BPC by more than the threshold.
* **Interior closure (`--scale-interior-bound`)** clamps `max_bn2` below the
  configured boundary after each morphism.

## CLI

```
--physics-scale <off|auto|grow|shrink>
--scale-check-every N
--scale-min-params N          --scale-max-params N
--scale-eff-rank-high F       --scale-eff-rank-low F
--scale-bn2-thresh F          --scale-energy-floor F
--scale-max-bpc-delta F       --scale-parity-tol F
--scale-stall-slope F         --scale-stall-curv-vel F
--scale-degrade-slope F
--scale-json <out.json>
```

`--scale-json` emits a machine-readable document after training:

```json
{
  "schema": "wubu.physics_scale.live/1",
  "mode": "grow",
  "params_start": 107842,
  "params_final": 126274,
  "tokens": 15360,
  "flops_per_token": 503808.0,
  "flops_total": 6747586560.0,
  "peak_rss_bytes": 26968064,
  "max_bn2": 0.502032,
  "max_logit_delta": 0.0,
  "bpc_start": 5.226923,
  "bpc_final": 3.634270,
  "grow_events": 6,
  "shrink_events": 0,
  "hold_events": 0,
  "rollback_events": 0,
  "events": [
    {"step": 10, "kind": "GROW_FFN", "params_before": 107842,
     "params_after": 110914, "max_logit_delta": 0.0,
     "bpc_before": 5.198694, "bpc_after": 5.198694,
     "max_bn2": 0.502032, "...": "..."}
  ]
}
```

`flops_per_token` is the structural estimate
`3 * (2*V*d + loops * layers * (6*d*d_ff + attn))` for the live config
(forward + backward); `flops_total` accumulates it over every training token
(so it tracks configuration changes across growth events). `peak_rss_bytes`
comes from `getrusage(RUSAGE_SELF).ru_maxrss`.

## Measured CPU runs

Environment: Intel Xeon, 4 vCPU, gcc 14.2.0, Linux 6.12.115, `-O3 -march=native`.
Corpus (deterministic synthetic, 40 kB train / 8 kB val):

```bash
python3 - <<'PY'
import random
random.seed(20261227)
words = "wubu ball norm curv tangent layer token train scale grow shrink fold shell loop".split()
for name, n in (("corpus", 40000), ("val", 8000)):
    out, total = [], 0
    while total < n:
        line = " ".join(random.choice(words) for _ in range(8)) + "\n"
        out.append(line); total += len(line)
    open(f"/tmp/wubu_{name}.txt", "w").write("".join(out)[:n])
PY
```

### Grow run (60 steps, start 2L / d=64 / d_ff=128)

```bash
./wubu_fast --train /tmp/wubu_corpus.txt --val /tmp/wubu_val.txt \
  --scale tiny --steps 60 --batch 4 --physics-scale grow \
  --scale-check-every 10 --scale-ffn-step 8 --scale-max-params 300000 \
  --scale-max-bpc-delta 0.05 --scale-eff-rank-high 0.01 \
  --scale-entropy-high 1000 --scale-json /tmp/wubu_grow.json \
  --seed 7 --save /tmp/wubu_grown.wubu
```

Measured:

| metric | value |
| --- | --- |
| params | 107842 -> 126274 (6 GROW_FFN events, d_ff 128 -> 176) |
| tokens / wall time | 15360 tokens / 1.35 s (11359.6 tok/s) |
| total FLOPs | 6.7476e9 (`flops_per_token` 503808) |
| peak RSS | 26,968,064 B (25.7 MiB) |
| max_bn2 | 0.5020 |
| max_logit_delta | 0.000e+00 (all 6 growth events) |
| bpc_before == bpc_after | 5.198694 == 5.198694 at step 10, exact for all events |
| final val BPC | 3.5863 (PPL 12.01) |

Representative telemetry line:

```
[WuBu physics-scale] step=10 mode=grow kind=GROW_FFN params=107842->110914
  eff_rank=0.0259 null=0.9741 fisher=3.666e-05 bn2=0.5020 cvel=0.000e+00
  bpc=5.2269 slope=0.000e+00 loops=1 floor=0.990 max_logit_delta=0.000e+00
  | capacity saturated -> widen FFN
```

### Shrink round-trip (resume grown checkpoint, 60 steps)

```bash
./wubu_fast --train /tmp/wubu_corpus.txt --val /tmp/wubu_val.txt \
  --resume /tmp/wubu_grown.wubu --steps 60 --batch 4 --physics-scale shrink \
  --scale-check-every 10 --scale-ffn-step 8 --scale-min-d-ff 64 \
  --scale-max-bpc-delta 0.05 --scale-eff-rank-low 0.5 --scale-entropy-low 0 \
  --scale-json /tmp/wubu_shrink.json --seed 7 --save /tmp/wubu_roundtrip.wubu
```

Measured:

| metric | value |
| --- | --- |
| params | 126274 -> 107842 (6 SHRINK_FFN events, d_ff 176 -> 128) |
| tokens / wall time | 15360 tokens / 1.31 s (11752.2 tok/s) |
| total FLOPs | 7.0307e9 (`flops_per_token` 393216) |
| peak RSS | 27,996,160 B (26.7 MiB) |
| max_bn2 | 0.3541 |
| worst event BPC delta | 3.3603 -> 3.3692 (+0.0089, within 0.05 guard) |
| final val BPC | 2.1306 (PPL 4.38) |

The round-trip restored the exact original parameter layout
(`107842 == 107842`, 2 layers, `d_ff=128`), kept `max_bn2 < 0.80`, and BPC
continued to fall from 3.5863 (end of grow) to 2.1306 (end of shrink): no
capacity loss from the fold.

## Verification

```bash
make clean && make -j4 all && make -j4 fast
make -j4 test
make -j4 san
STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh
./scripts/check_all_headers.sh --json
```

Measured on the same 4-vCPU box:

| gate | result |
| --- | --- |
| `make -j4 all` | pass, 0 warnings, 26.5 s |
| `make -j4 fast` | pass, 0 warnings, 49.6 s |
| `make -j4 test` | 43/43 suites passed |
| `make -j4 san` | 43/43 suites passed (ASan + UBSan + LSan, 0 leaks, 0 UB) |
| `./scripts/check_all_headers.sh --json` | 48/48 headers OK |
| `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` | 48/48 gates passed |


The new suite is `tests/test_physics_bidir_live.c` (also built as
`test_physics_bidir_live_san` / `test_physics_bidir_live_ubsan`). It covers:

* live controller selection for growth and shrink,
* exact growth logit parity `max_logit_delta < 1e-4` through `wubu_scale_apply`,
* BPC continuity across a grow -> train -> shrink round-trip (exact width
  restoration),
* loss-curvature stall grow and loss-degradation shrink triggers,
* FLOPs estimator monotonicity and measured peak RSS,
* JSON telemetry schema, required fields, and string escaping.
