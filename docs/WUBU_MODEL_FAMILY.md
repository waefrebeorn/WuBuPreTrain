# `~ WuBu ~` Unified Model Family

`~ WuBu ~` is a single pure-C11 non-Euclidean base-model family that scales across compute and
memory tiers without switching architectures. One self-describing `.wubu` checkpoint can be
expanded or compressed along its nested-Poincaré curvature and effective-rank trajectory:

- **Grow** — exact function-preserving nested ball insertion (`wubu_scale_nest_ball`), FFN tangent
  widening (`wubu_scale_widen_ffn`), and loop spin (`wubu_scale_spin_loop`).
- **Shrink** — Fisher/SVD spectral folding (`wubu_scale_fold_ffn`), geodesic shell fusion
  (`wubu_scale_merge_ball_best`), and loop relaxation (`wubu_scale_relax_loop`).
- **Guard every step** — every morphism runs through `wubu_scale_apply_family()`, which snapshots
  the model, measures held-out BPC and `max_bn2`, clamps to the strict interior, and rolls back on
  regression.

No size, version, or manifold constant is baked into the C code or filenames. Target budgets live
in data (`research/wubu_family_targets.json`) and are passed through the CLI.

## One driver, every size tier

`scripts/wubu_family_scale.py` is the model-family scaling driver and SHA-256 manifest generator.
It drives `wubu_fast --family-scale`, independently evaluates every emitted checkpoint, and writes:

- `checkpoints/family/<tier>.wubu` — self-describing f32 `.wubu` checkpoint
- `checkpoints/family/family_manifest.json` (+ `.sha256`) — provenance manifest
- `checkpoints/family/family_table.csv` and `family_table.md` — parameter / FLOP / VRAM / BPC /
  parity table

```bash
make wubu-fast

# Scale a base checkpoint to the small tiers defined in the data config:
python3 scripts/wubu_family_scale.py \
  --base checkpoints/wubu.wubu \
  --val data/wubu_val.txt \
  --only edge_cpu_nano,edge_cpu_small \
  --out-dir checkpoints/family \
  --roundtrip
```

The driver never writes in place to a final output path: checkpoints are staged in a work
directory, verified, then atomically renamed into `--out-dir`; JSON, CSV, Markdown, and sidecar
hashes are written with temp-file + `os.replace`.

### Direct `wubu_fast` integration

`wubu_fast` exposes checkpoint-level scaling directly for scripts or experiments:

```bash
# Grow to the closest layout for a 145K parameter budget:
./wubu_fast --family-scale \
  --load base.wubu --save grown.wubu --val val.txt \
  --family-target-params 145000 \
  --scale-max-bpc-delta 0.05 \
  --scale-energy-floor 0.99 \
  --scale-interior-bound 0.80 \
  --family-report grown.json

# Shrink back to the base architecture:
./wubu_fast --family-scale \
  --load grown.wubu --save back.wubu --val val.txt \
  --family-target-layers 2 --family-target-ff 128 --family-target-loops 1 \
  --scale-max-bpc-delta 0.05 --scale-energy-floor 0.99 \
  --scale-interior-bound 0.80 --family-report back.json
```

The C planner searches nested-shell count and FFN width analytically for the closest parameter
budget, keeping growth monotonic (it never grows one dimension while shrinking another). Explicit
`--family-target-layers`, `--family-target-ff`, and `--family-target-loops` values take direct
priority. The planner deliberately leaves `d_model`, `n_heads`, vocabulary, and attention shape
unchanged because they define the base manifold geometry and cannot be function-preservingly
substituted.

## Budget targets

`research/wubu_family_targets.json` is data, not compiled code. Each target can carry:

| Field | Meaning |
| --- | --- |
| `target_params` | Main parameter budget used by the C planner |
| `memory_budget_mb` | Checked against `estimated_inference_vram_mb` |
| `flops_budget_per_token` | Checked against `flops_per_token_forward_estimate` |
| `target_layers`, `target_ff`, `target_loops` | Optional explicit layout overrides |

When `target_params` is omitted, the driver derives a budget from the configured memory/FLOPs
budget using `memory_model`. The default `default_materialize_limit_params` prevents an accidental
4B-class materialization on a CPU host; explicit `--only` selects any tier intentionally.

### Table fields and formulas

- **`params`** — exact count of non-optimizer tensors in the checkpoint.
- **`weights_mb`** — exact `params * 4 / 2^20` for the f32 checkpoint.
- **`flops_per_token_forward_estimate`** — deterministic dominant-matmul estimate: per-layer
  projections, FFN gate/up/down, causal convolution, active attention local score matmuls,
  MLA/DeltaNet projections, active loop depth, and LM head. Elementwise hyperbolic geometry,
  RMSNorm, softmax, and sampling are excluded; see `estimate_flops_per_token()`.
- **`estimated_inference_vram_mb`** and **`estimated_training_vram_mb`** — weights + recurrent/KV
  state + working activations + configured runtime overhead. Training includes gradient and
  optimizer-state copies. These are estimates, not profiler numbers.
- **`bpc` / `max_bn2`** — independently measured by `wubu_fast --eval` after reload.
- **`growth_logits_max_abs`** — max abs logit delta for exact capacity expansion; `0` means
  bit-identical output for the probe sequence.
- **`reload_logits_max_abs` / `reload_bpc_delta`** — saved-and-reloaded checkpoint parity.

## Verified round-trip

The deterministic C suite (`./test_physics_scale`, Test 7) and the Python integration test
(`python3 tests/test_family_scale.py`, also `make eval-family`) verify:

1. Growth to a target parameter budget is exact for the probe logits (`<= parity_tolerance`).
2. Shrink back restores the exact base parameter count using spectral folding and/or shell fusion,
   with BPC delta inside `--scale-max-bpc-delta`.
3. `max_bn2 < 0.85` (configured interior bound defaults to `0.80`) and zero NaN/Inf on scaled and
   restored models.
4. Saved `.wubu` reload reproduces logits and BPC within parity tolerance.
5. The manifest, CSV/Markdown table, SHA-256 hashes, and checkpoint/target-config provenance
   validate.

Measured on this CPU workspace with a 2-layer tiny base (`d_model=64`, `H=8`, `ff=128`, `ctx=64`,
`107,842` parameters, deterministic seed 42, 80 training steps on a synthetic 14-word corpus):

| Target | Layout | Params | Weights (MiB) | Est. inference VRAM (MiB) | FLOPs/token (fwd) | BPC | `max_bn2` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| base | 2L, ff=128 | 107,842 | 0.411 | 33.16 | 181,248 | 0.8172 | 0.4572 |
| `edge_cpu_nano` | 3L, ff=128 | 145,219 | 0.554 | 33.68 | 255,488 | 0.8172 | 0.6281 |
| `edge_cpu_small` | 7L, ff=400 | 660,295 | 2.519 | 40.86 | 1,283,584 | 0.8172 | 0.7090 |

These are CPU mechanics measurements on a tiny synthetic base, not language-quality claims. The
growth rows are exactly function-preserving (`growth_logits_max_abs = 0`), and the shrink
round-trip in `test_family_scale.py` restores the base footprint with `max_bn2 < 0.85` and finite
weights/logits.

## Honest caveats

- **Capacity is not knowledge.** Function-preserving growth adds capacity without changing the
  current function; the checkpoint inherits the quality ceiling of its base until additional
  training.
- **Limited layout dimensions.** The physics-bounded morphisms resize nested shells, FFN width,
  and loop depth. They do not change `d_model`, vocabulary, or head count.
- **Size estimate vs. materialization.** The `multi_gpu_frontier` target (4B-class) is a structural
  target in the data config. It has not been materialized or quality-validated on this CPU box;
  the default driver limit skips it unless explicitly selected.
- **FLOPs/VRAM are formula estimates**, not measurements from `ncu`/gprof. BPC and logits parity
  are measured.
- **Aggressive compression can be rejected.** Spectral fold requires the configured output-energy
  floor; shell fusion requires the BPC guard and interior bound. A rejected morphism rolls back
  atomically rather than emitting a degraded checkpoint.
- **Synthetic small-model validation only.** Real frontier quality requires pretraining at the
  target scale; the round-trip proves architecture mechanics and provenance, not model capability.
