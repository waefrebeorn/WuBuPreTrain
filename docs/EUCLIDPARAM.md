# EuclidParam: unconstrained Euclidean parameterisation of ball-resident rows

Source: `docs/MATH_GAP_MAP.md` (WuBuMath `test_wubu_euclidparam.c` contract).
Status: implemented, wired, default ON, CPU + CUDA; matched-token GPU A/B pending
(see `docs/NOW.md` `## needs-gpu`).

## Contract

`include/wubu_euclidparam.h`, `src/wubu_euclidparam.c`

With curvature `c > 0` (ball radius `R = 1/sqrt(c)`):

```
p = R * tanh(sqrt(c) * |z| / 2) * z / |z|         z -> ball point
z = (2/sqrt(c)) * atanh(sqrt(c) * |p|) * p / |p|   inverse
```

- arbitrary `|z|` (including 1000 and 1e12) maps to a finite point strictly
  inside the ball (`|p| < R`, margin 1e-12);
- the map is injective, and numerically invertible only below the tanh
  saturation edge: the margin clamps the inverse at ~`|z| = 29` for `c = 1`,
  and beyond that `wubu_ep_from_ball` returns the saturated interior point;
- `J(z) = a I + b z ẑ^T` with `a = g(r)/r`, `b = g'(r) - g(r)/r`
  (`J(0) = 0.5 I`), exposed as `wubu_ep_to_ball_jvp` / `wubu_ep_to_ball_vjp`;
- `wubu_ep_distance` is the Poincare geodesic distance between the two ball
  images; `wubu_ep_sgd_step` descends that distance on the raw `z`;
- float32 row helpers (`wubu_ep_row_fwd`, `wubu_ep_row_bwd`,
  `wubu_ep_row_vjp_f64`) are what the live model uses.

## Live wiring

Config (`include/wubu_model.h`), all default ON per the owner all-designs order:

- `euclidparam_embed`  – map `tok_emb` rows `z -> ball` at read time;
- `euclidparam_readout` – map `lm_w` rows `z -> ball` at read time;
- `euclidparam_radius` – ball radius `R` (default 1.0, curvature `c = 1/R^2`).

CLI: `--euclidparam-embed`, `--no-euclidparam-embed`, `--euclidparam-readout`,
`--no-euclidparam-readout`, `--euclidparam-radius R`.

The checkpoint tensor names/layout are unchanged: `tok_emb` and `lm_w` keep
holding the raw unconstrained `z`; the map is recomputed at read time, so no
shadow table and no extra parameters. Three scalar KVs
(`euclidparam_embed`, `euclidparam_readout`, `euclidparam_radius`) are stored
for reproducibility. New saves always write them; legacy checkpoints without
either flag key load with the map off so old checkpoints keep their original
semantics (global defaults stay on for new models).

Gradients flow through the row VJP back into the normal double gradient
accumulator, so AdamW/Muon run on the unconstrained `z`:
- CPU forward/backward in `src/wubu_model.c` (`wubu_ep_lm_head_fwd/bwd`,
  `wubu_emb_row_view`, `wubu_emb_grad_accum`) including the geodesic shared-table
  readout prototypes (`--geodesic-decode` uses the mapped `tok_emb` rows) and
  the single-token decode logits (`wubu_ep_lm_head_vec`);
- every `tok_emb` read and backward write in the live sequence path goes
  through `wubu_emb_row_view`/`wubu_emb_grad_accum`: token lookup, patch inner
  encoder + decoder (both decoder paths), MTP heads (forward and backward),
  loop-embedding injection, step-token patch decode and MTP drafting;
- the epoch-end MuonIO row-RMS clip (`wubu_muon_io_scale`) is skipped only when
  the matching map is actually active (`wubu_ep_embed_on` /
  `wubu_ep_readout_on`); with `emb_unit_norm` the embedding map is off, so the
  raw rows are clipped as before;
- CUDA: `wubu_t_ep_map_rows_kernel` / `wubu_t_ep_vjp_rows_kernel` in
  `src/wubu_gpu_kernels.cu`, wired into `wubu_cuda_trainer_forward/backward`
  (device scratch views `d_ep_emb`, `d_ep_lm`; VJP in place on `d_grad`).

## Checkpoint conversion (preserves the decoded ball rows)

`wubu_model_euclidparam_reparam(WuBuModel *m, int dir)` in
`src/wubu_model.c`, CLI `--euclidparam-to-ball` / `--euclidparam-to-z`
(require `--load <in> --save <out>`):

- `dir = +1` (`--euclidparam-to-ball`): the checkpoint stores raw `z` with the
  map active; materialise `p = phi(z)` into `tok_emb` / `lm_w` and clear the
  map flags, so the decoded ball rows are unchanged;
- `dir = -1` (`--euclidparam-to-z`): the checkpoint stores ball rows with the
  map off (e.g. a direct-ball control or a legacy checkpoint); recover
  `z = phi^{-1}(p)` via `wubu_ep_from_ball` and enable the map flags, so the
  decoded ball rows are unchanged;
- fail-closed (`-1`) when the stored flags do not match the requested
  direction, when tied embeddings disagree, or when `emb_unit_norm` overrides
  the embed map; rows past the tanh saturation edge clip to the boundary
  margin (the decoded point stays on-ball).

This is what lets the matched-token A/B start both arms from the same decoded
ball rows: the control is the `to-ball` export of the mapped arm's seed
checkpoint.

## Tests (deterministic, CPU)

`tests/test_wubu_euclidparam.c` (build: `make test_wubu_euclidparam`):
round trip (norm 0..10), saturation edge at `|z| = 1000`, huge `|z|`
(1e3..1e12) finite and strictly on-ball, JVP/VJP symmetry and finite-difference
check at `|z| = 0, 1, 10, 100, 1000`, `J(0)=0.5 I`, SGD geodesic descent,
float32 row helpers vs double.

`tests/test_euclidparam_model.c` (build: `make test_euclidparam_model`):
mapped arm vs a pre-mapped mirror arm (map off, `tok_emb`/`lm_w` rows replaced
by their mapped values) for loss equality and the chain-rule gradient identity
`g_z = J(z)^T g_p`; a live finite-difference check of one embedding component;
huge raw row (`|z|=1000`) finite + on-ball; the same mirror/chain check with
MTP (`mtp_steps=2`), patch (`patch_size=4`), patch local recurrence and
loop-embedding injection enabled; `emb_unit_norm` still increments
`wubu_model_io_clip_event_count()`; legacy checkpoint (KV-edited to drop the
EuclidParam keys) loads with both flags off while a fresh save round-trips;
the z -> ball -> z conversion round trip and both saved checkpoint forms
preserve the held-out loss (and a mapped z checkpoint is rejected by the
reverse direction, fail-closed).

## A/B (pending GPU)

Win threshold: mean paired per-domain BPC delta <= -0.008 with 95% CI upper < 0,
no domain worse than +0.010, max_bn2 < 0.95, no Pareto regression (matched
tokens, params, seed). Seeds 42/43/44, >= 2,000,000 tokens/seed,
`data/wubu_train.txt`, held-out `data/wubu_val.txt` plus a fixed FineWeb slice,
measured with `scripts/wubu_efficiency_pareto.py`. Both arms start from the
same decoded ball rows via the checkpoint conversion above (the control is the
`--euclidparam-to-ball` export of the mapped seed checkpoint). Exact command is
in `docs/NOW.md` under `## needs-gpu`. Until then this is a reparameterisation
with unmeasured BPC effect; the design stays enabled by the owner all-designs
order.
