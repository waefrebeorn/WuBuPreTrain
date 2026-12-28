# NeMo SLERM Lane 1 — Riemannian Muon, Automodel Shell Sharding & Run Harness (Gate AM)

Pure C11 reimplementation of NVIDIA-NeMo `Emerging-Optimizers` + `Automodel` +
`Nemotron` + `Run` + `FW-CI-templates` on nested Poincaré balls `B_{c_i}^{d_i}`.

Owned files:

| File | Role |
|---|---|
| `include/wubu_nemo_opt.h` | Public API: Riemannian Muon config/state, Automodel sharding, Run manifest, `.wubu` named-tensor optimizer state, training driver |
| `src/wubu_nemo_opt.c` | Implementation (C11, no manifold constants) |
| `tests/test_nemo_opt.c` | Gate AM anti-LARP tests |
| `tests/test_nemo_opt_ns_scale.c` | Strict Newton-Schulz scale-invariance regression (default `ns_eps`) |
| `docs/NEMO_RIEMANN_OPT.md` | This document |

Wired anchors: `Makefile` (`nemo_opt` suite + `src/wubu_nemo_opt.c` in `wubu` /
`wubu_fast`), `src/wubu_main.c` (`--nemo-opt` driver and metrics),
`scripts/wubu_regression_eval.sh` (Gate `AM`), `scripts/check_all_headers.sh`
(header + gate manifest).

## 1. Riemannian Muon step (`wubu_nemo_muon_step`)

For a matrix parameter block `X` interpreted as a point of `B_c^{rows×cols}`:

1. Validate finiteness of `X`, the Euclidean gradient and the momentum (NaN/Inf
   is rejected loudly with `-3`, never silently zeroed).
2. Project `X` to the configured interior margin (`wubu_riem_project`).
3. Decompose every Euclidean gradient component via `WuBuHoloGrad`
   (`g = q·2π + r`, `r ∈ (-π, π]`, integer winding `q`), optionally damping the
   winding with `holo_winding_keep ∈ [0,1]` (`1.0` is lossless).
4. `wubu_hclip_tangent(c, x, g_E, n, max_tangent_norm)` — conformal hyperbolic
   clip on the Euclidean gradient.
5. Project to the Riemannian tangent space: `g_R = g_E / λ_c(x)²`
   (`wubu_riem_conformal`), then `wubu_riem_clip_tangent`.
6. Nesterov momentum with exact parallel transport: the previous momentum is
   transported from the previous point to `x` along the geodesic, blended with
   `g_R`, and the Nesterov lookahead direction is formed.
7. Transport the direction to the origin tangent space `T_0 B_c^n`, run
   configurable-iteration Newton-Schulz polar orthogonalization, scale by
   `lr · spectral_scale / ‖U‖_σ`, transport the update back to `T_x B_c^n`.
8. Clip the tangent update, retract with the exact `exp_x` map (`wubu_riem_exp_map`),
   project to the margin, and enforce the hard *interior closure* gate
   `c·‖x_new‖² < ball_closure_max`. A retraction that escapes the closure is
   rejected with `-4` and leaves both `X` and the optimizer state untouched.
9. Transport the momentum to `x_new`; optionally apply decoupled geodesic
   weight decay; commit.

All of `beta1`, `eps`, `max_tangent_norm`, `ball_margin`, `ball_closure_max`,
`spectral_scale`, the Newton-Schulz iteration count and coefficients, the
HolóGrad winding retention, and `weight_decay` are fields of
`WuBuNemoMuonCfg`. There is no `#define` manifold constant in the module.

### Newton-Schulz coefficients

The classical cubic Newton-Schulz polar iteration
`a = 1.5, b = -0.5, c = 0.0` is the default (`ns_steps = 12` in the config
default) because it converges to the exact polar factor. The Muon quintic
`a = 3.4445, b = -4.7750, c = 2.0315` is accepted via config but is an
*approximate* polar map (it does not reduce `‖UᵀU − I‖_F` below `1e-3` under
repeated composition); any caller that needs strict orthogonality should use the
cubic coefficients or more iterations.

### Newton-Schulz epsilon and scale invariance

`ns_eps` is a **pure divide-by-zero floor**, not a normalizer term. The prelude
normalizes an input with `‖G‖_F > ns_eps` by its exact Frobenius norm
(`1/‖G‖_F`), so the polar map is scale-invariant: `NS(s·G) == NS(G)` for any
`s > 0`. Inputs with `‖G‖_F <= ns_eps` are a documented no-op (returned
unchanged) rather than a silently non-orthogonal matrix. The default
`ns_eps = 1e-15` matches the fix for
[NeMo Emerging-Optimizers #229](https://github.com/NVIDIA-NeMo/Emerging-Optimizers/issues/229)
(the old `1e-7` default plus a `1/(‖G‖_F + eps)` denominator pushed small-norm
blocks out of the iteration's tuned singularity band and silently cancelled
their orthogonalization).

Regression: `./test_nemo_opt_ns_scale` (Makefile suite `nemo_opt_ns_scale`)
requires `‖UᵀU − I‖_F < 1e-6` and a scale-invariant polar factor
(`max|NS(s·G) − NS(G)| < 1e-9`) for input norms `1 .. 1e-12`, plus Muon-step
invariance under positive gradient rescaling. Measured on this host: worst
residual `9.32e-16` (was `2.83`), worst polar-factor diff `7.77e-16` (was
`0.659`), Muon step diff `1.14e-15` (was `1.50e-2`).

## 2. Automodel atomic shell sharding & Run manifest

* `wubu_nemo_automodel_*` assigns each named tensor **wholly** (no split) to one
  deterministic `(shard, shell)` via FNV-1a over `seed|name`. Shell curvature is
  a configured geometric ladder `c_min · c_ratio^shell`, clamped to `c_max`.
  Duplicate tensor names are rejected.
* The sharding manifest is sorted by tensor name and written with the same
  temp-file + `rename` atomic write path used by the Run manifest.
* `WuBuNemoRunManifest` emits deterministic JSON (fixed key order, `%.17g`
  floats) containing `seed`, `step`, `tokens_seen`, model/corpus fingerprints,
  optimizer name, learning rates, curvature, batch size and shard count.

## 3. Warm-start `.wubu` named-tensor optimizer state

`wubu_nemo_state_save` / `wubu_nemo_state_load` write a self-describing
container:

```
"WUBUNEMO" | seed u64 | step u64 | beta1 f64 | lr f64 | closure f64
           | spectral f64 | n_tensors u32 | reserved u32 | curvature f64
per tensor: name[64] | rank u32 | reserved u32 | shape[2] u64 | n_elems u64
            | per-tensor FNV-1a u64 | raw f64 data
trailing: total FNV-1a u64
```

`wubu_nemo_muon_state_save` stores `muon.mom` and `muon.point` (the previous
point used for geodesic transport) so a reloaded state continues the exact same
trajectory. A flipped payload byte fails the checksum (fixture-tested).

## 4. Real `wubu_fast` wiring

* `--opt-mode riemann-muon` keeps using the existing in-model Riemannian Muon
  path in `wubu_model.c`.
* `--nemo-opt` runs the Lane-1 driver `wubu_nemo_train_model` inside `wubu_fast`:
  real corpus bytes -> `wubu_seq_forward_backward` -> tangent-space Muon on the
  six per-layer matrix blocks (AdamW on embeddings/norms/biases/curvatures) ->
  `wubu_eval_bytes_ex` BPC. Related flags: `--nemo-lr`, `--nemo-curvature`,
  `--nemo-target-bn2`, `--nemo-ns-steps`, `--nemo-max-tangent`, `--nemo-margin`,
  `--nemo-closure`, `--nemo-no-holo`, `--nemo-adam-baseline`,
  `--nemo-manifest <run.json>`.

```bash
./wubu_fast --nemo-opt --train docs/NEMO_WUBU_SLERM_BLUEPRINT.md \
  --val docs/NEMO_WUBU_SLERM_BLUEPRINT.md --scale tiny --steps 24 --batch 2 \
  --seed 42 --nemo-lr 0.03 --nemo-manifest /tmp/nemo_run.json
# [WuBu nemo-opt] mode=riemann-muon steps=24 tokens=3072 bpc=8.2188->4.9897
#   max_bn2=0.2039 skipped=0 lr=0.03 curvature=0.00309586 ns_steps=12
```

## 5. Measured Gate AM numbers (this worktree)

`./test_nemo_opt` (default Gate AM: `--steps 24 --seed 4242`):

| Metric | Value |
|---|---|
| Finite-difference transport/retraction rel err | `1.677318e-11` |
| Newton-Schulz `‖UᵀU − I‖_F` (12×12, 16 iters, cubic) | `1.031443e-15` |
| Muon quadratic loss (200 steps) | `0.357418 -> 0.007367` |
| Muon quadratic `max_bn2` | `0.024156` |
| Real-corpus BPC (Riemannian Muon, 24 steps / 768 tokens) | `8.077721 -> 5.458451` |
| Real-corpus BPC (compute-matched AdamW baseline) | `8.077721 -> 5.408413` |
| Interior closure `max_bn2` (real corpus) | `0.208900` |
| Planted fixtures | NaN `-3`, Inf `-3`, escaping retraction `-4`, validator rejects |
| `.wubu` warm-start round-trip | exact continuation (err `0`) |

`./test_nemo_opt --steps 64 --seed 4242` (same corpus split, 2048 tokens):

| Optimizer | BPC |
|---|---|
| Riemannian Muon | `8.077721 -> 4.836207` |
| AdamW baseline | `8.077721 -> 5.231294` |
| Muon `max_bn2` | `0.239366` |

`wubu_fast --nemo-opt` on `docs/NEMO_WUBU_SLERM_BLUEPRINT.md` (`--scale tiny`,
seed 42, batch 2):

| Run | Steps | BPC |
|---|---|---|
| `--nemo-opt` (Riemannian Muon) | 12 | `8.2188 -> 5.3477` |
| `--nemo-opt --nemo-adam-baseline` | 12 | `8.2188 -> 5.4782` |
| `--nemo-opt` (Riemannian Muon) | 24 | `8.2188 -> 4.9897` |
| `--opt-mode riemann-muon` (existing model path) | 8 | best val `6.3992` BPC |

Gate AM thresholds are configurable in `scripts/wubu_regression_eval.sh`
(`gate_am_steps`, `gate_am_seed`, `gate_am_fd_tol`, `gate_am_ortho_tol`,
`gate_am_bn2_max`, `gate_am_min_bpc_drop`).

## 6. Honest caveats

* All head-to-head numbers are on a deliberately tiny model (`d_model=32`,
  1 layer, `ctx_len=16`, 1-2 seeds) and a small slice of repository Markdown;
  they prove the optimizer is wired and learning, not that Riemannian Muon
  dominates AdamW. At 24 steps the compute-matched AdamW baseline is slightly
  better (`5.408` vs `5.458` BPC); at 64 steps Muon is better (`4.836` vs
  `5.231`). Results are seed- and step-budget-sensitive.
* The `--nemo-opt` driver orthogonalizes the six per-layer FFN blocks
  (`w_in`, `w_decay`, `w_out`, `w_gate`, `w_up`, `w_down`). Attention `w_q/k/v/o`
  blocks are only orthogonalized through the existing `--opt-mode riemann-muon`
  model path, not yet in `wubu_nemo_train_model`.
* Automodel sharding is deterministic static placement plus atomic manifest
  emission; it is not a distributed runtime with cross-node gradient all-reduce
  (the existing `--dist-*` hive path remains separate).
* The `.wubu` optimizer-state container is a dedicated named-double-tensor
  format (with FNV-1a checksums), not the full model checkpoint `.wubu` layout;
  it is warm-start compatible for the Muon momentum/point pair only.
* The finite-difference check validates the shared Poincaré exp/log/transport
  primitives (geodesic velocity vs parallel transport and tangent-norm
  preservation); it is not an end-to-end gradient check of the model loss.
