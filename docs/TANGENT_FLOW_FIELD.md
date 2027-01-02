# Per-level low-rank tangent flow field

Status: implemented in the CPU forward/backward, the streaming inference
path (`outer_layer_stack_forward`) and the CUDA trainer, behind
`cfg.tangent_flow` / CLI `--tangent-flow` (`--no-tangent-flow`,
`--tangent-flow-identity`, `--tangent-flow-rank`, `--tangent-flow-gain`).
Default **ON** (`tangent_flow = 1`, rank `8`, gain `1.0`) per the 2026-12-31
all-designs-on order. GPU matched-token A/B is queued under `## needs-gpu`
in `docs/NOW.md` (this lane has no CUDA device).

## What it is (WuBu_Nesting 3.2.9)

A local flow field on the tangent space at the origin of each level,
`F_i(v) = v + MLP_i(v)`, applied inside the level processing immediately
before the inter-level transition (before the curvature transport and the
learned SO(d) nest rotation). The MLP is a bottleneck

```
z = W_down v + b_down          (rank r)
h = silu(z)
MLP(v) = W_up h + b_up
y = v + gain * MLP(v)
```

with `r << d` fixed by config, so the per-level parameter count is
`2*d*r + r + d` (matched by construction across arms) and the FLOPs are
`2*d*r*(2)` per token. `W_up` and `b_up` are zero-initialized, so the flow
starts as the exact identity map and learns deviations from it; `W_down` is a
small deterministic init so the gradient reaches both factors at step 1.

`tangent_flow = 2` is the matched-parameter identity control: the parameters
are allocated (same count, same layout) but the map is forced to the identity
in the forward and backward pass, exactly like `--nest-transition-identity`.

## Wiring

- `include/wubu_tangent_flow.h`, `src/wubu_tangent_flow.c`:
  `wubu_tangent_flow_param_count`, `wubu_tangent_flow_init`,
  `wubu_tangent_flow_forward`, `wubu_tangent_flow_backward` (C11, analytic
  backward; in-place safe; exact identity for `identity`/`gain==0`).
- `WuBuConfig.tangent_flow`, `tangent_flow_rank`, `tangent_flow_gain`;
  `WuBuModel.lo_tangent_flow` per-layer offset; weights are part of the
  regular parameter flat buffer and tensor manifest (`L<i>.tangent_flow`),
  serialized as the `tangent_flow`, `tangent_flow_rank`, `tangent_flow_gain`
  KV entries.
- `src/wubu_model.c` `seq_forward_backward_impl`: forward flow at every slot
  boundary (pre-flow state cached in `tf_pre`), mirrored backward after the
  transport backward; composes with Huginn and looped slots.
  `outer_layer_stack_forward` applies the same map on the streaming/eval path.
- `src/wubu_gpu_kernels.cu`: `wubu_t_tangent_flow_fwd_kernel` /
  `wubu_t_tangent_flow_bwd_kernel`, wired at the same layer boundaries with a
  device pre-flow buffer (`d_tf_pre`).
- CLI: `--tangent-flow`, `--no-tangent-flow`, `--tangent-flow-identity`,
  `--tangent-flow-rank N`, `--tangent-flow-gain F`.

## Own tests

`make test_tangent_flow` (gate EM):

- param count formula and rank clamp;
- init identity exact (`|y - v| < 1e-7`), `gain == 0` identity, in-place
  forward matches out-of-place;
- in-place backward aliasing: `dv` may alias `dy` (exercised at both live call
  sites) and must reproduce the out-of-place `dv`;
- adjoint identity `<J(x) a, dy> == <a, J(x)^T dy>` for a random direction `a`
  (`J(x)^T dy` is the backward `dv` output);
- central finite differences on every parameter (d=6 r=3, d=8 r=1, d=16 r=4);
- identity-flow matched control: same params, exact identity map, `dv == dy`,
  zero parameter gradient;
- model-level wiring: central finite differences of the live loss against the
  analytic gradient in each layer's `lo_tangent_flow` block (3-layer tiny
  model, transport + nest rotation on), covering the slot boundary, the
  pre-transport application order, the `p_prev` layer mapping and the `tf_pre`
  index; the final slot's flow block must receive exactly zero gradient;
- model-level identity control: `tangent_flow = 2` leaves the loss unchanged
  when the flow weights are perturbed and produces zero tangent flow gradients;
- CPU/CUDA kernel-math parity: the CUDA kernels and the host parity gate share
  the `wubu_kmath_tf_*` helpers in `src/wubu_gpu_kernel_math.h`; the test
  replays the kernel loop over those exact helpers and compares the pre-flow
  buffers (`dy` / `dv`) and parameter gradients against the C11 reference.
  The device launch itself is not executed on a CPU-only machine.

## Matched-token GPU A/B (needs-gpu)

Protocol: seeds 42/43/44, `>= 2,000,000 tokens/seed`, identical init and
optimizer per seed; arms differ ONLY in `--tangent-flow` vs
`--tangent-flow-identity` (both allocate the same parameter count).
Held-out per-domain BPC on `data/wubu_val.txt` and a fixed FineWeb slice,
plus the `scripts/wubu_efficiency_pareto.py` ledger (params, resident/disk
bytes, energy/token, latency/token). Win threshold: mean paired BPC delta
`<= -0.008`, 95% CI upper bound `< 0`, no domain worse than `+0.008`, `max_bn2
< 0.95`, no Pareto regression at matched active compute.
Runner: `scripts/wubu_tangent_flow_ab.py` (mirrors the nest-descriptor A/B
runner), which fails closed unless the train/val/domain paths exist. Exact
commands are in `docs/NOW.md` under `## needs-gpu`.

## Test-objective alignment (all-on ball-VAE)

The model-level finite-difference check scores the **training** objective
(`grad != NULL` in `wubu_seq_forward_backward`), not the deterministic eval
mean (`grad == NULL`). With the all-on ball-VAE bottleneck default
(`ball_vae_weight = 0.01`, `ball_vae_sigma = 0.05`) the training loss uses the
sampled latent, so comparing the analytic training gradient against the eval
loss gave a spurious mismatch (`loss 5.805939 vs 5.607298`); the mismatch is
the same one documented for the Lorentz mix/scale FD gate. The VAE noise seed
is derived from `m->step`, so the training objective is deterministic across
finite-difference probes.

The gate validates the objective on three independent axes instead of
comparing one call form against itself: (a) two fresh-scratch training-objective
probes agree (probe determinism), (b) with the sampled ball-VAE bottleneck
disabled (`ball_vae_weight = 0`) the gradient path and the forward-only eval
path return the same loss, and (c) with the bottleneck on the sampled training
objective differs from the eval mean, so the FD probe cannot fall back to the
eval mean. The downstream FD gradient comparison is the actual analytic-vs-
probe alignment check. Gate passes: `PASS model_wiring`.

