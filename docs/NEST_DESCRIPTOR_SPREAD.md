# Learnable level descriptor `ld_i` and spread `sigma_i` (default ON)

> **Owner order 2026-12-31 (all designs ON):** `cfg.nest_descriptor = 1` by
> default in `wubu_preset()`. The matched-token A/B below is honest evidence,
> not a keep/drop gate. `--nest-descriptor-control` (mode 2) is the
> matched-parameter control (zero descriptor, constant sigma = 1).

Implements `WuBu_Nesting.md` 3.2.7 (learnable level descriptor vector `ld_i`),
3.2.8 (learnable positive spread scalar `sigma_i`) and the transformed
descriptor path `ld_{i+1} = T-tilde_i(R_i(ld_i))` feeding level `i+1`.

## Parameterisation (`include/wubu_nest_desc.h`, `src/wubu_nest_desc.c`)

One block per level (layer), size `2*d^2 + 4*d + 1`:

| Slice | Size | Meaning |
|---|---|---|
| `ldparam` | `d` | learned level descriptor `ld_i` (tangent vector) |
| `sigma_raw` | 1 | `sigma_i = softplus(sigma_raw) > 0` (init 1.0) |
| `map_w`, `map_b` | `d*d`, `d` | bounded map `T-tilde_i(x) = tanh(map_w x + map_b)` |
| `proj_w`, `proj_b` | `d*(d+1)`, `d` | learned projection `ctx = proj_w [ld_in ; sigma_i] + proj_b` |

Per transition `s -> s+1` (the slot's layer owns the block):

1. `ld_rot = R_i(ldparam)` using the existing learned `SO(d)` `nest_rot`
   transition (`--nest-transition`); identity when that flag is off.
2. `ld_in = T-tilde_i(ld_rot)` (`tanh` map), `sigma_i = softplus(sigma_raw)`.
3. `ctx = proj_w * [ld_in ; sigma_i] + proj_b`, added to every token row of
   the next level's hidden state (additive context with a learned projection).
4. `sigma_i` is passed as the source-level spread into the next level's
   existing tangent lift: the Poincare recurrence tangent beta is scaled by
   `sigma_i` (`inv_us = 1/sqrt(1 + c_h * beta * sigma_i * ||u||^2)`).

Init is an exact identity: `ldparam = 0`, `map_w = map_b = proj_w = proj_b = 0`,
`sigma_raw = log(e - 1)` so `sigma_i = 1`. The forward pass is therefore
numerically identical to the model without the design on the first step. In the
backward pass the first step already receives gradient on the projection bias
`proj_b` **and** on `sigma_raw` (the tangent-lift term
`d_tbeta * tangent_beta_base * sigmoid'(sigma_raw)` is non-zero for every level
after the first); `ldparam`, `map_w/map_b` and `proj_w` are still zero-gradient
at the identity init.

## Live wiring (CPU + CUDA, forward + backward)

- Config: `WuBuConfig.nest_descriptor` (`0` off, `1` on, `2` matched-parameter
  control); CLI `--nest-descriptor`, `--nest-descriptor-control`,
  `--no-nest-descriptor`. Checkpoint KV `nest_descriptor` plus per-layer tensor
  `L<n>.nest_desc`; older checkpoints without the KV load with the design off.
- CPU batch trainer `seq_forward_backward_impl`: context add after the slot's
  nest rotation, σ scaling in the ball recurrence tangent lift, and both
  backward paths (descriptor map/projection + σ via the tangent lift).
- Single-token live path `wubu_step_token`: same context add + σ tangent lift.
- CUDA trainer (`src/wubu_gpu_kernels.cu`): `wubu_t_nest_desc_fwd_kernel`,
  `wubu_t_nest_desc_add_kernel`, `wubu_t_nest_desc_dctx_kernel`,
  `wubu_t_nest_desc_bwd_kernel`, `wubu_t_nest_desc_sig_grad_kernel`; the ball
  fwd/bwd kernels take an optional per-level sigma pointer and accumulate
  `d_sigma` into the level's `sigma_raw` gradient. Inside
  `wubu_t_nest_desc_bwd_kernel` the per-thread `d_sigma` partials are reduced
  across the block (`wubu_t_block_sum`) before the softplus' and the single
  `g_sig[0]` write, mirroring the CPU double accumulator.
- Control mode (`nest_descriptor == 2`) hard-pins `sigma = 1` and clears the
  descriptor context, so **both** CPU and CUDA leave the `sigma_raw` gradient
  at zero (CPU: `desc_on && s > 0 && !desc_ctl`; CUDA: `nest_desc_ctl` skips
  `wubu_t_nest_desc_sig_grad_kernel` and the descriptor backward block).
- `wubu_config_enable_all_designs` enables it on checkpoint migration.
- Gate **EH** (`tests/test_nest_desc.c`) covers the standalone module (init
  identity, sigma positivity, finite-difference parity of every parameter and
  of `ld_rot`) plus the wired CPU path: sigma reaches the tangent lift, control
  mode leaves `sigma_raw` gradient at zero, and the embedding/checkpoint KV
  round-trips (`nest_descriptor` KV + per-layer `nest_desc` slice). It also
  asserts the CUDA backward kernel reduces `d_sigma` across the block instead
  of writing a thread-local partial.

## Matched-token A/B (queued on the GPU host)

The A/B needs real training (3 seeds × ≥2,000,000 tokens/seed) and is queued
under `## needs-gpu` in `docs/NOW.md`; this swarm lane does not train. Command:

```bash
python3 scripts/wubu_nest_desc_ab.py \
  --train data/wubu_train.txt --val data/wubu_val.txt \
  --domain wubu=data/wubu_val.txt --domain fineweb=val_fineweb_edu.txt \
  --seeds 42,43,44 --tokens 2000000 --batch 16 --gpu-backend cuda \
  --out checkpoints/nest_desc_ab/results.json --pareto
```

Win threshold (reported, not gating): mean paired BPC ≤ -0.006, 95% CI upper
bound < 0, no domain worse than +0.008 BPC, `max_bn2 < 0.95` and
parameter-normalized Pareto non-regression against the matched-parameter
control.

## Status

- Gate EH: PASS (finite-difference gradient parity over d=4..64, sigma
  positivity, exact identity init).
- CPU build/test: `make -j2 wubu-fast` green; checkpoint save/eval round-trip
  green (descriptor on = control parameter count, off = fewer parameters).
- GPU A/B: **unmeasured** (queued in `docs/NOW.md` `## needs-gpu`).
