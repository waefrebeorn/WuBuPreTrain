# Curvature-aware Poincare RMSNorm and Riemannian per-head RoPE

Status: implemented and wired live behind `--hyp-rmsnorm` and `--hyp-rope`,
**off by default**; the matched-token GPU A/B below did not clear the G1 win
threshold, so neither arm is enabled. Math gap map item 4 of
[`docs/MATH_GAP_MAP.md`](MATH_GAP_MAP.md).

## What was added

Config flags (`WuBuConfig`, serialized in the `.wubu` KV block):

- `hyp_rmsnorm` / `--hyp-rmsnorm`: replaces Euclidean RMSNorm at the layer
  input/output and final norm (`ln1`, `ln2`, attention norm on the MLA path,
  `ln_f`) with a curvature-aware Poincare RMSNorm.
- `hyp_rope` / `--hyp-rope`: replaces the Euclidean rotary transform on the
  per-head transition vector at every layer with a curvature-aware Riemannian
  rotation. Both are off by default; the default path is bit-identical.

### Poincare conformal RMSNorm

On the ball of curvature `c` the metric is `g_x = lambda_c(x)^2 g_E` with
`lambda_c(x) = 2 / (1 - c||x||^2)`. The constant 2 cancels in RMS
normalization, so the live conformal scale is

```
g = 1 / (1 - s),   s = qmax * tanh(c * mean(x^2) / qmax)
y_j = w_j * g * x_j / sqrt(g^2 * mean(x^2) + eps)
```

`qmax = wubu_ball_norm_limit(cfg)` is the config-derived ball radius bound
(`1 - eff_c_min_base`), so no manifold constant is baked in. The `tanh` keeps
`s` strictly inside `[0, qmax)`: `g` is bounded and differentiable for every
`c > 0`, and `c = 0` collapses to exact Euclidean RMSNorm. The backward pass
propagates the full gradient to `x`, `w` and to the learned layer curvature
`c` (`d_alpha_c`/`d_alpha_c_head`).

### Riemannian per-head RoPE

Each head `h` at token position `p` is rotated by

```
r_h = c * mean_j u_hj^2
g_h = 1 / (1 - qmax * tanh(r_h / qmax))
theta_j = p * freq_j * g_h
```

so the rotary phase is the token's metric-rescaled (geodesic) position rather
than its raw Euclidean index; `freq_j` keeps the existing RoPE/YaRN frequency
table. `g_h` depends only on the head norm, which the rotation preserves, so
the transform is exactly invertible (round-trip error < 1e-5) and
`hyp_rope_rotate_inplace` has an exact VJP (including `dtheta/du`) used by the
backward pass.

### Wiring

- CPU: `src/wubu_model.c` (`hyp_rmsnorm_fwd`/`_bwd`, `hyp_rope_rotate_inplace`,
  `hyp_rope_backward_inplace`) reachable from `seq_forward_backward_impl`
  (train + grad), `outer_layer_stack_forward` and `wubu_step_token`
  (inference). Public test hooks: `wubu_hyp_rmsnorm_{fwd,bwd}_f32`,
  `wubu_hyp_rope_{fwd,bwd}_f32`.
- CUDA: `src/wubu_gpu_kernels.cu` adds
  `wubu_t_hyp_rmsnorm_{fwd,bwd}_kernel`, `wubu_t_hyp_rope_{fwd,bwd}_kernel`
  and wires them into the device-resident trainer (incl. curvature-gradient
  accumulation into `lo_alpha_c`).
- Checkpoints: both flags are written as `hyp_rmsnorm` / `hyp_rope` KV entries
  and folded into the config fingerprint when non-zero. Loading an old
  checkpoint that lacks these fields while requesting either flag fails closed
  (`wubu_load_from_buffer` returns `-7`) instead of silently running a
  different forward pass; values > 1 are rejected (`-4`).
- Tests: `tests/test_wubu_hyp_geom.c` (central-difference checks on `dx`, `dw`,
  `dc`, rope `du`; `c=0` Euclidean equivalence; boundedness; inverse
  round-trip; model wiring; checkpoint flag round-trip) — 15/15 pass.

## Matched-token GPU A/B (2026-12-31)

Protocol: Tesla T4 (Colab), CUDA backend; `--scale base` (659,844 params, 4L,
d=128, H=16, ff=256, ctx=128); 977 steps x batch 16 x ctx 128 = **2,000,896
tokens** per run; seeds **42/43/44**; identical initialization per seed.
Train corpus `wubu_train.txt` (8,420,515 B, shared corpus). Held-out sets:
`wubu_val.txt` (443,187 B) and FineWeb-EDU val (65,809 B), both reported
per-domain and pooled.

| Arm | Seed | Overall BPC | wubu BPC | fineweb BPC | max_bn2 | T4 tok/s |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 42 | 2.3361 | 2.2660 | 3.9017 | 0.7073 | 99923 |
| baseline | 43 | 2.3412 | 2.2771 | 3.8856 | 0.7125 | 100057 |
| baseline | 44 | 2.2846 | 2.2266 | 3.8569 | 0.6929 | 100094 |
| hyp_norm | 42 | 2.3361 | 2.2660 | 3.9017 | 0.7073 | 87420 |
| hyp_norm | 43 | 2.3398 | 2.2756 | 3.8827 | 0.7146 | 86942 |
| hyp_norm | 44 | 2.2847 | 2.2266 | 3.8567 | 0.6928 | 87087 |
| hyp_norm_rope | 42 | 4.5086 | 4.4019 | 5.3236 | 0.7375 | 89045 |
| hyp_norm_rope | 43 | 3.9317 | 3.9128 | 5.2495 | 0.7225 | 89525 |
| hyp_norm_rope | 44 | 4.4174 | 4.3448 | 5.1737 | 0.7409 | 89074 |

Paired deltas (arm - baseline, paired by seed):

| Arm | Overall delta (seeds 42/43/44) | Mean | 95% CI (t, df=2) | wubu mean | fineweb mean |
|---|---|---:|---|---:|---:|
| hyp_norm | 0.0000 / -0.0014 / +0.0001 | **-0.0004** | [-0.0025, +0.0017] | -0.0005 | -0.0010 |
| hyp_norm_rope | +2.1725 / +1.5905 / +2.1328 | **+1.9653** | [+1.1574, +2.7731] | +1.9633 | +1.3675 |

Win threshold (mean paired BPC <= -0.010 norm, <= -0.015 combined, 95% CI
upper bound < 0, no domain worse than +0.010, max_bn2 < 0.95, no Pareto
regression):

- `hyp_norm`: mean -0.0004 (needs <= -0.010), CI upper +0.0017 -> **fail**.
  Worst domain delta is 0.0000, max_bn2 0.7146 < 0.95 -> those gates pass.
  T4 training throughput drops ~13% (99.9k -> 87.2k tok/s), so this arm is
  dominated by the baseline on the training efficiency axis.
- `hyp_norm_rope`: mean +1.9653, CI upper +2.7731 -> **fail** (worse on every
  domain and seed).
- Pareto (`scripts/wubu_efficiency_pareto.py compare`, one record per
  checkpoint: params 659,844, resident 24,920,064 B, disk footprint
  12,379,044 B): seeds 43/44 show no dominance for `hyp_norm`; seed 42 shows an
  efficiency-only win driven by CPU measurement noise, not a consistent Pareto
  win. `hyp_norm_rope` is dominated by baseline on seed 44 and efficiency-only
  elsewhere. **No Pareto win.**

## Conclusion

Not adopted: both flags stay **off by default**. `hyp_rmsnorm` is an accuracy
tie at this budget and costs ~13% training throughput; `hyp_rope` is strongly
negative. The implementation, CUDA kernels, checkpoint metadata and
fail-closed old-checkpoint rejection remain in the tree behind the flags.

## Reproduce

```bash
# local correctness checks
make test_wubu_hyp_geom && ./test_wubu_hyp_geom

# matched-token A/B (run on the CUDA node; writes results + Pareto records)
python3 scripts/wubu_hyp_geom_ab.py \
  --train data/wubu_train.txt --val data/wubu_val.txt \
  --domain wubu=data/wubu_val.txt --domain fineweb=val_fineweb_edu.txt \
  --seeds 42,43,44 --tokens 2000000 --batch 16 --gpu-backend cuda \
  --steps 977 --out checkpoints/hyp_geom_ab/results.json --pareto
python3 scripts/wubu_efficiency_pareto.py compare \
  checkpoints/hyp_geom_ab/baseline.s42.pareto.json \
  checkpoints/hyp_geom_ab/hyp_norm.s42.pareto.json --baseline 0
```
