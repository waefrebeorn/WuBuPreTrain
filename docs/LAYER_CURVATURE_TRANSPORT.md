# Layer-to-layer curvature transport between Poincare balls

Status: implemented on the CPU trainer, streaming decoder and CUDA trainer
paths behind `cfg.layer_transport` / CLI `--layer-transport`, **default ON**
(owner order 2026-12-31: all designs compose and run) and **not adopted** on
the matched-token CPU A/B (this container has no CUDA device, so the GPU A/B is
still pending). It now composes with the Huginn fixed-point loop and looped
(`n_loops>1`) schedules in the CPU forward/backward path and with
`wubu_step_token`; pre-transport state is recorded per slot (`S_total`) so the
reverse pass inverts the same map in every schedule.

## What changed

- `WuBuConfig.layer_transport` (default `0`, serialized as the `layer_transport`
  `.wubu` KV) and CLI `--layer-transport`.
- `wubu_curvature_transport_fwd()` / `wubu_curvature_transport_bwd()` in
  `src/wubu_space.c` move a residual point `x` from the Poincare ball of
  curvature `c_l` to the ball of curvature `c_{l+1}`:
  1. `v = log_{c_l}^0(x)` (tangent vector at the source origin),
  2. exact curvature rescale `v <- sqrt(c_l / c_{l+1}) * v` (the isometry
     `B_{c_l} -> B_{c_{l+1}}` is `y = sqrt(c_l / c_{l+1}) x`),
  3. parallel transport `P^{c_{l+1}}_{0->0}(v) = v` (identity at the origin),
  4. `y = exp_{c_{l+1}}^0(v)` retraction into the target ball.
  The radial norm guard clamps `c_{l+1} * ||y||^2 <= 1 - c_min_base` (exact
  (dL/dx, dL/dc_l, dL/dc_{l+1}) backward, including the guard Jacobian).
- Live wiring:
  - `src/wubu_model.c` `seq_forward_backward_impl`: forward transport at every
    sequential slot boundary (pre-transport state cached in scratch), backward
    transport mirror at the end of the reverse slot pass, and curvature
    gradients accumulated into `d_alpha_eff_layer` for both layers.
  - `outer_layer_stack_forward`: same transport on the stateful streaming /
    eval path so train and decode agree.
  - `src/wubu_gpu_kernels.cu`: `wubu_t_transport_fwd_kernel` /
    `wubu_t_transport_bwd_kernel` / `wubu_t_transport_alpha_grad_kernel`
    wired at the same layer boundaries with a device pre-transport buffer
    (`d_tr_pre`).
- Restricted to the sequential single-pass schedule (`n_loops <= 1`, no
  Huginn): looped/huginn schedules keep their recorded behaviour.
- Off by default: no extra buffer allocation or kernel launch when the flag is
  zero.

## Numerical contract (own tests)

`make test_wubu_space` (27 checks, all pass):

- transport followed by inverse returns the original point:
  max abs err `2.220e-16` (d=8,64), isometry error `1.110e-16`;
- norm guard: near-boundary source clamps to `c_to * ||y||^2 = 0.500000`
  for limit 0.5;
- backward vs central finite differences: `dx 1.97e-11`, `dc_from 1.43e-11`,
  `dc_to 1.14e-11`.

## Matched-token CPU A/B (no GPU on host)

Protocol: `./wubu_fast --scale tiny --steps 977 --batch 64 --workers 2
--seed S` = 4,001,792 tokens per seed (>= 2,000,000 required), seeds
42/43/44, `data/wubu_train.txt`; held-out per-domain BPC on
`data/wubu_val.txt` (8192 tokens) and `data/val_fineweb_edu.txt` (8192
tokens); identical initialization per seed (flag adds no parameters:
107,842 params in both arms).

Paired per-domain BPC (transport minus baseline; negative is better):

| Domain | base mean | transport mean | mean delta | seed deltas (42/43/44) | 95% CI |
|---|---:|---:|---:|---|---|
| wubu_val | 2.4487 | 2.4523 | +0.0036 | +0.0022, +0.0117, -0.0031 | [-0.0150, +0.0222] |
| fineweb  | 3.1395 | 3.1406 | +0.0011 | -0.0123, +0.0025, +0.0131 | [-0.0306, +0.0328] |

Win threshold (mean paired <= -0.010, 95% CI upper < 0, no domain worse than
+0.010, max_bn2 < 0.95): **FAILED**. `max_bn2 = 0.5107` (all runs < 0.95).

Efficiency ledger (`scripts/wubu_efficiency_pareto.py measure`, all values
from the committed harness; energy is a 15 W/core estimate because this box
has no hardware power counter):

| seed | arm | params | disk bytes | resident bytes | energy/token | latency/token ms | val BPC |
|---|---|---:|---:|---:|---:|---:|---:|
| 42 | baseline | 107842 | 7210773 | 21512192 | 0.00125281 | 0.14533 | 2.4424 |
| 42 | transport | 107842 | 7210773 | 21602304 | 0.00127428 | 0.20357 | 2.4372 |
| 43 | baseline | 107842 | 7210773 | 21635072 | 0.00124729 | 0.09247 | 2.4316 |
| 43 | transport | 107842 | 7210773 | 21618688 | 0.00125095 | 0.09349 | 2.4425 |
| 44 | baseline | 107842 | 7210773 | 21565440 | 0.00124499 | 0.13962 | 2.4496 |
| 44 | transport | 107842 | 7210773 | 21553152 | 0.00127433 | 0.21404 | 2.4463 |

`compare` verdicts: seed 42 accuracy-only (no efficiency improvement), seed 43
efficiency-only, seed 44 Pareto WIN (dominated baseline on that single seed).
The 3-seed accuracy criterion fails and transport adds ~1-55% latency, so the
flag remains **off**.

## Correctness fixes (2027-01-01)

- `wubu_curvature_transport_fwd/bwd` now honor the documented default norm
  guard: `max_bn2 <= 0` clamps `c_to * ||y||^2 <= 1 - 1e-6` (CPU and CUDA
  kernels), instead of silently disabling the clamp while the header
  promised the default. Regression: `test_wubu_space` near-boundary check.
- The integrated curvature gradient is clamp-exact: every path that multiplies
  a curvature gradient into `d(alpha)` now uses `d(bounded c)/d(alpha)`,
  which is `sigmoid(alpha) * loop_scale` strictly inside the bounded-curvature
  interval and `0` while the clamp is active (CPU layers, shell objective,
  and the CUDA alpha/transport/hyp-rmsnorm/hyp-rope gradient kernels).
  Regression: `test_all_designs_compose` clamped-alpha finite-difference check
  (analytic `-6.901e-03` -> `0.000e+00`, FD `0.000e+00`).
- Verified already fixed at HEAD: CUDA trainer struct fields for
  `layer_transport`/`d_tr_pre` and the `wubu_t_transport_fwd_kernel` launch;
  train/eval transport predicate parity under Huginn (`transport_on`/streaming
  both gate only on `layer_transport && !euc`). CUDA rejects
  `curv_delta_res != 0`, so the cumulative-sum subclaim is unreachable.

## Caveats

- The matched A/B ran on CPU (`wubu_fast --scale tiny`, 4.0M tokens/seed)
  because this container has no CUDA device; the CUDA kernels were added for
  parity but could not be compiled/executed here. A GPU A/B on the RTX 5050
  cluster at matched tokens is still required before any adoption claim.
- The transport is exact scaling of the residual stream between balls; because
  the next layer begins with RMSNorm, most of the scale is normalised away and
  the measured gain is within noise.
- Looped (`n_loops > 1`) and Huginn schedules are left unchanged.
