# Ball flow matching auxiliary objective

Status: WIRED, default ON (`ball_flow_weight = 0.02`, `ball_flow_steps = 4`,
`ball_flow_noise = 0.05`). CPU and CUDA trainer paths both consume the same
`WuBuConfig` fields; the inference path is unchanged. The velocity head
(`W [D*D]`, `b [D]`, `wt [D]`) is always allocated so matched `--ball-flow-weight 0`
controls have identical parameter counts.

## Contract

Implements the `WuBuMath` `test_wubu_flow_matching.c` contract in C11
(`src/wubu_space.c`) and CUDA (`src/wubu_gpu_kernels.cu`):

- Geodesic interpolation `mu_t = exp_{x0}(t log_{x0}(x1))` with exact
  endpoints and every intermediate point strictly inside the Poincare ball.
- Constant-speed target velocity `v_t = log_{mu_t}(x1) / (1 - t)`, which is
  tangent at `mu_t` (Lorentz residual `L(p, v) = 0`).
- Learned low-rank velocity network (`v_pred = W mu_t + b + wt * t`) over the
  final hidden state projection into the ball.
- On-manifold Heun integration (predict with `exp_x`, evaluate, parallel
  transport the second tangent back, average, re-project with `exp_x`).
- Tangent Gaussian noise mapped through `exp_x`, so noised latents stay
  on-ball.

## Live trainer wiring

The auxiliary loss is added to the training loss in
`seq_forward_backward_impl` only when `grad_accum != NULL` (eval/inference
untouched) and `ball_flow_weight > 0`:

- `--ball-flow-weight F` (0 disables; default `0.02`)
- `--ball-flow-steps N` (default `4`; used by the live Heun rollout in CPU and CUDA)
- `--ball-flow-noise F` (default `0.05`)

Each training sample perturbs the projected hidden state with tangent noise,
predicts the velocity at the geodesic point `mu_t`, and integrates the learned
velocity field from `(mu_t, t)` to the clean target with `ball_flow_steps` Heun
steps. The loss combines the velocity-match term and the Heun endpoint error.
The hidden-state and velocity-head gradients are the exact reverse-mode
derivative of that declared loss (including `d mu / d x1` and `d v_t / d x1`),
finite-difference checked in `tests/test_ball_flow_matching.c`. CPU seeds from
`m->step`; CUDA seeds from `tr->adam_step` with the same formula. CUDA ball-flow
is disabled if `D > 256` (the device stack bound).

## Deterministic gates

`tests/test_ball_flow_matching.c` (Gate EF, `make test_ball_flow_matching`):

- target velocity tangent (`max |L(p, v)| < 1e-9`)
- rollout on the ball with zero off-manifold steps (`off <= 1e-9`)
- tangent noise stays inside the ball and grows with sigma
- hidden-state and velocity-network gradients match central finite differences
- `ball_flow_steps` changes the live loss and hidden-state gradient
- training the velocity network and a hidden-state gradient step reduce loss

## Honest A/B status

No GPU is available in this worktree. The matched-token A/B (seeds 42/43/44,
2,097,152 tokens/seed, `data/wubu_val.txt` + fixed FineWeb slice, per-domain
BPC + efficiency Pareto) is queued under `## needs-gpu` in `docs/NOW.md`.
Until it runs, no quality or Pareto claim is made.
