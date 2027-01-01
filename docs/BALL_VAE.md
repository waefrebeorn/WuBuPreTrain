# Hyperbolic VAE bottleneck and Poincare KL

Status: WIRED, default ON (`ball_vae_weight = 0.01`, `ball_vae_sigma = 0.05`).
The bottleneck runs on the final normalized hidden state of the live CPU trainer
(`seq_forward_backward_impl`) and the CUDA trainer. Training uses the
reparameterized state `exp_0(log_0(mu) + sigma*eps)`; eval and generation use
the deterministic bottleneck mean `mu = proj_ball(h/sqrt(D))` (`final_rmsnorm_fwd`
and the `grad_accum == NULL` branch) so train and test paths match.

## Contract

Implements the `WuBuMath` `test_wubu_hvae.c` / `test_wubu_hvae_kl.c` invariants in
C11 (`src/wubu_space.c`, declared in `include/wubu_space.h`) and CUDA
(`src/wubu_gpu_kernels.cu`):

- Wrapped-normal sampling in the origin tangent chart: `z = exp_0(log_0(mu) +
  sigma * eps)`, `eps ~ N(0, I)`; every sample is strictly inside the ball
  (`c ||z||^2 < 1`).
- `wubu_hvae_sample`: deterministic Box-Muller via SplitMix64; empirical mean
  clusters around `mu`; `sigma` controls spread.
- `wubu_hvae_log_density`: tangent-space Gaussian term plus the exact
  Riemannian-volume Jacobian `-(d-1) log(sinh(sqrt(c)||v||)/(sqrt(c)||v||))`;
  finite and maximal at `z = mu`.
- `wubu_hvae_kl`: closed-form diagonal-Gaussian KL in the origin tangent chart
  `u = log_0^c(mu)` (curvature enters through `log_0`). `KL(q||q) = 0` exactly,
  `KL(q||p) > 0` for different distributions, and sharper `q` (smaller `sigma`)
  gives larger KL.
- `wubu_hvae_kl_prior`: the `N(0, I)` prior KL used by the live loss
  `0.5 * (D*sigma^2 + ||log_0(mu)||^2 - D - 2D log sigma)`.

## Live trainer wiring

- `--ball-vae-weight F` (default `0.01`; `0` disables the bottleneck and its KL)
- `--ball-vae-sigma F` (default `0.05`; tangent-noise standard deviation)

Forward (training only, `grad_accum != NULL`): the final hidden state `h_t` is
scaled by `1/sqrt(D)`, projected smoothly onto the ball to give `mu_t`, then
`z_t = exp_0(log_0(mu_t) + sigma*eps_t)` replaces `h_t` for the LM head. The
mean prior KL over tokens is multiplied by `ball_vae_weight` and added to the
loss. Backward transforms `dL/dz_t` through `exp_0`, adds `weight/T * u_t` for
the KL term, and maps back through `log_0` and the smooth ball projection.
CPU seeds from `m->step`, CUDA seeds from `tr->adam_step` with the same formula.
CUDA disables the bottleneck when `D > 256` (device stack bound), same as ball
flow.

## Deterministic gates

`tests/test_ball_vae.c` (Gate EH, `make test_ball_vae`):

- all samples on-ball (2000 draws, max `c||z||^2 < 1`)
- empirical sample mean clusters around `mu`
- larger `sigma` gives larger spread (2x)
- `KL(q||q) == 0`, `KL(q||p) > 0`, sharper `q` gives larger KL, prior KL matches
- bottleneck hidden-state gradient matches central finite differences
- live tiny model consumes `--ball-vae-weight` and `--ball-vae-sigma`, loss
  finite and states on-ball

## Honest A/B status

No GPU is available in this worktree and the bot does not train per the
2026-12-31 rule. The matched-token GPU A/B (seeds 42/43/44, >=2,000,000
tokens/seed, `data/wubu_val.txt` + fixed FineWeb slice, per-domain BPC, full
`scripts/wubu_efficiency_pareto.py` ledger, `--ball-vae-weight 0` control) is
queued under `## needs-gpu` in `docs/NOW.md`. Win threshold: mean paired
per-domain BPC delta <= -0.005 with 95% CI upper < 0, no domain worse than
+0.010, all samples on-ball, latency/token increase <= 5%. Per the 2026-12-31
all-designs order the bottleneck stays ON by default regardless of A/B outcome.
