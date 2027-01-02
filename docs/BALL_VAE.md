# Hyperbolic VAE bottleneck and Poincare KL

Status: WIRED, default ON (`ball_vae_weight = 0.01`, `ball_vae_sigma = 0.05`).
The bottleneck runs on the final normalized hidden state of the live CPU trainer
(`seq_forward_backward_impl`) and the CUDA trainer. Training uses the
reparameterized state `exp_0(log_0(mu) + sigma*eps)` on CPU and CUDA. The live
eval/decode path is the CPU `grad_accum == NULL` branch, which uses the
deterministic bottleneck mean `mu = proj_ball(h/sqrt(D))`. Training sampling and
eval mean differ by construction whenever `sigma > 0` (the two collapse only in
the `sigma -> 0` limit). The CUDA trainer is training-only in the live loop; its
kernel also has a deterministic-mean branch (`sample == 0`, switchable with
`wubu_gpu_trainer_set_ball_vae_eval_mean`), but no live CUDA eval loop drives it.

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
  finite and maximal at `z = mu`. Consumed on the live bottleneck path: the
  CPU trainer evaluates it for every sampled/eval latent as a guard (a
  non-finite value disables the bottleneck for that step) and exposes the mean
  through `wubu_model_last_vae_log_density()`.
- `wubu_hvae_kl` / `wubu_hvae_kl_prior`: closed-form diagonal-Gaussian KL
  between the **origin-tangent-chart Gaussians** `N(log_0(mu), sigma^2 I)`
  (curvature enters through `log_0`). The KL between the wrapped normals
  themselves has no closed form, so this is the tangent-Gaussian KL, not the
  exact wrapped-normal KL. `KL(q||q) = 0` exactly, `KL(q||p) > 0` for different
  distributions, and sharper `q` (smaller `sigma`) gives larger KL.
- `wubu_hvae_kl_prior`: the `N(0, I)` prior KL used by the live loss
  `0.5 * (D*sigma^2 + ||log_0(mu)||^2 - D - 2D log sigma)`.

## Live trainer wiring

- `--ball-vae-weight F` (default `0.01`; `0` disables the bottleneck and its KL)
- `--ball-vae-sigma F` (default `0.05`; tangent-noise standard deviation)

Forward (training only, `grad_accum != NULL`): the final hidden state `h_t` is
scaled by `1/sqrt(D)`, projected smoothly onto the ball to give `mu_t`, then
`z_t = exp_0(log_0(mu_t) + sigma*eps_t)` replaces `h_t` for the LM head. The
mean prior KL over tokens is multiplied by `ball_vae_weight` and added to the
loss. Backward runs **after** every objective that consumes `z_t` (main CE,
Lorentz/flow, entail-cone, ball-InfoNCE, MTP), so their gradients wrt `z_t` are
pulled through `exp_0`/`log_0` together: `dL/dz_t -> dv_t` (exp_0 backward),
`+ weight/T * u_t` for the KL term, then `dmu_t` (log_0 backward) and the
smooth ball projection. CPU and CUDA use the same ordering. CPU seeds from
`m->step`, CUDA seeds from `tr->adam_step` with the same formula.
CUDA disables the bottleneck when `D > 256` (device stack bound), same as ball
flow.

## Deterministic gates

`tests/test_ball_vae.c` + `tests/test_ball_vae_contract.py` (Gate GI,
`make test_ball_vae`):

- all samples on-ball (2000 draws, max `c||z||^2 < 1`)
- empirical sample mean clusters around `mu`
- larger `sigma` gives larger spread (2x)
- `KL(q||q) == 0`, `KL(q||p) > 0`, sharper `q` gives larger KL, KL and prior KL
  match an independent Monte-Carlo reference of the Gaussian log densities
- bottleneck hidden-state gradient matches central finite differences
- live tiny model gradient matches central finite differences with entail-cone
  and MTP active (all gradients wrt the sampled latent pass through the VAE)
- live tiny model consumes `--ball-vae-weight` and `--ball-vae-sigma`, loss
  finite and states on-ball, and consumes `wubu_hvae_log_density`
- eval hidden state equals `proj_ball(h/sqrt(D))`, differs from a sampled
  `exp_0(log_0(mu)+sigma*eps)`, and is sigma-independent
- source contract: CUDA kernel has the deterministic-mean branch, CUDA
  ball-InfoNCE backward precedes the VAE backward, docs claim no CUDA eval-mean
  loop

## Honest A/B status

No GPU is available in this worktree and the bot does not train per the
2026-12-31 rule. The matched-token GPU A/B (seeds 42/43/44, >=2,000,000
tokens/seed, `data/wubu_val.txt` + fixed FineWeb slice, per-domain BPC, full
`scripts/wubu_efficiency_pareto.py` ledger, `--ball-vae-weight 0` control) is
queued under `## needs-gpu` in `docs/NOW.md`. Win threshold: mean paired
per-domain BPC delta <= -0.005 with 95% CI upper < 0, no domain worse than
+0.010, all samples on-ball, latency/token increase <= 5%. Per the 2026-12-31
all-designs order the bottleneck stays ON by default regardless of A/B outcome.
