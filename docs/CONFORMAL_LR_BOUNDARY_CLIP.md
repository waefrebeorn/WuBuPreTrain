# Conformal LR damping and boundary-invariant tangent clipping

Status: **WIRED (CPU + CUDA, default ON per the all-designs-on order)**.
Source properties: WuBuMath `src/tests/test_wubu_lrsched.c` (GAP-C049) and
`src/tests/test_wubu_hclip.c` (GAP-C046), reimplemented through
`src/wubu_riemann_opt.c`, `src/wubu_model.c`, and the device trainer in
`src/wubu_gpu_kernels.cu`.

## Contract

For a parameter coordinate `x` in the one-dimensional Poincare ball `B_c` the
conformal factor is `lambda(x) = 2 / (1 - c x^2)` with `lambda(0) = 2`.

- **Conformal LR damping** (`--conformal-lr`, `--conformal-lr-exp`):
  the scheduled LR from `wubu_lr_warmup_cosine` is multiplied by the
  origin-normalized inverse conformal factor
  `(lambda(0) / lambda(x))^exp = (1 - c x^2)^exp`.
  The origin keeps the scheduled LR (factor 1); boundary points receive a
  strictly smaller step. `exp = 0` disables the scaling.
- **Boundary-invariant tangent clipping** (`--clip-boundary-invariant`,
  `--max-tangent-norm`): the Euclidean gradient `g` is converted to the
  Riemannian tangent (`g_R = g / lambda^2`, `||g_R||_x = |g| / lambda`) and
  radially rescaled when that norm exceeds `max_tangent_norm`, so the same
  Euclidean gradient at the origin, half-radius and 0.95-radius ends with
  Riemannian norm `<= max_tangent_norm`. `max_tangent_norm <= 0` disables it.
- **Out-of-ball floor** (`--conformal-lr-floor`, default `0.05`):
  `(1 - c x^2)` is clamped from below by the configured floor instead of the
  old `1e-12`, so a parameter coordinate with `|x| >= sqrt(1/c)` keeps a small
  but non-zero learning rate rather than freezing. The floor is applied to
  both the LR factor and the conformal factor used for clipping.
- **Euclidean gate**: both CPU and CUDA disable the conformal terms when
  `cfg.euclidean_mode != 0`, matching the CPU training loop's gate.

Both switches default to **enabled** in the CLI (`--conformal-lr-exp 1.0`,
`--max-tangent-norm 2.0`) as required by the all-designs-on order; use
`--no-conformal-lr` and `--no-clip-boundary-invariant` for a matched control
arm. Programmatic callers that invoke `wubu_model_adamw_update` keep the
legacy update bit-for-bit (the new `wubu_model_adamw_update_conformal` is the
entry point that accepts the two numeric factors).

## Implementation

- `include/wubu_riemann_opt.h` / `src/wubu_riemann_opt.c`:
  `wubu_riem_conformal_lr_scale(c, x, exponent)` and
  `wubu_riem_clip_tangent_coords(c, x, g, d, max_norm)` implement the two
  WuBuMath properties directly; `wubu_riem_clip_tangent` already provided the
  vector-level Riemannian clip.
  The shared host/device arithmetic lives in the inline helpers
  `wubu_riem_conformal_t_min`, `wubu_riem_conformal_lr_scale_min` and
  `wubu_riem_clip_tangent_coord_min` in the same header; the live CPU update,
  the CUDA AdamW kernel and the exported helpers all call those helpers, so
  the two implementations cannot silently diverge.
- `include/wubu_model.h` / `src/wubu_main.c`: `WuBuTrainConfig` fields
  `conformal_lr`, `conformal_lr_exp`, `clip_boundary_invariant`,
  `max_tangent_norm`, `conformal_lr_floor`; `WuBuAdamWConfig` carries the
  conformal terms too so the GPU backend dispatch path uses them; CLI flags
  `--conformal-lr`, `--no-conformal-lr`, `--conformal-lr-exp`,
  `--clip-boundary-invariant`, `--no-clip-boundary-invariant`,
  `--max-tangent-norm`, `--conformal-lr-floor`.
- `src/wubu_model.c`: `wubu_model_adamw_update_conformal` routes every AdamW
  segment through `wubu_adamw_range_conformal`, which calls the shared
  conformal helpers and applies the per-coordinate LR factor and tangent clip
  before the moment update. The old `wubu_model_adamw_update` wrapper passes
  0/0 (legacy bit-identical path). Curvature-scalar and Muon branches are
  unchanged.
- `src/wubu_gpu_backend.c`: `gpu_model_optimizer_step` (the CPU fallback for
  `wubu_gpu_model_train_step`) calls the conformal update with the
  `WuBuAdamWConfig` conformal fields, and the CUDA branch configures the
  device trainer from the same fields.
- `src/wubu_gpu_kernels.cu`: `wubu_t_adamw_kernel` calls the same shared
  inline helpers and carries `conformal_c`, `conformal_exp`,
  `max_tangent_norm`, `conformal_lr_floor`;
  `wubu_cuda_trainer_set_conformal` (wrapped by
  `wubu_gpu_trainer_set_conformal`) is called from the buffer, stream and
  model-step GPU paths and is gated off when `cfg.euclidean_mode != 0`.
- The dedicated `riem_embed_adam` row path is itself metric-aware
  (tangent gradient + exp-map retraction) and is not double-damped; the
  conformal terms apply to the AdamW segments that path does not own.

## Deterministic test

`tests/test_wubu_conformal_opt.c` (`make test_wubu_conformal_opt`) checks:
warmup/cosine schedule properties, origin/half/0.95 conformal LR factors,
boundary-invariant clip at all three radii (per-coordinate and vector), the
live `wubu_model_adamw_update_conformal` update magnitude at those radii, that
the live update matches the shared library helpers, that the out-of-ball
floor keeps a far-out coordinate learnable instead of frozen, and that the
legacy path matches an independent analytic AdamW reference while the
disabled conformal flags reproduce it bit-for-bit.

`tests/test_wubu_conformal_gpu_parity.c` (`make test_wubu_conformal_gpu_parity`)
checks that `wubu_gpu_model_train_step` applies the same conformal update as
the CPU production entry point (including an out-of-ball coordinate), that
the conformal terms actually change the GPU path result, and that both paths
disable the terms when `euclidean_mode != 0`.

Observed on this host: `conformal_opt_pass=50 conformal_opt_fail=0` and
`test_wubu_conformal_gpu_parity: ALL PASS` (see the commit report for exact
counts).

## Matched-token GPU A/B (pending, no GPU on this host)

The required 3-seed (42/43/44), >=2,000,000 tokens/seed GPU A/B against main
was not run here: this worktree has no CUDA device or nvcc. The exact command
is queued under `## needs-gpu` in `docs/NOW.md`; the arms differ ONLY in
`--no-conformal-lr --no-clip-boundary-invariant` vs default (both on). Budget:
`--batch 32 --ctx-len 128 --steps 500` = 2,048,000 tokens/seed. Report
per-domain held-out BPC on `data/wubu_val.txt` and the fixed FineWeb slice,
plus params, resident bytes, disk footprint, energy/token and latency/token
through `scripts/wubu_efficiency_pareto.py`.

Win threshold (unchanged): mean paired per-domain BPC delta <= -0.010 with
95% paired-CI upper bound < 0, no domain worse than +0.010, boundary-clip
invariant green, latency/token increase <= 2%. Until the run lands the
accuracy/efficiency delta is **UNMEASURED**; the design is wired default-on
but no quality claim is made.
