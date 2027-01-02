# Riemannian SGD ball-row optimizer (`--ball-optimizer rsgd`)

Status: implemented on the CPU and CUDA trainer paths, **enabled by default**
under the owner's ALL DESIGNS ON order (`docs/ALL_DESIGNS_ON.md`). The matched
GPU A/B was not run on this host (no GPU here); the exact command is queued
under `## needs-gpu` in `docs/NOW.md`. No held-out BPC claim is made here.

## What changed

- Port of the WuBuMath `src/train/wubu_riemannian_sgd.c`
  `wubu_sgd_step_hyperbolic` step into `wubu_riem_sgd_rows_step()`
  (`include/wubu_riemann_opt.h`, `src/wubu_riemann_opt.c`), applied row-wise to
  the retained ball parameters (`tok_emb`, the 1024-row `bigram_emb` table when
  present, and the untied `lm_w` readout rows):
  - project the row into `B_c^d` with the configured margin;
  - clip the row's Euclidean gradient to `--rsgd-max-grad-norm` (0 = off) and
    add weight decay (`lm_w` rows use the AdamW policy weight decay, the
    embedding table keeps the existing no-decay policy);
  - convert to the tangent gradient `g_R = g_E / lambda(x)^2` with
    `lambda(x) = 2 / (1 - c ||x||^2)`;
  - update momentum in the tangent space `m = mom * m + g_R`, step
    `v = -lr * m`, retract with Möbius addition `x_new = x (+) v`, then project
    strictly inside the ball.
- `WuBuConfig.ball_optimizer` (`0` = AdamW matched control, `1` = RSGD) plus
  `ball_rsgd_momentum` (default `0.9`) and `ball_rsgd_max_grad_norm` (default
  `1.0`), all config/CLI supplied and serialized in the `.wubu` checkpoint.
  CLI: `--ball-optimizer rsgd|adamw`, `--rsgd-momentum F`,
  `--rsgd-max-grad-norm F`. `--ball-optimizer adamw` is the matched control
  (the previous full-vector Riemannian AdamW path when `riem_embed_adam` is on).
- The momentum buffer reuses the existing `opt_m` float table in parameter
  layout, so checkpoint save/load round-trips the RSGD momentum bit-exactly
  with no extra metadata.
- CUDA: `wubu_t_rsgd_ball_rows_kernel` in `src/wubu_gpu_kernels.cu` mirrors the
  CPU row update exactly and is dispatched from the device trainer for the
  embedding and readout rows.
- Gate `FP` (`scripts/wubu_regression_eval.sh`) runs `test_ball_rsgd`.

## Verification (this host, no GPU)

- `make -j2 wubu-fast` — exit 0.
- `./scripts/check_all_headers.sh` — PASS (138 headers, 149 regression gates;
  also registered the pre-existing unregistered `ER` gate in the manifest so
  the manifest verified).
- `make -j2 test_ball_rsgd && ./test_ball_rsgd` — `pass=54 fail=0`;
  independent closed-form update oracle, gradient finite-difference gate with
  `[metric] ball_rsgd_fd_worst_rel=3.518e-11`, stress ball containment
  `[metric] ball_rsgd_max_bn2=0.413361`, non-finite/argument error paths,
  default-flag checks, AdamW-control check, and bit-exact checkpoint
  round-trip of params and the RSGD momentum buffer (`opt_m`).
- `make -j2 test_ball_rsgd_gpu_parity && ./test_ball_rsgd_gpu_parity` —
  `ALL PASS`, `worst_param=0.000e+00 worst_m=0.000e+00 max_bn2=0.003078`
  (host CPU-fallback dispatch; re-run on the RTX 5050 for the device kernel).
- Short CLI smoke (`--scale tiny`, 2-3 steps, 64 tokens/step, `/tmp` corpus):
  `--ball-optimizer rsgd` RC0, `--ball-optimizer adamw` RC0, resume from the
  RSGD checkpoint RC0.

## Matched A/B protocol (queued under needs-gpu)

Two arms at the same seed: default (`--ball-optimizer rsgd`) and matched
control (`--ball-optimizer adamw`), 977 steps x 64 batch x 32 ctx = 2,000,896
tokens/seed, seeds 42/43/44, per-domain held-out BPC on `data/wubu_val.txt` and
FineWeb, plus `scripts/wubu_efficiency_pareto.py measure` (params, resident
bytes, disk, energy/token, latency/token). Win threshold: mean paired BPC
<= -0.005 with 95% CI upper < 0, or equal BPC with resident bytes < 0.90x and
latency < 0.95x. The full command is in `docs/NOW.md` `## needs-gpu`.

## Caveats

- No GPU/nvcc on this host: the device kernel was not compiled or launched
  here; the parity gate exercised the CPU-fallback dispatch. The RTX 5050 run
  under `docs/NOW.md` `## needs-gpu` is required to validate the CUDA kernel.
- The optimizer is enabled by default per ALL DESIGNS ON, not because of a
  measured A/B win. Current A/B result: **pending**.
- RSGD replaces the Riemannian AdamW row step (`--riem-embed-adam`) on the
  retained ball rows when selected; other model parameters stay on AdamW. The
  `--ball-optimizer adamw` control restores the AdamW/Riemannian-AdamW path.
