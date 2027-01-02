# Riemannian AdamW for retained layer ball matrices

Status: implemented on the CPU and CUDA trainer paths, **enabled by default**
under the owner's ALL DESIGNS ON order (`docs/ALL_DESIGNS_ON.md`); the matched
GPU A/B has **not** been run on this host (no CUDA device), so it is queued in
`docs/NOW.md` under `## needs-gpu`. No accuracy claim is made yet.

## What changed

- `WuBuConfig.riem_adam_matrices` (preset default `1`, ALL DESIGNS ON) with CLI
  `--riem-adam-matrices` / `--no-riem-adam-matrices` (the latter for the
  matched A/B control).
- The existing `wubu_riem_adamw_rows_step()` (CPU) and
  `wubu_t_riem_adamw_rows_kernel` (CUDA) are now applied to every retained
  layer ball matrix, each row treated as one point of `B_c^dim`:
  - `w_in` + `w_decay` (2D x D block), `w_out` (D x D), `w_gate` (F x D),
    `w_up` (F x D), `w_down` (D x F) use the owning layer's learned curvature
    `wubu_layer_curvature(m, l)`;
  - `w_q`, `w_k`, `w_v`, `w_o` (4D x D block) use the owning layer's attention
    curvature `wubu_layer_attn_curvature(m, l)`.
  Euclidean gradients are mapped into the tangent space (`g_R = g / lambda_x^2`)
  and tangent-clipped; first/second moments are updated there and parallel
  transported to the retracted point; the step is the exact exp-map retraction
  followed by strict interior projection, with decoupled geodesic weight decay.
- `src/wubu_gpu_kernels.cu` mirrors the CPU blocks (`wubu_cuda_riem_adamw_rows`
  with `tr->curve[l]` / `tr->curve_attn[l]`), so the device trainer applies the
  same geometry. The trainer rejects the flag fail-closed when `d_model` or
  `d_ff` exceeds `WUBU_RIEM_ROW_MAX_D`.
- No extra buffers or checkpoint metadata: the moments live in the existing
  `opt_m` / `opt_v` tables at the same offsets, so `.wubu` save/load round-trips
  parameters, moments and the flag bit-exactly. The flag itself is serialized
  as the `riem_adam_matrices` KV (`wubu_save` / `wubu_load`) and enabled by
  `wubu_config_enable_all_designs`; a `--no-riem-adam-matrices` checkpoint
  reloads disabled instead of falling back to the preset default `1`.
- The caller's conformal settings are honored by the matrix path:
  `max_tangent_norm` (gradient and step tangent clip) and `conformal_lr_exp`
  (per-row conformal LR scale) are forwarded from `conformal_opt` into
  `WuBuRiemAdamWRowsCfg` on CPU and into `wubu_t_riem_adamw_rows_kernel` on
  CUDA, matching the Euclidean `wubu_adamw_range_conformal` path.
- The flag is not part of `wubu_config_fingerprint` (optimizer policy, not
  architecture), so existing checkpoints still load.

## Verification (CPU host, no CUDA device)

- `make -j2 wubu-fast` passes.
- `./scripts/check_all_headers.sh` passes (135 headers, 147 regression gates).
- `make test_riem_adam_matrices` (gate AK): default-on flag, ball containment
  with the owning-layer curvature (`max_bn2=0.098901 < 0.95`), a discriminating
  boundary test that starts a matrix row outside the ball (`bn2=2.0`) and
  requires the Riemannian step to pull it back inside while the Euclidean
  control stays outside, a test that the tangent-clip bound and conformal LR
  exponent change the matrix update, an exact checkpoint round-trip of
  flag/params/moments including a saved `riem_adam_matrices=0` flag, and
  deterministic post-reload continuation. CPU/device dispatch parity through
  `wubu_gpu_model_train_step` is **skipped** on a CPU-only host (the old
  `worst=0` claim was tautological: the CPU fallback runs the same CPU path).

## Queued GPU A/B (RTX 5050)

Protocol: 3 seeds (42/43/44), 2,000,000 tokens/seed, matched params/batch/lr;
arm `base` = `--no-riem-adam-matrices`, arm `riem` = default
(`--riem-adam-matrices`). Held-out per-domain BPC on `data/wubu_val.txt`,
`data/val_shakespeare.txt`, `data/val_plato.txt`, `data/val_literature.txt`,
`data/val_code.txt`, `data/fineweb_val.txt`; `scripts/wubu_efficiency_pareto.py`
resident bytes and latency. Win threshold: mean paired BPC <= -0.008, 95% CI
upper < 0, no domain worse than +0.010, max_bn2 < 0.95 and a Pareto win. Exact
command is recorded under `## needs-gpu` in `docs/NOW.md`.

## Caveats

- The CUDA kernel path was not executed on a real device on this host; the
  CPU/device parity gate is skipped when no CUDA device is present rather than
  reporting a CPU-vs-CPU zero. It must be re-run on the RTX 5050.
- Curvature scalars / per-head curvature vectors keep the existing paths: the
  `--riem-adam` (`wubu_radam_step`) scalar path on CPU and plain AdamW on CUDA.
  Only the matrix blocks move under `--riem-adam-matrices`.
- Wide models (`d_model` or `d_ff` > 512) are rejected fail-closed by the CUDA
  trainer when this flag is on.
