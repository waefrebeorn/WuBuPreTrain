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
  parameters, moments and the flag bit-exactly.
- The flag is not part of `wubu_config_fingerprint` (optimizer policy, not
  architecture), so existing checkpoints still load.

## Verification (CPU host, no CUDA device)

- `make -j2 wubu-fast` passes.
- `./scripts/check_all_headers.sh` passes (135 headers, 147 regression gates).
- `make test_riem_adam_matrices` (gate AK): default-on flag, ball containment
  with the owning-layer curvature (`max_bn2=0.098901 < 0.95`), a measured
  difference from the Euclidean AdamW control, exact checkpoint round-trip of
  flag/params/moments plus deterministic post-reload continuation, and CPU /
  device dispatch parity through `wubu_gpu_model_train_step`
  (`worst_param=0 worst_m=0 worst_v=0` on this CPU-fallback host).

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
  CPU/device parity gate here ran the host CPU dispatch fallback. It must be
  re-run on the RTX 5050.
- Curvature scalars / per-head curvature vectors keep the existing paths: the
  `--riem-adam` (`wubu_radam_step`) scalar path on CPU and plain AdamW on CUDA.
  Only the matrix blocks move under `--riem-adam-matrices`.
- Wide models (`d_model` or `d_ff` > 512) are rejected fail-closed by the CUDA
  trainer when this flag is on.
