# Golden-ratio nested-shell curvature ladder

Status: implemented and wired into the live CPU trainer, eval path and CUDA
trainer and **ON by default** under the 2026-12-31 all-on owner order
(`shell_scale = PHI`, `shell_spread_lambda = 1.0`; see
[`docs/ALL_DESIGNS_ON.md`](ALL_DESIGNS_ON.md)). The matched-token CPU A/B
below is kept as reported evidence, not a keep/drop gate. Math gap map items
2/3 of [`docs/MATH_GAP_MAP.md`](MATH_GAP_MAP.md). The matched-token GPU A/B
is queued under `## needs-gpu` in [`docs/NOW.md`](NOW.md).

## What was added

This wires the WuBuMath `wubu_nested_ball.c` golden-ratio shell factor and the
`wubu_curvature_schedule.c` warmup+exponential curvature schedule into the live
per-shell curvature construction.

Config flags (`WuBuConfig`, serialized as `.wubu` KV entries and folded into
the config fingerprint only when non-default so old checkpoints keep their
hash):

- `shell_scale` / `--shell-scale PHI|F` (default `PHI`, on). When non-1, the
  per-shell curvature at layer `l` initializes as
  `c_l = clamp(2*c_min_base * shell_scale^l, floor_l, ball_upper)` with
  `floor_l = c_min_base * c_min_ratio^l`; the floor ladder and the
  `max_bn2` guard are untouched.
- `shell_spread_lambda` / `--shell-spread-lambda F` (default `1.0`, on): adds
  an exact objective over the scalar per-shell curvatures `c_l`:
  1. log-capital spread: `(log c_{l+1} - log c_l - log shell_scale)^2`,
  2. schedule target: `(log c_l - log target_l(step))^2`,
  3. one-sided floor hinge: `relu(floor_l - c_l)^2 / floor_l^2`,
  where `target_l(step) = 2*c_min_base*shell_scale^l *
  exp(-shell_schedule_decay * max(0, step - shell_schedule_warmup))` clamped
  to `[floor_l, ball_upper]`.
- `shell_schedule_warmup` / `--shell-schedule-warmup N` and
  `shell_schedule_decay` / `--shell-schedule-decay F` control the WuBuMath
  curvature schedule; both default to 0 (off).

Exact gradients: `wubu_shell_curvature_objective()` (public in
`include/wubu_model.h`) returns the objective and its exact gradient w.r.t. the
scalar curvatures `c_l`; the CPU trainer multiplies by
`d c_l / d alpha_l = sigmoid(alpha_l)` and accumulates it into
`grad[lo_alpha_c]` inside `apply_optimizer_update` (after the backward pass,
before clipping, with the suffix-sum chain rule for `curv_delta_res`).
`src/wubu_gpu_kernels.cu` adds `wubu_t_shell_curv_grad_kernel` with the same
formula and wires it into the device training step before gradient clipping.
The CUDA trainer's supported-config gate rejects `curv_delta_res != 0`, so CPU
and CUDA parity holds for `curv_delta_res == 0` (the only value the CUDA path
accepts); the CUDA kernel does not mirror the CPU suffix-sum.

## Numerical contract (own tests)

`make test_wubu_shell_curvature` (62 checks, all pass):

- init ladder `2*c_min_base*phi^l` matches the golden factor (error `0.0`),
  stays above the layer curvature floor, and `shell_scale=1.0` reproduces the
  legacy `2*floor_l` ladder;
- objective gradient vs central finite differences:
  `grad_c` error `< 1e-5`, alpha chain-rule error `< 1e-5`;
- live model wiring: `wubu_adapt_online` (the live trainer path through
  `apply_optimizer_update`) drives the per-shell curvatures toward the schedule
  target; the objective evaluated on the trained arm's curvatures is strictly
  lower than on an identical control with `shell_spread_lambda = 0` after 20
  steps from the same perturbed start (`< 0.95x`), and `max_bn2 < 0.95`. The
  check fails if the objective injection block is removed;
- config fingerprint: `shell_spread_lambda`, `shell_schedule_warmup` and
  `shell_schedule_decay` change the fingerprint even when `shell_scale = 1.0`;
- checkpoint round-trip preserves `shell_scale`, `shell_spread_lambda`,
  `shell_schedule_warmup` and `shell_schedule_decay`.

## Matched-token CPU A/B (no CUDA device on host)

Protocol: `--scale tiny` (107,844 params, 2L, d=64, H=8, ff=128, ctx=64),
977 steps x batch 64 x ctx 64 = **4,001,792 tokens per seed** (>= 2,000,000
required), seeds **42/43/44**, identical initialization per seed (the arm adds
no parameters and, with `c_min_ratio = phi`, the golden init coincides with
the matched floor ladder; the only difference is the spread/floor objective).
Arm flags: `--shell-scale PHI --shell-spread-lambda 1.0`. Held-out sets:
`data/wubu_val.txt` and the fixed FineWeb slice `data/val_fineweb_edu.txt`.
Harness: `scripts/wubu_shell_curvature_ab.py` (report:
`/tmp/wubu_shell_curvature_ab/report.json`).

The harness now defaults to the 2x2 isolation protocol (`--arms
baseline,init_only,obj_only,full`): `init_only` is `--shell-scale PHI` with
the objective off, `obj_only` is `--shell-spread-lambda 1.0` with
`--shell-scale 1.0`, and `full` enables both. It fails closed when `full` wins
while neither isolated component does. With the default `c_min_ratio = phi`,
`init_only` coincides with the baseline floor ladder (same init, same forward),
so the table below measures the regulariser; pass a non-phi `--c-min-ratio` to
make the init arm active.

| Arm | Seed | tokens | wubu_val BPC | fineweb BPC | max_bn2 | eff_rank | tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline | 42 | 4001792 | 2.4499 | 3.1412 | 0.5205 | 22.3659 | 59800 |
| shell | 42 | 4001792 | 2.4489 | 3.1412 | 0.5222 | 22.0651 | 61717 |
| baseline | 43 | 4001792 | 2.4496 | 3.1430 | 0.5217 | 12.7901 | 55046 |
| shell | 43 | 4001792 | 2.4494 | 3.1429 | 0.5272 | 12.6337 | 46590 |
| baseline | 44 | 4001792 | 2.4466 | 3.1342 | 0.5581 | 19.8246 | 38348 |
| shell | 44 | 4001792 | 2.4464 | 3.1339 | 0.5615 | 19.0963 | 19069 |

Paired per-domain BPC (shell - baseline; negative is better):

| Domain | mean delta | 95% CI | seed deltas (42/43/44) |
|---|---:|---|---|
| wubu_val | **-0.0005** | [-0.0016, +0.0007] | -0.0010, -0.0002, -0.0002 |
| fineweb  | **-0.0001** | [-0.0005, +0.0002] | 0.0000, -0.0001, -0.0003 |
| overall  | **-0.0003** | [-0.0004, -0.0001] | -0.0003, -0.0003, -0.0002 |

Effective rank / capacity (logit-entropy `exp(H)` via `--eval`, seed 42/43/44)
is slightly lower for the arm: 22.0651 / 12.6337 / 19.0963 vs baseline
22.3659 / 12.7901 / 19.8246. Max `bn2` on the arm is 0.5615 (< 0.95).

Win threshold (mean paired BPC delta <= -0.008, 95% CI upper < 0, no domain
worse than +0.010, max_bn2 < 0.95, no Pareto regression): **FAILED** on the
effect-size gate (`overall -0.0003`, `wubu_val -0.0005` vs required -0.008).
The CI upper for the overall delta is < 0, but the improvement is ~25x smaller
than the threshold; the domain CI uppers are >= 0. Max_bn2 and the per-domain
`+0.010` gate pass.

Efficiency ledger (`scripts/wubu_efficiency_pareto.py measure`, 50 trials,
15 W/core CPU estimate because this box has no hardware power counter; disk
footprint 7,329,634 B identically for both arms):

| Seed | Arm | params | resident B | energy/token | latency ms/tok | val BPC |
|---|---:|---:|---:|---:|---:|---:|
| 42 | baseline | 107844 | 21483520 | 0.0012280 | 0.14442 | 2.4424 |
| 42 | shell | 107844 | 21495808 | 0.0012947 | 0.14338 | 2.4421 |
| 43 | baseline | 107844 | 21528576 | 0.0013166 | 0.21121 | 2.4316 |
| 43 | shell | 107844 | 21368832 | 0.0012915 | 0.20838 | 2.4313 |
| 44 | baseline | 107844 | 21524480 | 0.0012685 | 0.20875 | 2.4496 |
| 44 | shell | 107844 | 21590016 | 0.0012210 | 0.08150 | 2.4494 |

`compare` verdicts: seed 42 accuracy-only, seed 43 Pareto WIN (dominated the
baseline on that single seed), seed 44 accuracy-only. With means across seeds:
energy 0.0012691 vs 0.0012710, latency 0.1444 vs 0.1881, resident 21.48 MB vs
21.51 MB — the latency spread is dominated by noisy single-core timing on a
loaded shared box, not a structural speedup (the forward adds no ops). No
consistent Pareto regression, and the joint accuracy criterion fails.

The arm stays **enabled by default** under the all-on owner order despite the
sub-threshold CPU delta; the number is reported honestly as evidence, not as a
gate (`docs/ALL_DESIGNS_ON.md`). The matched-token GPU A/B (seeds 42/43/44,
>= 2,000,000 tokens, wubu_val + fixed FineWeb slice, efficiency ledger) is
queued under `## needs-gpu` in [`docs/NOW.md`](NOW.md).

## Caveats

- This container has no CUDA device or nvcc, so the GPU A/B (seeds 42/43/44,
  >= 2,000,000 tokens) is still **pending on the RTX 5050 cluster**. The CUDA
  kernel was written for CPU parity and checked by inspection only; parity is
  exact for `curv_delta_res == 0`, which is the only value the CUDA trainer
  accepts (its supported-config gate rejects `curv_delta_res != 0`).
- With `c_min_ratio = phi` the golden init coincides with the current floor
  ladder, so the matched control differs only by the spread/floor objective;
  the effect measured here is the regulariser alone. The 2x2 harness above
  separates the two components when a non-phi `--c-min-ratio` is used.
- `wubu_nested_scale`'s Möbius scalar contraction operates on points; the
  curvature ladder here uses the same golden factor `shell_scale^l` on the
  per-shell curvature, reusing its shell semantics rather than calling the
  point rescale in the residual path.
