# Learned SO(d) Nest Transition (default ON, 2026-12-31 owner order)

> **Update 2026-12-31 (owner order: all designs ON):** the learned SO(d)
> transition is now `cfg.nest_transition = 1` by default in `wubu_preset()`.
> It composes with layer curvature transport, looped schedules (`n_loops>1`)
> and the Huginn fixed-point loop in the CPU forward/backward path, in
> `wubu_step_token`, and in the CUDA trainer (CUDA still rejects unsupported
> loop/Huginn configs rather than silently skipping them). The matched-token
> A/B below is kept as honest evidence, not a keep/drop gate. Checkpoints saved
> with `nest_transition=0` still load through the normal config KV override.

## What it is

The owner's `wubu-nesting-gift/c11` transition had a learned rotation
(`R_i` in `SO(d)`) followed by a non-rotational map. This implementation wires
the isometric learning half into the live per-slot hidden transition, in C11
and in the CUDA trainer, behind a new config field:

- `cfg.nest_transition == 1` (CLI `--nest-transition`): learned rotation.
- `cfg.nest_transition == 2` (CLI `--nest-transition-identity`):
  matched-parameter control that keeps the same parameter block and runs the
  exact identity map instead.
- default `1` (owner order 2026-12-31; previously opt-in `0`).

### Parameterization (`include/wubu_nest_rot.h`, `src/wubu_nest_rot.c`)

- General `d`: product of Householder reflection pairs. For each pair
  `k = 0..d/2-1`, `x <- H(v_k) S_{2k} x`, where `S_{2k}` flips coordinate
  `2k` and `H(v) = I - 2 v v^T / (v^T v)`. Every pair has determinant `+1`,
  so `R in SO(d)`. Parameters per layer: `floor(d/2) * d`. Initialization
  `v_k = e_{2k}` makes `R = I` exactly. For odd `d` an even count of
  reflections is used so the product still has determinant `+1`.
- `d == 4`: two unit quaternions `(qL, qR)`, `y = qL * x * conj(qR)`,
  8 raw parameters, initialized to `qL = qR = 1`.
- Forward and backward are exact and verified with finite differences
  (`tests/test_nest_rot.c`). Backward uses the involution property
  `H = H^T = H^{-1}` and the analytic unnormalized-reflection gradient, so no
  matrix inversion or stored forward states are required.

### Live wiring

- `compute_layout` allocates `lo_nest_rot` inside `layer_stride` when enabled;
  the tensor is emitted into every checkpoint (`L<n>.nest_rot`) and its
  enable mode round-trips through the checkpoint config KV
  (`nest_transition`).
- Forward (batched training path and single-token `wubu_step_token`) applies
  the rotation to the residual stream after slot `s`, before the next slot's
  input, matching the existing `layer_transport` point.
- Backward inverts the rotation and accumulates into the layer's double
  gradient accumulator before the curvature transport backward.
- CUDA: `wubu_t_nest_fwd_kernel` / `wubu_t_nest_bwd_kernel` mirror
  `wubu_t_transport_*` and are wired into the GPU trainer per layer; the
  prepared pre-rotation buffer is `d_nest_pre`.
- Norm guard: rotation is orthogonal, so it preserves the ball norm produced
  by the existing recurrence/transport; the held-out `max_bn2` stays below
  0.95 in the A/B.

## Matched-token A/B

Corpus: concatenation of the tracked `tinyshakespeare`, `plato_republic` and
`literature` corpora (`2,887,886` bytes). Val: `data/wubu_val.txt` and the
fixed FineWeb slice `data/val_fineweb_edu.txt`. Scale `tiny` (2 layers,
d=64, 8 heads, bb=128, ctx=64), batch 32, 1000 steps = 2,048,000 tokens per
seed, seeds 42/43/44, same initialization across arms.

Run with:

```bash
python3 scripts/wubu_nest_transition_ab.py \
  --train /tmp/nest_train.txt \
  --val data/wubu_val.txt \
  --fineweb data/val_fineweb_edu.txt \
  --steps 1000 --batch 32 --workers 2 --scale tiny \
  --seeds 42,43,44 --workdir /tmp/wubu_nest_ab2
```

### Results (negative — landed disabled, default 0)

Scale `tiny`, 2,048,000 tokens/seed, seeds 42/43/44, matched init across arms.
`control` and `baseline` parse identically (identity rotation costs only the
unused parameter block; 111,938 params vs 107,842 for the baseline).
Archived report: [`docs/nest_transition_ab_report.json`](nest_transition_ab_report.json)
(`schema: wubu.nest_transition_ab/1`, all rows plus pair statistics).

| arm | seed | wubu_val BPC | fineweb BPC | max_bn2 |
|-----|-----:|-------------:|------------:|--------:|
| baseline | 42 | 3.6595 | 3.1920 | 0.5501 |
| baseline | 43 | 3.7017 | 3.2191 | 0.5497 |
| baseline | 44 | 3.7488 | 3.1918 | 0.5776 |
| control  | 42 | 3.6595 | 3.1920 | 0.5501 |
| control  | 43 | 3.7017 | 3.2191 | 0.5497 |
| control  | 44 | 3.7488 | 3.1918 | 0.5776 |
| learned  | 42 | 3.7181 | 3.1975 | 0.5593 |
| learned  | 43 | 3.6057 | 3.2202 | 0.5415 |
| learned  | 44 | 3.6247 | 3.2075 | 0.5908 |

Paired learned - reference deltas (control == baseline):

| domain | mean delta BPC | 95% CI | per-seed deltas |
|--------|---------------:|--------|-----------------|
| wubu_val | -0.0538 | [-0.2982, +0.1906] | +0.0586, -0.0960, -0.1241 |
| fineweb  | +0.0074 | [-0.0112, +0.0260] | +0.0055, +0.0011, +0.0157 |

Win threshold not met (mean delta must be <= -0.010 with CI upper < 0).
`max_bn2` finite and 0.5908 < 0.95 (norm guard holds).

Efficiency at matched 111,938 params, seed 42 (`wubu_efficiency_pareto.py`,
records archived in [`docs/nest_transition_ab_efficiency.json`](nest_transition_ab_efficiency.json)):
val BPC 3.8529 -> 3.9814, resident bytes 21,569,536 -> 21,483,520, disk
footprint 7,446,820 -> 7,446,820, energy/token 0.0012913 -> 0.0012551,
latency/token 0.081165 ms -> 0.083314 ms. Pareto verdict: `NOT A WIN`
(efficiency-only trade; accuracy is worse). The rotation adds work for no BPC
gain, so the arm is dominated and the default stays `0` (Poincare recurrence
is the baseline).

## Regression test wiring

`tests/test_nest_rot.c` is registered as `test_nest_rot` in the Makefile
`TEST_SUITES`, so `make test`, `make san`, and `scripts/wubu_regression_eval.sh`
Gate N build and run it (the expected suite count is derived from
`TEST_SUITES`). The finite-difference gradient check runs at relative
tolerance `1e-3`; orthogonality, adjoint, identity-init, and matched-parameter
control checks are unchanged.

## Build fix (fold into main)

Two issues blocked the merge with main and are fixed here:

- `wubu_cuda_trainer_create` was missing the closing brace of the `ssm_on`
  allocation block, which nested the rest of the translation unit; the brace is
  restored so the nest allocation is independent of `ssm_on`.
- nvcc rejects two `extern __shared__` arrays with the same name but different
  types in one translation unit. The CUDA nest transition kernels now declare
  the double-precision scratch arrays as `dsmem` instead of `smem`, so the
  merge with main's `float smem[]` kernels compiles; launch shared-memory sizes
  are unchanged.

## Related verification

- `make -j2 wubu-fast`
- `./scripts/check_all_headers.sh`
- `make -j2 test_nest_rot`
- Port merge (b04b6ea, swarm-l219-port-72a5557f) into main: conflicts in
  `include/wubu_model.h`, `src/wubu_main.c` and `src/wubu_model.c` were unions
  (shell ladder + curv-MoE + geo-audit + tangent flow alongside the nest
  transition); build and header manifest pass. Under all-designs-on the
  `nest_transition` default is on (the A/B numbers above are the recorded
  default-off control result, not a keep/drop gate).
- `gcc -O2 -std=c11 -Iinclude tests/test_nest_rot.c src/wubu_nest_rot.c -lm -o /tmp/test_nest_rot && /tmp/test_nest_rot`
- `python3 scripts/wubu_nest_transition_ab.py --train ... --steps 1000 --batch 32 --workers 2 --scale tiny --seeds 42,43,44`
