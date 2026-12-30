# WuBuSpace (`src/wubu_space.c`) — Geometric Numerics Hardening

Three confirmed numerical weaknesses were fixed in the Level-2 Poincaré-ball module and
locked in by `tests/test_wubu_space.c` (dedicated regression suite, registered as
`test_wubu_space` in `TEST_SUITES`).

## 1. SPD inverse square root (`wubu_matrix_inv_sqrt_sym`)

The old scaled Newton–Schulz iteration `Y <- 0.5 Y (3I - A Y^2)` is unstable in double
precision for ill-conditioned SPD matrices: off-commuting round-off in the
small-eigenvalue rows grows by `sqrt(lambda_max / lambda_min)` per step.

| SPD matrix (d=16) | Before `||A Y^2 - I||_inf` | After `||A Y^2 - I||_inf` |
|---|---:|---:|
| cond = 1e2 | 2.505e-12 | 8.882e-15 |
| cond = 1e4 | 2.485e-01 | 7.958e-13 |
| cond = 1e6 | 6.753e-01 | 2.910e-11 |
| cond = 1e8 | 7.380e-01 | 7.451e-09 |

The old iteration also diverged for >12 steps (`1.8e17` at 24 steps, NaN at 28).
`wubu_matrix_inv_sqrt_sym` now computes `A = V diag(w) V^T` with the cyclic Jacobi
eigensolver and returns `V diag(1/sqrt(w)) V^T`; non-SPD matrices return `-3`.
`wubu_jacobi_eigh_sym` now converges on a relative off-diagonal tolerance
(`1e-30 * scale^2`) with a 32-sweep cap instead of an absolute `1e-14` floor, which had
stopped before resolving tiny eigenvalues (d=32, cond=1e8 residual `5.31e-10` -> `4.66e-15`).

## 2. Curvature reparameterization roundtrip (`wubu_curvature_from_raw` / `wubu_raw_from_curvature`)

`wubu_raw_from_curvature` clamped the inverse softplus input at `1e-6`, capping the
recoverable raw curvature at `alpha ~ -13.8` (relative roundtrip error 54% at `alpha = -30`).
The clamp is now `1e-300` (and the `alpha > +-20` switch moved to `+-40` so the forward
softplus is exact in double precision there). The merge train keeps the config-driven
sanitization (`WuBuSpaceConfig.alpha_min`/`alpha_max`, default `[-60, 60]`; defaults are
configurable via `--curvature-alpha-*`), so the regression suite exercises the configured
range and checks out-of-range clamping.

| Alpha range | Before max roundtrip rel err | After max roundtrip rel err |
|---|---:|---:|
| `c_min=0`, alpha in `[-60, 60]` (configured range) | 8.0e-01 (outside old clamp) | 3.3e-16 |
| `c_min=0.05`, alpha in `[-8, 40]` | 1.3e-02 | 8.9e-16 |

## 3. Bounded origin exp-map tiny curvature (`wubu_exp_map_zero_bounded`)

For `sqrt(c) < 1e-12` the fallback returned elementwise `tanh(v)` (off-geodesic; error
`3.0e-01` at `v = (0.3, -0.7, 1.1, 0.2)`), now returns `v` (error `0`).

## Verification

```
make -j2 all && make -j2 fast
./scripts/check_all_headers.sh
make -j2 test_wubu_space && ./test_wubu_space
make -j2 test_math_plato_distill && ./test_math_plato_distill
```

`test_wubu_space`: 10/10 checks. `test_math_plato_distill`: 436/436 checks,
global FD max rel error (vector) `3.985e-10`, `dL/dc` `1.982e-08` (unchanged).
