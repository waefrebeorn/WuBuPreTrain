# WuBuMath geometry invariant audit (`--geo-audit`)

Status: implemented, wired behind config, **enabled by default**
(`geo_audit = 1`, `geo_audit_every = 100`, `geo_audit_tol = 1e-4`; owner order
2026-12-31 all-designs-on). Disable for a control run only by editing config.
Module: `include/wubu_geo_audit.h`, `src/wubu_geo_audit.c`.
Test: `tests/test_wubu_geo_audit.c` (`make test_wubu_geo_audit`).
Gate: `FE` in `scripts/wubu_regression_eval.sh` (manifest entry in `scripts/check_all_headers.sh`).

## What it checks

Every check compares a production Poincare-ball primitive against an independent
closed form or a central finite difference at deterministic probes (origin,
interior axis points, boundary-adjacent axis points, boundary-adjacent diagonal),
all thresholded by `--geo-audit-tol` (config default `1e-4`):

1. `wubu_riem_riemannian_grad` vs the closed-form `g_euc / lambda^2` and vs
   central finite differences of `0.5 * ||x - target||^2`, routing through
   `wubu_riem_fd_gradient_check` and `wubu_riem_fd_directional_check`
   (`src/wubu_riemann_opt.c:3025,3052`). The FD error is normalized by the
   matched max-component reference `max(1, max_i |g_i|)` (not the L2 norm).
   Probe step is scaled by the boundary slack `1 - c|x|^2`. The mutation test
   injects a wrong gradient map via `WuBuGeoAuditCfg.grad_fn` and asserts that
   `wubu_geo_audit_run` rejects it (`rc == 1`, `failures > 0`).
2. `exp_0/log_0` and `exp_p/log_p` round trips, Mobius addition closure/identity/
   inverse (`wubu_riem_mobius_add`), and distance identity/symmetry/triangle
   inequality (`wubu_riem_distance`).
3. Parallel transport norm preservation (`wubu_riem_tangent_norm`) and
   `PT(y->x) o PT(x->y) = I`.
4. Analytic curvature: scalar curvature `R = -c d (d-1)` of the conformal metric
   (`K = -c`, so `K = -1` at `c = 1`), from a central-difference Laplacian of
   `phi = log lambda`, and geodesic acceleration `x''(0) = -Gamma(p)[v,v]`
   checked both by a second difference of `exp_p` and by RK4 integration of the
   closed-form geodesic ODE against `wubu_riem_exp_p(T v)`.

All tolerances, probe geometry and RK4 steps live in `WuBuGeoAuditCfg` and the
`WuBuConfig` fields `geo_audit`, `geo_audit_every`, `geo_audit_tol`. The hook in
`src/wubu_model.c` (`wubu_model_geo_audit_hook`) runs in the CPU trainer loops
and the GPU trainer loops (`src/wubu_gpu_train_loop.c`) every N steps
(`geo_audit_every == 0` means every step, per the shared
`wubu_geo_audit_due` predicate), emits one
JSONL record on stderr, and breaks the run fail-closed on any failure. It never
mutates parameters, RNG state or scratch; default runs are arithmetic-identical.

## Measured (CPU, this tree)

- `./test_wubu_geo_audit`: PASS 38 FAIL 0; default audit `checks=187 failures=0
  max_rel_err=1.857e-06` (tol `1e-4`), boundary-adjacent probes (`r=0.99`), dim
  sweep 2/4/8, `c` sweep 0.25/1.0/2.0, tight-tolerance fail-closed, injected
  mutated-gradient rejection, matched FD normalization (single bad component
  `1.5e-4` rejected; old L2 normalization reported `7.5e-5`) and `every=0`
  every-step scheduling all pass.
- Gate `FE` is present in both `GATE_ORDER` and `SCHEDULE_ORDER` in
  `scripts/wubu_regression_eval.sh`; a startup check fails closed if any
  canonical gate is missing from the schedule.
- `make -j2 wubu-fast`: OK (CPU build, no CUDA device in this worktree).
- `./scripts/check_all_headers.sh`: header manifest includes `wubu_geo_audit.h`.

## Honest A/B status

The matched-token GPU A/B (seeds 42/43/44, >=2,000,000 tokens on
`data/wubu_train.txt`, held-out `data/wubu_val.txt` plus a fixed FineWeb slice,
Pareto metrics via `scripts/wubu_efficiency_pareto.py`) could **not** be run in
this worktree: there is no CUDA device (`nvidia-smi` absent) and the training /
validation corpora are not present. Because the audit only reads geometry and
never touches the step arithmetic, the parity claim is by construction
(identical gradient/parameter path whether the audit runs or not), not by a
measured run. The flag is enabled by default per owner order; the pending run is
queued under `## needs-gpu` in `docs/NOW.md` for the RTX 5050 host.
