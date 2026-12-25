# Wave 8D Riemannian Optimizer, Curvature Scheduling & Stability

Self-contained Riemannian optimization suite for nested Poincare balls
`B_c^d`: Riemannian AdamW with exact parallel transport of first and second
moment fields across nested shell curvatures, tangent-space Muon with
Newton-Schulz orthogonalization, SOAP/Shampoo Kronecker preconditioning,
adaptive shell-curvature homeostat with boundary repulsion, K-FAC Fisher
scaling, gradient-noise batch/LR control, and manifold EMA via the
Einstein midpoint.

New files only (no existing source, header, Makefile, test or script was
modified):

- `include/wubu_riemann_opt.h` -- public C11 API and configuration structs
- `src/wubu_riemann_opt.c` -- implementation (libc + libm only)
- `tests/test_riemann_opt.c` -- deterministic and convergence test suite
- `docs/WAVE8D_RIEMANN_OPT.md` -- this document

Timeless naming, no version-coded symbols or filenames. Every curvature,
schedule, gain, decay, damping, radius, tolerance and threshold lives in a
caller-supplied configuration struct or tensor; the `*_cfg_default()` helpers
only supply overridable defaults and nothing is compiled in as a manifold
constant.

## Exact W2500 improvements (35/35)

| ID | Upgrade | Public API | Test |
|---|---|---|---|
| W2500-2600 | Exact parallel transport of the first moment across Poincare balls | `wubu_riem_parallel_transport`, `wubu_riem_adam_step` | `test_adamw_moments` |
| W2500-2601 | Exact parallel transport of the second-moment root field | `wubu_riem_adam_step` | `test_adamw_moments` |
| W2500-2602 | Decoupled geodesic weight decay toward the origin | `wubu_riem_decoupled_weight_decay` | `test_adamw_convergence` |
| W2500-2603 | Conformal gradient preconditioner + Riemannian tangent clip | `wubu_riem_riemannian_grad`, `wubu_riem_clip_tangent` | `test_adamw_moments` |
| W2500-2604 | Bias-corrected Riemannian AdamW with AMSGrad envelope and `exp_x` retraction | `wubu_riem_adam_step` | `test_adamw_moments`, `test_adamw_convergence` |
| W2500-2605 | Nested-curvature shell rebind (homothety transport of moments) | `wubu_riem_adam_rebind_curvature` | `test_adamw_rebind` |
| W2500-2606 | Tangent-space Muon projection (parallel transport to/from origin) | `wubu_riem_muon_step` | `test_muon` |
| W2500-2607 | Configurable Newton-Schulz polar orthogonalization | `wubu_riem_newton_schulz` | `test_newton_schulz` |
| W2500-2608 | Muon momentum with exact parallel transport | `wubu_riem_muon_step` | `test_muon` |
| W2500-2609 | Spectral-norm normalized Muon step scaling | `wubu_riem_spectral_norm`, `wubu_riem_muon_step` | `test_muon` |
| W2500-2610 | Cautious sign-agreement tangent mask | `wubu_riem_cautious_mask` | `test_newton_schulz` |
| W2500-2611 | Symmetric Jacobi eigensolver for SOAP eigenbases | `wubu_riem_jacobi_eigh` | `test_jacobi` |
| W2500-2612 | Shampoo Kronecker covariance factors and inverse-root damping | `wubu_riem_soap_init`, `wubu_riem_soap_step` | `test_soap` |
| W2500-2613 | SOAP rotated-space Adam moment update | `wubu_riem_soap_step` | `test_soap` |
| W2500-2614 | Eigenbasis refresh cadence with moment rebasing | `WuBuRiemSoapCfg.eig_interval`, `wubu_riem_soap_step` | `test_soap` |
| W2500-2615 | Parallel transport of orthonormal Kronecker frames | `wubu_riem_transport_frame` | `test_soap` |
| W2500-2616 | Adaptive shell-curvature PID homeostat on `chi = sqrt(c)||x||` | `wubu_riem_homeostat_init`, `wubu_riem_homeostat_step` | `test_curvature` |
| W2500-2617 | Boundary-repulsion barrier with gradient injection | `wubu_riem_boundary_barrier` | `test_curvature` |
| W2500-2618 | Warmup/cosine curvature annealing with floor and ceiling | `wubu_riem_curvature_anneal` | `test_curvature` |
| W2500-2619 | Geometric curvature floor ladder across shells | `wubu_riem_curvature_floor_ladder` | `test_curvature` |
| W2500-2620 | Curvature clamp and upper cap | `wubu_riem_curvature_cap` | `test_curvature` |
| W2500-2621 | Learnable softplus curvature reparameterization + analytic derivative | `wubu_riem_curvature_from_raw`, `wubu_riem_curvature_grad_raw` | `test_curvature` |
| W2500-2622 | Shell curvature min/max/mean/spread and collapse telemetry | `wubu_riem_curvature_stats` | `test_curvature` |
| W2500-2623 | K-FAC diagonal Fisher scaling with damping and clip | `wubu_riem_kfac_diag_scale` | `test_kfac` |
| W2500-2624 | K-FAC low-rank SPD inverse root with rank truncation | `wubu_riem_spd_inv_root` | `test_kfac` |
| W2500-2625 | K-FAC Kronecker factor application with trust-region clip | `wubu_riem_kfac_factor_apply`, `wubu_riem_trust_clip` | `test_kfac` |
| W2500-2626 | Two-microbatch gradient-noise-scale estimator | `wubu_riem_noise_init`, `wubu_riem_noise_observe` | `test_noise` |
| W2500-2627 | Noise-driven batch-size controller | `wubu_riem_noise_batch_next` | `test_noise` |
| W2500-2628 | Noise-adaptive learning-rate controller | `wubu_riem_noise_lr` | `test_noise` |
| W2500-2629 | Manifold EMA via Einstein midpoint on nested balls | `wubu_riem_ema_init`, `wubu_riem_ema_update`, `wubu_riem_ema_apply` | `test_ema` |
| W2500-2630 | Bias-corrected EMA warmup weighting | `wubu_riem_ema_effective_decay` | `test_ema` |
| W2500-2631 | Adaptive Riemannian gradient clipping with EMA envelope | `wubu_riem_grad_clip_init`, `wubu_riem_grad_clip_scale` | `test_grad_clip` |
| W2500-2632 | Riemannian backtracking Armijo line search along `exp_x` | `wubu_riem_line_search` | `test_line_search_and_fd` |
| W2500-2633 | Central finite-difference ambient and Riemannian directional checks | `wubu_riem_fd_gradient_check`, `wubu_riem_fd_directional_check` | `test_line_search_and_fd` |
| W2500-2634 | Stability telemetry and long-run boundary safety diagnostics | `wubu_riem_telemetry` | `test_telemetry_and_stability` |

All 35 items are implemented: **35/35**.

## Before / after measurement

- Before: the four files above did not exist; the repository had 0 dedicated
  Riemannian AdamW/Muon/SOAP/K-FAC/noise/EMA tests in this self-contained
  form.
- After: 35/35 IDs implemented and covered by **770 assertions**, 770 pass,
  0 fail, 0 warnings under `-Wall -Wextra -Werror`, 0 ASan/UBSan/LSan findings,
  0 leaks, and **15/15** repository regression gates pass with
  `STRICT_TIMELESS=1`.

## Measured convergence and stability numbers

Command (optimized):

```bash
gcc -std=c11 -O2 -Wall -Wextra -Werror -Iinclude \
  src/wubu_riemann_opt.c tests/test_riemann_opt.c -lm -o /tmp/test_riemann_opt
/tmp/test_riemann_opt
```

Command (sanitized):

```bash
gcc -std=c11 -fsanitize=address,undefined,leak -g -Wall -Wextra -Werror -Iinclude \
  src/wubu_riemann_opt.c tests/test_riemann_opt.c -lm -o /tmp/test_riemann_opt_san
ASAN_OPTIONS=detect_leaks=1:abort_on_error=1 \
UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 /tmp/test_riemann_opt_san
```

Both builds report `[summary] pass=770 fail=0 total=770`.

Representative measured values (identical in both builds):

- Riemannian AdamW quadratic objective: `0.12375000 -> 0.00000000`
  (`ratio=0.000000`, `max_chi=0.302961`, 300 steps, `c=0.5`)
- Decoupled geodesic weight decay: norm `0.458258 -> 0.436869`
- Newton-Schulz quintic residual `0.322369`; cubic config residual `2.451e-16`
- Riemannian Muon quadratic distance squared: `0.21020000 -> 0.00052045`
  (first step `0.20046979`)
- Jacobi eigensolver: orthogonality error `8.882e-16`, reconstruction error
  `3.109e-15`
- SOAP objective: `0.12510000 -> 0.04947851` (`ratio=0.395512`)
- Transported Kronecker frame Gram error: `1.110e-16`
- Curvature homeostat: `chi 0.7483 -> 0.4960` from above (`c=0.43930`);
  `chi 0.1673 -> 0.5200` from below
- K-FAC inverse-root error versus dense inverse: `3.636e-10`
- Gradient-noise estimator: `2.0000` for the synthetic two-batch case;
  `0.0000` for identical gradients; LR scaling `0.5000` at equal noise
  reference and `1.0000` at zero noise
- Adaptive gradient clipping: spike scale `0.4000`, floor scale `0.1000`
- Central-FD ambient gradient max error: `5.264e-11`
- Central-FD Riemannian directional error: `1.673e-10`
- 1000-step stability run: `max_chi=0.694181`, `min_slack=0.518112`,
  `final_chi=0.382651` (finite, strictly inside the ball)

## Verification gates

- `make clean && make -j4 all && make -j4 fast`: 0 warnings
- `make -j4 test`: 1389 passed, 0 failed
- `make -j4 san`: 1389 passed, 0 failed, 0 sanitizer findings
- `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh`: 15 passed, 0 failed
