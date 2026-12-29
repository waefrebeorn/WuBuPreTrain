# Wave 7B — Plato's Key Manifold Absorption & Multi-Teacher Hyperbolic Distillation

This wave implements `include/wubu_plato_absorb.h` in pure C11
(`src/wubu_plato_absorb.c`) with exhaustive regression coverage
(`tests/test_plato_absorb.c`). The engine absorbs external embedding spaces and
multi-teacher distributions into WuBu's nested Poincaré ball manifold.

Every curvature, clamp ratio, temperature, tolerance, bandwidth and step size is
supplied through configuration structs or function arguments. No version labels
and no hardcoded manifold hyperparameters exist in the implementation.

## The 35 Upgrades

### Poincaré ball geometry (1–7)

1. **Curvature-safe origin exponential map** — `wubu_absorb_exp0` computes
   `exp_0^c(v) = tanh(√c‖v‖)·v / (√c‖v‖)` and enforces the interior bound
   `√c‖x‖ < max_norm_ratio`.
2. **Curvature-safe origin logarithmic map** — `wubu_absorb_log0` computes the
   inverse `log_0^c(x) = atanh(√c‖x‖)·x / (√c‖x‖)` with an `eps`-derived argument
   clamp and a smooth small-norm branch.
3. **Numerically stable geodesic distance** — `wubu_absorb_dist` evaluates
   `d_c(x,y) = acosh(1 + 2c‖x−y‖² / ((1−c‖x‖²)(1−c‖y‖²))) / √c` with denominator
   floors and non-finite rejection.
4. **Factorised analytical geodesic gradient** — `wubu_absorb_dist_grad` returns
   the distance and writes `∂d_c/∂x` in a form that stays finite as `x → y`
   (no `0/0` singularity). Verified against central finite differences.
5. **Möbius addition with denominator floor** — `wubu_absorb_mobius_add` applies
   the closed-form gyrovector sum with a positive denominator floor, temporary
   storage for safe aliasing, and a final interior re-clamp.
6. **Direction-preserving interior clamp** — `wubu_absorb_clamp` rescales
   out-of-ball vectors onto `√c‖x‖ = max_norm_ratio` without rotating them.
7. **Hyperbolic Fréchet (Karcher) mean** — `wubu_absorb_frechet_mean` performs a
   non-origin `exp`/`log` fixed-point flow, initialised from the clamped
   Euclidean mean, with an Armijo-style backtracking line search on total
   squared geodesic dispersion. The line search makes the dispersion
   monotonically non-increasing and converges to the Karcher minimizer even on
   dispersed point sets (a unit-step flow can oscillate between iterates).

### Log-map alignment and Riemannian Procrustes (8–17)

8. **External teacher ingestion** — teacher embeddings may be Euclidean or a
   Poincaré ball in `teacher_curvature`; ball teachers are log-mapped into their
   tangent space before fitting.
9. **Curvature-aware student lifting** — student anchors may be Euclidean or a
   ball in `student_curvature`; they are mapped into the target ball in
   `target_curvature` without double projection.
10. **Optional tangent-space centering** — `center_tangent` subtracts the
    teacher/student tangent means before fitting; `teacher_mean_out`,
    `student_mean_out` and their norms are reported.
11. **One-sided Jacobi SVD Procrustes** — dense `dim × dim` cross-covariance SVD
    with basis completion for rank-deficient directions, producing an
    orthogonal `R = U Vᵀ` without external linear-algebra dependencies.
12. **Isotropic scale fitting** — `fit_scale` solves the least-squares tangent
    scale `scale = Σσ / ‖X‖_F²`; fixed scale (1.0) is honoured when disabled.
13. **Relative singular-value truncation** — `truncate_tol` drops small singular
    directions from the scale and condition-number accounting.
14. **Two-pass modified Gram–Schmidt QR re-orthogonalization** — `refine_qr`
    restores orthogonality of `R` to machine precision even for ill-conditioned
    covariance matrices.
15. **Orthogonality diagnostic** — `ortho_err = ‖RᵀR − I‖_F` is measured and
    reported on every alignment.
16. **Complete alignment report** — `WuBuAbsorbAlignReport` records scale,
    orthogonality, mean tangent error, mean geodesic error, `max_bn2`, CKA before
    and after, min/max singular values, condition number, mean norms and QR use.
17. **Reusable fitted transform** — `wubu_absorb_apply` applies a fitted
    `(R, scale, means)` to new teacher batches, reproducing the alignment lift
    exactly.

### CKA similarity (18–19)

18. **Linear tangent-space CKA** — `wubu_absorb_cka` log-maps ball inputs when a
    positive curvature is supplied and computes centred HSIC CKA in `[0, 1]`.
19. **Geodesic-RBF CKA** — with `geodesic_gram = true`, computes doubly centred
    HSIC over `exp(−d_c(x,y)² / 2σ²)` Gram matrices with configurable bandwidth
    `sigma`.

### Curvature-adaptive multi-teacher gating (20–22)

20. **Curvature-error softmax gate** — `wubu_absorb_gate` scores each teacher
    with `(log prior_k − gate_beta · curvature_k · align_error_k) / T` and
    returns a numerically stabilised softmax.
21. **Optional log-prior weighting** — a per-teacher prior weight vector is
    supported; `NULL` applies a uniform prior.
22. **Gate diagnostics** — outputs Shannon entropy and effective teacher count
    `exp(H)` for monitoring multi-teacher diversity.

### Hyperbolic multi-teacher distillation (23–28)

23. **Squared-geodesic representation distillation** —
    `wubu_absorb_distill_grad` minimises `½·d_c(s_i, t_i)²` averaged over
    anchors and teachers with exact gradients.
24. **Temperature-scaled KL logit distillation** — applies `T²·KL(p_t‖q_s)` with
    numerically stable softmax log-probabilities and exact logit gradients.
25. **Teacher curvature re-lifting** — when `teacher_curvature` differs from the
    student curvature, teacher balls are log-mapped and re-lifted into the
    student ball with the configured interior clamp.
26. **Teacher weight normalisation** — optional teacher weights are validated,
    normalised to sum to one, and default to uniform when `NULL`.
27. **Global gradient-norm clipping** — `grad_clip_norm` caps the joint L2 norm
    of representation and logit gradients without changing the reported loss.
28. **Separable loss and optional gradient buffers** — representation and KL
    contributions are reported independently, and either gradient buffer may be
    `NULL` when only loss evaluation is needed.

### Contrastive and relational objectives (29–32)

29. **Hyperbolic InfoNCE** — `wubu_absorb_infonce_grad` computes the mean
    InfoNCE loss over one positive and `n_neg` negatives per anchor together
    with a max-stabilised analytical gradient.
30. **Zero-negative support** — `n_neg = 0` is handled as the degenerate uniform
    target (zero contribution) instead of failing.
31. **Relational distance-preservation stress** —
    `wubu_absorb_relational_grad` minimises the mean squared geodesic distance
    discrepancy; because the Poincaré metric is position dependent, the gradient
    for each pair's second endpoint is evaluated directly rather than negated.
32. **Normalized stress diagnostic** — returns
    `√(Σ(d_s − d_t)² / Σ d_t²)` alongside the unnormalised loss.

### Progressive ball-grafting absorption (33–35)

33. **Geometric curvature annealing** — `wubu_absorb_graft_schedule` anneals
    curvature from `c_start` to `c_end` geometrically over `total_steps`.
34. **Progressive radius ramp and schedule-sized subsets** — `warmup_steps`
    ramps the graft radius to full; each step selects
    `ceil(radius_fraction · n_new)` new targets deterministically.
35. **Deterministic replay and anti-forgetting guard** — `wubu_absorb_graft_init`
    builds a seeded replay subset with positive weights; `wubu_absorb_graft_step`
    proposes tangent-space grafts, measures weighted geodesic anchor loss on a
    step-rotated replay view, rejects regressions beyond `forget_tol` with full
    rollback, and tracks accepted/rejected counts plus best anchor loss.

## Numerical stability invariants

- All public entry points validate arguments and reject non-finite inputs.
- All denominators use caller-supplied `eps` floors (`(1 − c‖x‖²)`, Möbius
  denominator, softmax log-sum-exp, HSIC denominators).
- Log maps clamp `√c‖x‖` to `1 − eps`; exp maps clamp to `max_norm_ratio`.
- All partially-allocated buffers are released on every error path.

## Verification

- `make clean && make -j4 all && make -j4 fast` — 0 warnings under `-Werror`.
- `make test` — runs `test_plato_absorb` (246 assertions) alongside the existing
  WuBu suite.
- `make san` — runs `test_plato_absorb_san` under ASan + UBSan + LSan with zero
  leaks and zero UB.
- `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` — full regression gate.
- Direct invocations:
  - `gcc -std=c11 -O2 -Wall -Wextra -Werror -Iinclude tests/test_plato_absorb.c src/wubu_plato_absorb.c -lm`
  - `gcc -std=c11 -fsanitize=address,undefined,leak -g -Wall -Wextra -Werror -Iinclude tests/test_plato_absorb.c src/wubu_plato_absorb.c -lm`
