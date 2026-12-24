# WuBuPreTrain v2 — Gap Audit & Fixes (Grounded in WuBuMath)

This document records every surface-level assumption found in v1 of `WuBuPreTrain` after reading the actual C11/Lean source code of `WuBuMath`, `wubuwizard`, `wubu-register-stacking`, `WuBuTiling`, and `WuBuHIVE`, together with the exact mathematical fix and verification gate in v2.

## 1. Boundary Clamping Wall (`max(c * ||x||^2) = 0.9980`)
- **v1 Gap**: v1 updated hyperbolic bias `m_bias` with Euclidean subtraction followed by a hard norm clamp, and had no radial regularization on shell embeddings. Every space slammed into `c * ||x||^2 = 0.9980`, destroying hyperbolic metric contrast and killing gradients.
- **Repo Grounding**: `WuBuMath/lean/WubuProofs/PoincareBall.lean`, `WuBuMath/src/math/wubu_parallel_transport.c`, `WuBuMath/src/train/wubu_riemannian_adam.c`.
- **v2 Fix**: Implemented true Riemannian Adam (`wubu_radam_step`) using exact inverse metric scaling `((1 - c||x||^2)^2 / 4)`, non-origin exponential retraction `exp_x^c`, parallel transport of momentum `P_{x_old -> x_new}(m) = (lambda_{x_old}/lambda_{x_new}) * gyr[x_new, -x_old] m`, interior-safe initialization, and an intrinsic conformal-volume regularizer `L_conf = -lambda_rad * log(1 - c * ||p||^2)`.
- **Verification Gate**: All 9 space/tier runs maintain healthy interior radii (e.g., Space A Shell 0 mean `0.292`, Space C Shell 0 mean `0.187` / Shell 1 mean `0.531`) with zero hard boundary clamping.

## 2. Euclidean Layers Masquerading as Hyperbolic Layers
- **v1 Gap**: v1 used an ordinary Euclidean `tanh(U1 * W_nest^T + b)` layer between `log_0` and `W_out`, lacked non-origin `exp_x`/`log_x`, lacked Thomas gyration `gyr[u,v]w`, lacked Möbius matrix-vector multiplication, had fixed curvatures `c_0, c_1`, and omitted `SO(d)` shell rotations.
- **Repo Grounding**: `WuBuMath/src/math/wubu_poincare_explog.c`, `wubu_mobius_add.c`, `wubu_parallel_transport.c`, `wubu_einstein_midpoint.c`, `wubuwizard/src/wubu_nest.c`.
- **v2 Fix**: Replaced the fake Euclidean hidden layer with exact `WuBuMath` operations:
  - Closed-form linear Thomas gyration `gyr[u, v]w` (exact orthogonal on `R^d`)
  - Exact non-origin `exp_x^c(v)`, `log_x^c(y)`, and parallel transport `P_{x->y}(v)`
  - Exact Möbius matrix-vector product `M (x)_c x` and Möbius bias `(+ )_c`
  - Exact Klein-Poincaré Einstein midpoint (`wubu_einstein_midpoint_poincare`)
  - Learnable orthogonal `SO(d)` rotations via Cayley transform `R = (I - A)(I + A)^{-1}` (`||R^T R - I||_F ~ 2e-15`)
  - Learnable curvatures `c_i = softplus(alpha_i) + 0.05` with analytical `dL/dc_i`
- **Verification Gate**: All hyperbolic axioms pass to `< 1e-12` (`exp_x(log_x(y)) == y`, geodesic speed, left gyroassociativity, parallel transport isometry, Einstein midpoint equidistance, `SO(d)` shell transition isometry).

## 3. Unverified Hyperbolic Backward Passes
- **v1 Gap**: v1 approximated Möbius bias backward by dropping the conformal Jacobian and had zero finite-difference gradient tests.
- **v2 Fix**: Derived and implemented exact analytical backward passes for `exp_0` (`dv, dc`), `log_0` (`dy, dc`), `mobius_add` (`du, dv, dc`), `mobius_matvec` (`dM, dx, dc`), shell transition (`dx, dc0, dc1`), and Cayley `SO(d)` (`dP`).
- **Verification Gate**: Central finite-difference checks (`eps = 1e-6`) pass with `< 1e-6` max error on every single differentiable op in `tests/test_wubu_pretrain.c`.

## 4. Cosmetic `WuBuTiling`, `WuBuRegister`, and `WuBuHive` Integration
- **v1 Gap**:
  - `WuBuTiling` only bounded tile scratch while allocating full-batch activations in RAM.
  - `WuBuRegister` lacked asymmetric group quantization and packed hot-path matrix storage.
  - `WuBuHive` never exercised `WuBuHiveStore` skipfield/freelist elasticity or slot generation counters during training.
- **Repo Grounding**: `WuBuHIVE/include/wb_hive.h` & `wb_budget.h`, `WuBuTiling/include/wubu_tiling.h`, `wubu-register-stacking/tests/f16_quant_slots.c`.
- **v2 Fix**:
  - Added `WuBuNamedBudget` (`wb_budget.h` semantics) + memory-budgeted micro-batch activation checkpointing (`wubu_tile_choose_microbatch`), recomputing hyperbolic shell states during backward so `peak_working_bytes = tile_scratch + micro_batch_acts <= working_budget_bytes` strictly.
  - Added `WuBuPackedMatrixF16`, asymmetric `8x uint8` group quantization, and `divides_16cell_reg` slot-alignment check.
  - Added per-slot generation counters (`gen`) to `WuBuHiveStore` and live O(1) elastic `wubu_compute_hive_drop_worker` / `wubu_compute_hive_add_worker` tested mid-training on the Hive-Compute tier (`W=4 -> W=3 -> W=4`) with zero pointer relocation.

## 5. Memorization Without Held-Out Generalization
- **v1 Gap**: v1 evaluated only on training data, hiding overfitting and masking real `f16` vs `f32` quantization deltas.
- **v2 Fix**: Added held-out validation splits on all 3 spaces (Shakespeare 240/60, Goku 2D 24/8 unseen phases, Cross-Modal Joint 96/24) and reported honest Tiny (`f16`-reg) vs Mid/Hive (`f32`) differences (`~4e-4 .. 6e-4`).
