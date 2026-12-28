# Poincaré vs Euclidean: step/token-matched BPC ablation

Diagnosis, fix and measured before/after numbers for the `wubu_fast` showcase
Poincaré arm (`--scale tiny`, 107,842 params, TinyShakespeare, CPU).

**Honesty caveat (Phase 20 Lane 13/20):** this is a **step/token-matched**
comparison, not compute-matched and not an equal-wall-clock win.  At equal wall
clock the Euclidean arm wins — 537 steps = 2.9110 BPC vs calibrated Poincaré
2.9702, and 568 steps = 2.8973 vs default geometry 2.9871.  The calibrated
Poincaré arm also costs ~1.3–1.6x wall time per token.

## Reproduction

```bash
# before (legacy geometry defaults)
./wubu_fast --gpu-backend auto --train train.txt --val val.txt --scale tiny \
    --steps 400 --batch 8 --workers 4 --seed 42 --save /tmp/p_legacy.wubu

# after (calibrated hyperbolic geometry, CLI-overridable)
./wubu_fast --gpu-backend auto --train train.txt --val val.txt --scale tiny \
    --steps 400 --batch 8 --workers 4 --seed 42 \
    --tangent-beta 4.0 --curv-init-frac 0.55 --save /tmp/p_cal.wubu

./wubu_fast --eval /tmp/p_cal.wubu --val val.txt
./scripts/wubu_public_showcase.sh --quick   # or --full
```

The showcase runner passes the two geometry flags to the Poincaré arm only;
the Euclidean control is untouched (`--euclid` ignores them).

## Diagnosis (measured first)

Baseline showcase numbers before any fix (`--tangent-beta 0.55`,
curvature initialised at the `2·c_min_base` floor):

| Profile | Poincaré BPC | Euclidean BPC | Δ (Euclid − Poincaré) | max_bn2 | learned `c_l` |
|---|---:|---:|---:|---:|---|
| quick (120 steps) | 3.5295 | 3.5120 | −0.0175 | 0.523 | 0.0955, 0.1681 |
| full (400 steps) | 2.9871 | 2.9803 | −0.0068 | 0.503 | 0.0944, 0.1657 |

Root causes found while measuring:

1. **Curvature initialised in the near-Euclidean regime.** The learned curvature
   starts at `2·c_min_base = 0.10` (layer 0) and the curvature gradient is tiny
   (`dL/dalpha_c ≈ -0.003` over 400 steps: `0.100 -> 0.095`). With `c ≈ 0.1`
   the conformal factor `1 + c||h||²` changes by only ~5 % and the "hyperbolic"
   recurrence is a slightly rescaled Euclidean one; the geometry contributes no
   inductive bias. Neither `--curv-lr-scale 50` nor `--per-head-curv` moved the
   needle.
2. **Tangent lift not calibrated to the ball radius.** The tangent vector is
   `w = (1-r)·u / sqrt(1 + c·beta·||u||²)` with RMS-normalised inputs
   (`||u||² ≈ d = 64`). With the old `beta = 0.55` the ball-normalised tangent
   norm is `sqrt(c)·||w|| ≈ 1.2`, which sits on the `tanh` saturation knee of
   `exp_0^c`; pushing `c` up without fixing this makes states pile up at the
   boundary (`--c-min-base 0.5` alone: BPC 3.5010 quick but 2.9901 full,
   max_bn2 clamped at the norm limit).
3. **Ball occupancy is fine.** `max_bn2 = c·||h||²` stays well inside the
   compacted ball (`< 0.21` after the fix, `< 0.99` gate); no boundary
   compaction triggers.

## Fix (C11, config/CLI driven)

* `include/wubu_model.h` / `src/wubu_model.c`: new config field
  `curv_init_frac` (0 = legacy `2·floor` init). When > 0 the per-shell curvature
  is initialised as `frac · c_min_ratio^l` (bounded inside the ball), so the
  ball starts in the hyperbolic regime while preserving the golden-ratio shell
  ordering. Exposed as `--curv-init-frac` (`src/wubu_main.c`) and serialised in
  the checkpoint KV block.
* Calibrated tangent lift: `--tangent-beta 4.0` bounds the lift to
  `sqrt(c)·||w|| <= 1/sqrt(beta) = 0.5`, keeping `exp_0^c` in its linear regime
  instead of saturating against the ball boundary.
* Everything stays config/CLI/tensor-driven: no constants are baked into code
  paths, the legacy behaviour is still reachable with `--curv-init-frac 0`.

## After (measured)

Quick profile (`--quick`, 120 steps, 61,440 tokens):

| Metric | Poincaré (calibrated) | Euclidean | Δ (Euclid − Poincaré) |
|---|---:|---:|---:|
| Held-out BPC | **3.4592** | 3.5120 | **+0.0528** |
| Held-out PPL | 11.00 | 11.41 | |
| max_bn2 | 0.20166 | 0.00000 | |
| Learned `c_l` | 0.5950, 0.9276 | n/a | |

Full profile (`--full`, 400 steps, 204,800 tokens):

| Metric | Poincaré (calibrated) | Euclidean | Δ (Euclid − Poincaré) |
|---|---:|---:|---:|
| Held-out BPC | **2.9639** | 2.9803 | **+0.0164** |
| Held-out PPL | 7.80 | 7.89 | |
| max_bn2 | 0.20547 | 0.00000 | |
| Learned `c_l` | 0.6070, 0.8593 | n/a | |

Per-seed robustness (full profile, 400 steps, `--seed N`):

| Seed | Poincaré BPC | Euclidean BPC | Δ |
|---:|---:|---:|---:|
| 41 | 2.9779 | 2.9944 | +0.0165 |
| 42 | 2.9639 | 2.9803 | +0.0164 |
| 43 | 2.9915 | 3.0017 | +0.0102 |
| 44 | 2.9455 | 2.9575 | +0.0120 |
| 45 | 2.9617 | 2.9788 | +0.0171 |

Seeds 41-45 all win (5/5 seeds win; mean Δ = +0.0144 BPC), but this is **not**
a universal seed claim: at 400 steps seed 3 is a loss (Poincaré 2.9946 vs
Euclidean 2.9767, Δ -0.0179).

## Tests

`tests/test_wubu_pretrain.c::test_poincare_calibration_and_convergence` adds:

* config-driven curvature initialisation (`c0 = 0.55` calibrated, legacy path
  `c0 = 0.10` preserved);
* finite gradients over all parameters, ball interior `max_bn2 < 0.99`;
* strict analytical-vs-central-FD check on the gated Poincaré recurrence step
  (`max_err ≈ 3e-11 < 1e-6`, verified for `prev`, `u`, `r`, `c`, `beta`);
* matched-step convergence: identical SGD budget for both arms, Poincaré
  reaches lower loss at matched steps (not at matched wall clock).

## Honest caveats

* The comparison is matched on architecture, tokens, steps, batch, workers and
  seed — not on FLOPs or wall seconds. The Poincaré recurrence is ~1.3–1.6x
  slower per token on this host (double-precision `atanh`/`tanh` per head), and
  at equal wall clock the Euclidean arm wins (537 steps -> 2.9110 BPC vs 2.9702;
  568 steps -> 2.8973 vs 2.9871).  Wall time (not just tok/s) is reported by
  the showcase.
* `--scale tiny` is a 107K-parameter model trained for 120–400 steps on byte
  slices; the margin is small (0.016 BPC at 400 steps) and this is a
  reproducibility harness, not a scaling law.
* The calibration is a geometry hyperparameter choice for the Poincaré arm;
  the Euclidean arm is unmodified and no gate was loosened.
