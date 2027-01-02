# Poincare entailment-cone auxiliary loss (GAP-D030)

Status: WIRED, enabled by default (`entail_cone_weight = 0.05`,
`entail_cone_aperture = 0.5` rad, `entail_cone_grad_cap = 10`); CPU and CUDA paths. GPU matched-token A/B is
queued in [`docs/NOW.md`](NOW.md#needs-gpu) because this lane has no GPU.

## Contract

Reimplemented from the WuBuMath `src/tests/test_wubu_entail2.c` aperture
contract:

- For an interior parent point `p` with active curvature `c`, the geometric
  cone half-angle `0.5 * asin(2||p|| / (sqrt(1/c + ||p||^2) + ||p||))` lies in
  `(0, pi/2]`. `wubu_entail_cone_aperture_f64()` returns this same half-angle
  used by the gate and the loss (CPU and CUDA).
- A child lying on the inward radial direction from the parent is entailed.
- A far off-axis child at the same norm is not entailed.
- The pair loss is `max(0, theta - aperture)^2`, where `theta` is the angle
  between the parent-to-child displacement and the parent's inward radial
  direction. Entailed children have zero loss; off-axis children have a
  strictly larger positive loss.

The implementation reuses the live Poincare ball geometry. Each parent and
child span mean hidden vector is mapped smoothly into the active ball
(`r = rmax * ||h|| / (1 + ||h||)`, `rmax` derived from the config ball limit
and active curvature) and the analytic gradient of the cone loss backpropagates
through the projection into the token hidden states.

## Parent/child spans

`wubu_hierarchy_span_pairs()` extracts spans from document structure in the
byte stream:

- indentation (two spaces or one tab per level),
- Markdown heading levels (`#`, `##`, ...),
- list bullets (`-`, `*`, `+`) and numbered items (`1.`, `1)`).

A window without explicit document structure yields zero pairs and the cone
loss is a no-op for it. Consecutive unstructured prose lines are not a
parent/child hierarchy: pairing them pressed unrelated span centroids onto the
same radial direction and degraded the teacher that Gate AJ distills from
(agreement 0.5837 -> 0.8425, continuation accuracy 0.5312 -> 0.9375). The
design itself stays ON by default; only the bogus pairing was removed.

The trainer mean-pools the final hidden state over each parent and child span
and applies the cone loss over up to `WUBU_ENTAIL_MAX_PAIRS` pairs per window.

## Config and CLI

| Flag | `WuBuConfig` field | Default | Notes |
|---|---|---|---|
| `--entail-cone-weight F` | `entail_cone_weight` | `0.05` | `0` disables the auxiliary term |
| `--entail-cone-aperture R` | `entail_cone_aperture` | `0.5` rad | half-angle in `(0, pi/2]`; `0` falls back to the geometric WuBuMath aperture |
| `--entail-cone-grad-cap F` | `entail_cone_grad_cap` | `10` | per-pair gradient norm cap; `0` disables the cap |

The loss is an auxiliary training term only (`grad_accum != NULL`); held-out
BPC remains the pure cross-entropy metric so validation numbers are directly
comparable to controls.

## Deterministic regression test

`tests/test_entail_cone.c` (`make test_entail_cone`, Gate FL) checks:

1. Parent at norm `0.4`: aperture in `(0, pi/2]`; inward child entailed;
   off-axis child not entailed; entailed loss lower than off-axis loss.
   `aperture()` fed back into the predicate matches the auto gate across 64
   child angles and the boundary is at `aperture()`.
2. Analytic parent/child gradients match central finite differences, both for
   an explicit aperture and for the auto-aperture (`0`) path including the
   `dL/dalpha` term.
3. Document hierarchy span extraction recovers `Root -> Child A -> item` pairs.
4. `wubu_entail_cone_seq_loss_grad()` confines the auxiliary gradient to
   parent/child span rows and is exactly zero when `weight = 0`.
5. `wubu_preset()` enables the term by default; the live tiny-model
   forward/backward path is deterministic at `weight = 0` and changes the loss
   and gradient when enabled.
6. Checkpoint save/load round-trips `entail_cone_weight`,
   `entail_cone_aperture` and `entail_cone_grad_cap`, and a pre-cap checkpoint
   (fingerprint hashing only weight/aperture) still loads instead of failing
   closed with `-6`.
7. Gradient bound: `wubu_entail_cone_pair_loss_grad_capped()` bounds the
   pair-gradient **norm** to `<= cap`, keeps the loss unchanged, and `cap = 0`
   reproduces the uncapped gradient exactly; a near-coincident tiny span-mean
   fixture yields an uncapped norm `> 4*cap` and a capped norm `< 0.5*uncapped`
   (the direction-only cone gradient blows up like `1/||h||` and `1/||p-q||`).
8. `tests/test_wubu_gpu_kernel_parity.c` (`test_entail_cone_cap_parity`)
   checks the shared device math `wubu_kmath_entail_cone_cap_scale()` that the
   CUDA/HIP kernel calls against the CPU capped pair gradient (max_abs
   `2.4e-7`, SNR `151 dB`) and that the capped norm `<= cap`.
9. `tests/test_byte_patch.c` checks `WuBuTrainStats.max_grad_norm` (worst
   pre-clip gradient over every step) stays `< 1e5` (measured raw 1319,
   entropy 5.05), so a step-1 spike like `1.36e13` can no longer be hidden by
   grad clipping or later steps.

## GPU A/B (queued)

Matched-token GPU A/B seeds 42/43/44, >= 2,000,000 tokens/seed, held-out
`data/wubu_val.txt` and a fixed FineWeb slice, per-domain BPC and
`scripts/wubu_efficiency_pareto.py`:

- Win threshold: mean paired structured-domain BPC delta <= -0.005 with 95% CI
  upper bound < 0; no domain worse than +0.010 overall; entailment test passes.
- Exact commands and commit are under `## needs-gpu` in `docs/NOW.md`.
- No GPU BPC claim is made in this lane; BPC is reported, not used as a
  keep/drop gate (all designs remain ON by default per the 2026-12-31 order).
