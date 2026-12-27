# Wizard Geodesic Teacher-Logit Blending

Phase 12 Lane 4 adds config-selected geodesic teacher-logit blending to the
wizard distillation pipeline. Instead of averaging several teacher logit
vectors arithmetically, the default blend maps each teacher's centered logit
direction onto the Poincaré ball, takes the exact Einstein midpoint
(Klein-coordinate gyrocentroid), and maps the result back through `log_0`.

## Code Paths

- `include/wubu_wizard_distill.h` / `src/wubu_wizard_distill.c`:
  - `WuBuWizardBlendMode` (`FLAT`, `TANGENT`, `GEODESIC`)
  - `WuBuWizardTeacherModality` (`LOGITS`, `PROBS`)
  - `WuBuWizardLogitBlendConfig`, `WuBuWizardTeacherLogit`
  - `wubu_wizard_distill_blend_logits(...)` — fail-closed blend primitive
  - `WuBuWizardDistillConfig.{teacher_ensemble, blend_mode, blend_normalize,
    blend_curvature, blend_max_norm_ratio, blend_temperature}`
  - multi-teacher ensemble training + per-position blend inside
    `wubu_wizard_distill_run(...)` (single-teacher runs take the unchanged
    legacy path)
- `src/wubu_wizard_main.c`: live CLI mode
  `wubu_wizard_train --distill --donor PATH --blend-mode geodesic
  --teacher-ensemble N ...`.
- `include/wubu_model.h` / `src/wubu_model.c`: additive helpers
  `wubu_seq_logits_all` (all-position teacher logits) and
  `wubu_seq_distill_target_grad` (temperature-scaled KL gradient against a
  caller-supplied blended logit target).
- `tests/test_wizard_geodesic_blend.c`,
  `scripts/wubu_wizard_geodesic_blend_gate.py`, Makefile target
  `eval-wizard-blend`.

## Blend Algorithm

1. Validate configuration and every teacher view. Missing logit tensors
   (`NULL`), unknown modalities, non-positive/non-finite weights, and any
   non-finite logit return `-1` without writing a result.
2. Convert each view to a logit vector. `PROBS` views are normalized to a
   distribution, floored at `eps`, and converted to log probabilities.
3. `FLAT` returns the weighted arithmetic mean (historical baseline).
4. `TANGENT` projects each centered vector through `exp_0`, maps it back
   through `log_0`, and averages in the tangent space at the origin.
5. `GEODESIC` maps each centered vector through `exp_0` (config-driven
   curvature and interior radius), builds the Einstein midpoint with
   `wubu_einstein_midpoint_poincare`, and maps back through `log_0`.
6. With `blend_normalize=1` each teacher direction is unit-normalized before
   the lift, and the final direction is rescaled to the weighted mean of the
   original centered norms. This makes heterogeneous-confidence teachers cast
   comparable votes instead of letting one high-magnitude teacher dominate a
   flat average.

No manifold curvature, radius, temperature, or blend weight is hardcoded:
everything comes from `WuBuWizardDistillConfig` / `WuBuWizardLogitBlendConfig`
and the CLI flags.

## Measured Results

Fast feature verification in this worktree (`make -j4 wubu_wizard_train
test_wizard_geodesic_blend` then `make eval-wizard-blend`):

| Check | Measured | Bar |
| --- | --- | --- |
| `reference_max_rel_err` (independent Klein/Einstein oracle) | `7.00e-17` | `<= 1e-5` |
| `teacher_agreement_gain` (controlled heterogeneous-confidence probe) | `0.2676` | `>= 0.02` |
| `heldout_bpc_gap` (geodesic - flat, blend test pipeline) | `-0.4005` | `<= 0.03` |
| `cli_heldout_bpc_gap` (geodesic - flat, live CLI A/B) | `-0.3406` | `<= 0.03` |
| `determinism_diff` (loaded parameter bytes across replays) | `0` | `== 0` |
| `rollback_restored` / `rollback_bytes_differ` | `true` / `0` | `true` / `0` |
| non-finite / invalid modality / missing tensor rejected | all `true` | all `true` |

Live CLI A/B numbers from the gate (3 deterministic teachers, 24 distillation
steps, 2048 held-out bytes): flat `student_bpc=6.728200469`,
geodesic `student_bpc=6.387619585`; both report
`rollback_restored=true`. The blend test pipeline reports flat
`student_bpc=6.482587480`, geodesic `student_bpc=6.082046119`.

## Fail-Closed Contract

`wubu_wizard_distill_blend_logits` rejects:

- `NULL` logit pointers (missing tensors),
- any modality other than `WUBU_WIZARD_MODALITY_LOGITS` or
  `WUBU_WIZARD_MODALITY_PROBS`,
- negative probability values or zero probability mass,
- `NaN` / `Inf` logits, weights, or configuration values,
- non-positive weights and invalid curvature / radius / temperature bounds.

The wizard run treats a rejected blend, non-finite target, failed rollback, or
failed hard gate as a loud failure (`status < 0`, non-zero CLI exit).

## Sources

- Yang et al., *Logit Distillation on Manifolds: Mapping by Learning*,
  arXiv:2606.00771 — geometry-aware logit alignment via learned manifold
  mappings: <https://arxiv.org/abs/2606.00771>
- Khrulkov et al., *Hyperbolic Image Embeddings* (CVPR 2020) — Poincaré-ball
  geodesics and the Einstein midpoint / hyperbolic averaging formula used by
  the blend: <https://openaccess.thecvf.com/content_CVPR_2020/papers/Khrulkov_Hyperbolic_Image_Embeddings_CVPR_2020_paper.pdf>
- CSIRO Robotics, *L3DMC mixed-curvature distillation* — Poincaré ball
  `exp_0` / `log_0` representation alignment and temperature-scaled KL:
  <https://github.com/csiro-robotics/L3DMC/blob/main/mixed_curvature_distillation_latest.py>
- *Hyper-ICL: Attention Calibration with Hyperbolic Anchor Distillation* —
  Lorentz/hyperbolic geodesic distillation loss:
  <https://arxiv.org/html/2606.04434v1>
- MulDE, *Multi-teacher Knowledge Distillation for Low-dimensional Knowledge
  Graph Embeddings* — multi-teacher hyperbolic distillation with adaptive
  weighting: <https://arxiv.org/abs/2010.07152>
- *HACD: Heterogeneous Asymmetric Contrastive Distillation* — notes that
  heterogeneous teachers differ in logit offset, scale, and sharpness, which
  motivates direction normalization before blending:
  <https://arxiv.org/html/2611.10672v1>
- *DTDES-KGE: Dual Teachers with Distinct Embedding Spaces* — reconciling
  Euclidean and hyperbolic teacher spaces for distillation:
  <https://aclanthology.org/2025.findings-emnlp.262.pdf>

## Honest Caveats

- All measurements use the deterministic synthetic corpus and tiny CPU
  models; they are not production-checkpoint BPC numbers.
- The `teacher_agreement_gain` bar is measured on the controlled
  heterogeneous-confidence probe in `test_wizard_geodesic_blend` (a confident
  but noisy teacher plus two lower-scale teachers), which isolates the failure
  mode geodesic direction blending addresses. The trained-tiny-ensemble
  pipeline showed a held-out BPC improvement (`-0.40` blend test, `-0.34` CLI)
  but its student-to-consensus top-1 agreement did not improve on this toy
  setup (`pipeline_teacher_agreement_gain = 0.0000` in the test report).
- `TANGENT` is a weighted tangent-space average after an `exp_0`/`log_0`
  round-trip; it is the non-geodesic control, not a full parallel-transport
  blend.
- The live CLI currently trains its teacher ensemble from the same corpus with
  different seeds. Real deployments should feed genuinely diverse teachers
  (different architectures/sizes/temperatures); the blend API accepts
  arbitrary positive weights and `LOGITS`/`PROBS` modalities for that case.
