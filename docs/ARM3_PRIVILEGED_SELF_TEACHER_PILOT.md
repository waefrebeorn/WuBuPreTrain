# Arm-3 privileged self-teacher pilot

Design and gate: `docs/TRAINING_DIVERSIFICATION_DESIGN.md` (Arm 3, cross-cutting rules);
synthetic distillation mapping: `docs/TRAINING_DISCOURSE_ABSORPTION.md` section 5.
Local research notes: `research/LEGION_OF_PAPERS.md`, `research/PHASE7_KEVIN_BACON_LILY_PAD.md`.
Primary URLs are reproduced from the design/absorption documents and were not re-fetched
or fabricated in this sandbox.

## Research basis (carried over from the design/absorption docs)

- SLMs Can Still Pack a Punch — https://arxiv.org/html/2501.05465
- Pretraining under infinite compute — https://proceedings.iclr.cc/paper_files/paper/2026/file/79682ef54677a2cb3dfb8383b372037f-Paper-Conference.pdf
- Synthetic Bootstrapped Pretraining — https://proceedings.iclr.cc/paper_files/paper/2026/file/382a8606a85ca6ec7c06185a1a95ce8b-Paper-Conference.pdf
- Generative Curation — https://arxiv.org/pdf/2612.02061
- Don't Discard Your Rollouts — https://arxiv.org/pdf/2611.26803

## Configuration

- preset `tiny`, seed `42`, student 400 steps, teacher 1200 steps, batch 4, workers 2
- real-data floor `0.75`, max synthetic fraction `0.25`, teacher/student compute ratio cap `4.0`
- test split: held-out by source file (never mixed into training)

## Gate summary

- passed: `True`
- collapse_detector_ok: `True`
- distillation_chosen: `True`
- per_domain_table_present: `True`
- real_data_floor_ok: `True`
- rollout_reuse_matches_canonical: `True`
- rollout_reuse_zero_extra_inference: `True`
- same_params: `True`
- same_steps: `True`
- same_tokens: `True`
- synthetic_fraction_ok: `True`
- teacher_quality_gate: `True`
- teacher_reuse_recorded: `True`

## Teacher-quality and collapse gates

- teacher positions: `60`, kept: `52`, mean NLL improvement: `0.3831`
- synthetic collapse: `False` (unique bigram ratio `0.0590`, repeated n-gram ratio `0.4481`, byte entropy `4.64`)
- mix real/synthetic fractions: `0.8000` / `0.2000` (valid=`True`)
- ledger: distillation_chosen=`True` reason=`chosen` ratio=`3.00` teacher_reuse=`2`
- rollout reuse accuracy=`1.0000` vs canonical `1.0000`, extra inference calls=`0`

## Per-domain held-out BPC (never pooled without this table)

| arm | domain | BPC | PPL | delta BPC vs baseline |
| --- | --- | ---: | ---: | ---: |
| baseline_supervised | general | 4.4056 | 21.19 | +0.0000 |
| baseline_supervised | structured | 3.3860 | 10.45 | +0.0000 |
| baseline_supervised | code | 3.4818 | 11.17 | +0.0000 |
| baseline_supervised | reasoning | 3.1102 | 8.63 | +0.0000 |
| baseline_supervised | agent | 3.6103 | 12.21 | +0.0000 |
| student_mixed | general | 4.4462 | 21.80 | +0.0406 |
| student_mixed | structured | 3.4276 | 10.76 | +0.0416 |
| student_mixed | code | 3.5377 | 11.61 | +0.0559 |
| student_mixed | reasoning | 3.2177 | 9.30 | +0.1075 |
| student_mixed | agent | 3.8680 | 14.60 | +0.2577 |

## Headline comparison (with per-domain table above)

- `baseline_supervised`: final val BPC `3.7115`, downstream top-1 `0.3281`, tokens `102400`
- `student_mixed`: final val BPC `3.7817`, downstream top-1 `0.2344`, tokens `102400`

## Honesty locks

- D10/D11/D12 verdicts were not touched by this pilot.
- Pooled improvements are not quoted without the per-domain table above.
- Saved teacher rollouts were reused; no separate generation pass was claimed for selection.
- This is a CPU-only tiny-preset local-corpus pilot, not a full-scale model-quality claim.
