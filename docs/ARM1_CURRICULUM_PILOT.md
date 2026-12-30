# Arm-1 phased data curriculum pilot

Design and gate: `docs/TRAINING_DIVERSIFICATION_DESIGN.md` (Arm 1, cross-cutting rules).
Local research notes: `research/LEGION_OF_PAPERS.md`, `research/PHASE7_KEVIN_BACON_LILY_PAD.md`.
The primary paper citations are those recorded in the design document; this pilot does not
re-fetch or fabricate online results.

## Research basis (carried over from the design doc)

- A Survey of Large Language Models — https://link.springer.com/content/pdf/10.1007/s11704-026-60308-3.pdf
- A Data-Centric Perspective on the Lifecycle of LLMs — https://arxiv.org/html/2612.34128
- Beyond Random Sampling — https://aclanthology.org/2026.eacl-long.271/

These URLs are reproduced from `docs/TRAINING_DIVERSIFICATION_DESIGN.md`; they were not
independently re-fetched in this sandbox. Local notes: `research/LEGION_OF_PAPERS.md`,
`research/PHASE7_KEVIN_BACON_LILY_PAD.md`.

## Configuration

- preset `tiny`, seed `42`, 400 steps, batch 4, workers 2
- corpora: 2617 train / 239 held-out chunks
- test split: held-out by source file (never mixed into training)

## Gate summary

- passed: `True`
- same_params: `True`
- same_steps: `True`
- same_tokens: `True`
- all_domains_present: `True`
- difficulty_signals_present: `True`
- no_train_val_source_leak: `True`
- per_domain_table_present: `True`

## Steps to baseline BPC

Baseline final held-out BPC: `3.9916`

| arm | steps to baseline BPC | final val BPC | tokens |
| --- | ---: | ---: | ---: |
| baseline_fixed_mix | 0.0 | 3.9916 | 102400 |
| curriculum_compression_ratio_interleaved | not reached | 4.0482 | 102400 |
| curriculum_compression_ratio_paced | not reached | 4.0328 | 102400 |
| curriculum_flesch_paced | not reached | 4.0548 | 102400 |
| curriculum_mtld_paced | not reached | 4.0692 | 102400 |

## Per-domain held-out BPC / PPL (never pooled without this table)

| arm | domain | BPC | PPL | delta BPC vs baseline |
| --- | --- | ---: | ---: | ---: |
| baseline_fixed_mix | general | 4.7711 | 27.31 | +0.0000 |
| baseline_fixed_mix | structured | 3.4867 | 11.21 | +0.0000 |
| baseline_fixed_mix | code | 4.1280 | 17.48 | +0.0000 |
| baseline_fixed_mix | reasoning | 3.6529 | 12.58 | +0.0000 |
| baseline_fixed_mix | agent | 3.8762 | 14.68 | +0.0000 |
| curriculum_compression_ratio_interleaved | general | 4.9532 | 30.98 | +0.1821 |
| curriculum_compression_ratio_interleaved | structured | 3.5583 | 11.78 | +0.0716 |
| curriculum_compression_ratio_interleaved | code | 4.1113 | 17.28 | -0.0167 |
| curriculum_compression_ratio_interleaved | reasoning | 3.6326 | 12.40 | -0.0203 |
| curriculum_compression_ratio_interleaved | agent | 4.0080 | 16.09 | +0.1318 |
| curriculum_compression_ratio_paced | general | 4.9006 | 29.87 | +0.1295 |
| curriculum_compression_ratio_paced | structured | 3.5432 | 11.66 | +0.0565 |
| curriculum_compression_ratio_paced | code | 4.0678 | 16.77 | -0.0602 |
| curriculum_compression_ratio_paced | reasoning | 3.6470 | 12.53 | -0.0059 |
| curriculum_compression_ratio_paced | agent | 3.9866 | 15.85 | +0.1104 |
| curriculum_flesch_paced | general | 4.8938 | 29.73 | +0.1227 |
| curriculum_flesch_paced | structured | 3.5791 | 11.95 | +0.0924 |
| curriculum_flesch_paced | code | 4.1651 | 17.94 | +0.0371 |
| curriculum_flesch_paced | reasoning | 3.6771 | 12.79 | +0.0242 |
| curriculum_flesch_paced | agent | 3.9382 | 15.33 | +0.0620 |
| curriculum_mtld_paced | general | 4.9302 | 30.49 | +0.1591 |
| curriculum_mtld_paced | structured | 3.6138 | 12.24 | +0.1271 |
| curriculum_mtld_paced | code | 4.1320 | 17.53 | +0.0040 |
| curriculum_mtld_paced | reasoning | 3.6513 | 12.56 | -0.0016 |
| curriculum_mtld_paced | agent | 4.0309 | 16.35 | +0.1547 |

## Difficulty-signal ablation

| signal | arm | steps to baseline BPC |
| --- | --- | ---: |
| compression ratio | curriculum_compression_ratio_paced | not reached |
| MTLD lexical diversity | curriculum_mtld_paced | not reached |
| Flesch Reading Ease | curriculum_flesch_paced | not reached |

## Findings

- No curriculum arm reached the baseline final BPC within this tiny-preset budget. This is a
  negative step-efficiency result at this scale; the gate validates measurement completeness,
  not an efficacy win.
- Per-domain deltas are reported above; no pooled improvement is claimed without that table.

## Honesty locks

- D10/D11/D12 verdicts were not touched by this pilot.
- Pooled improvements are not quoted without the per-domain table above.
- This is a CPU-only tiny-preset local-corpus pilot, not a full-scale model-quality claim.
