# Arm-4 distill-first post-training pilot

Design and gate: `docs/TRAINING_DIVERSIFICATION_DESIGN.md` (Arm 4, cross-cutting rules);
preference alignment/RL mapping: `docs/TRAINING_DISCOURSE_ABSORPTION.md` section 8.
Local research notes: `research/LEGION_OF_PAPERS.md`, `research/PHASE7_KEVIN_BACON_LILY_PAD.md`,
`research/phase6_frontier_research.md`.
Primary URLs are verified online where available (see below); any link that could not
be resolved is flagged rather than fabricated.

## Research basis (carried over from the design/absorption docs)

- LLM Field Guide 08 — https://pkhamdee.blog/2026/11/06/llm-field-guide-08-adapting-a-model/
- The Hitchhiker's Guide to Agentic AI — https://arxiv.org/abs/2606.24937
- SPEC-Distill — https://aclanthology.org/2026.emnlp-main.814.pdf
- Don't Discard Your Rollouts — https://arxiv.org/abs/2611.26803
- DL4Sci GRPO notes — https://elynncc.github.io/rl-book/docs/04-rl-for-llms/04-rlvr-grpo/

## Citation verification (online in this session)

- Verified: SPEC-Distill (EMNLP 2026) uses offline teacher trajectories as
  speculative rollout prefixes, then switches to the student's own cached
  rollouts; it reports Qwen3-4B 66.1 -> 73.2 and ~60% fewer online rollout
  tokens (10.90 -> 7.06 h). [SPEC-Distill](https://aclanthology.org/2026.emnlp-main.814.pdf)
- Verified: Don't Discard Your Rollouts (NeurIPS 2026) selects saved teacher
  GRPO rollouts using prompt pass rates and cached log-likelihoods with no
  extra inference for dataset construction. [Don't Discard Your Rollouts](https://arxiv.org/abs/2611.26803)
- Verified: The Hitchhiker's Guide reports that distillation beats RL from
  scratch for small models (R1-Distill vs R1-Zero). [Hitchhiker's Guide](https://arxiv.org/abs/2606.24937)
- Verified: the design's LLM Field Guide 18 link could not be resolved; the
  closest live post is LLM Field Guide 08, which states the small-model
  decision rule "distill first, RL later". [LLM Field Guide 08](https://pkhamdee.blog/2026/11/06/llm-field-guide-08-adapting-a-model/)
- Not independently verified: the DL4Sci GRPO notes URL. The G=8 / lr ~1e-6
  settings are corroborated by the verified GRPO references above and by
  the repo's existing RLVR path; no web result is fabricated here.

## Configuration

- preset `tiny`, seed `42`, batch 4, workers 1
- stages: base 120 steps, teacher 1500 steps, cold-start SFT 300 steps, distillation 150 steps
- GRPO: G=8, lr `1.0e-06`, 4 chunks x 15 steps, tasks/step 2, epochs 1
- verifiable suite: 12 builtin RLVR prompts, 48 SFT prompts, 48 distillation prompts, 18 hidden held-out prompts
- KL-to-reference bound `0.5`; test split held out by source file

## Gate summary

- passed: `True`
- same_seed: `True`
- same_params: `True`
- per_domain_table_present: `True`
- cold_start_sft_before_grpo: `True`
- distillation_before_grpo: `True`
- teacher_quality_gate: `True`
- hidden_tests_disjoint: `True`
- verifier_manifest_intact: `True`
- reward_hacking_probes_rejected: `True`
- group_degeneracy_guard_ok: `True`
- intermediate_prompts_selected: `True`
- kl_within_bound: `True`
- g8_and_tiny_lr: `True`
- rollout_token_cost_measured: `True`
- rollout_metadata_reuse_zero_extra_inference: `True`
- pipeline_gate: `True`

## Distillation and teacher ledger

- teacher SFT accuracy `0.9792` vs base `0.2292` (improvement `+0.7500`, kept trajectories `47`)
- teacher distillation prompts correct `40`/`48`
- cold-start SFT checkpoint: `checkpoints/arm4_distill_first_pilot/arms/cold_start_sft/checkpoint.wubu` (76800 tokens)
- distillation checkpoint: `checkpoints/arm4_distill_first_pilot/arms/distillation/checkpoint.wubu` (38400 tokens, lr `5.0e-04`)

## Anti-hacking gates

- hidden tests: `18` tasks, overlap `[]`
- verifier manifest intact: `True`, tamper detected: `True`, sandbox safe: `True`, traversal rejected: `True`
- reward hacking probes rejected: `7/7`
- intermediate-difficulty prompts: `68`/`96` (G=8)
- KL to reference (distill-first max) `0.020251`, (RL-only max) `0.000605`; early stop `False` / `False`
- rollout metadata reuse: `33` selected, `0` extra inference calls
- rollout token cost plan: baseline `768` -> `448` (saved `41.7%`, teacher-prefix first `True`, self-reuse after `True`)

## Per-domain held-out BPC / PPL (never pooled without this table)

| arm | domain | BPC | PPL | delta BPC vs base |
| --- | --- | ---: | ---: | ---: |
| base | general | 4.7370 | 26.67 | +0.0000 |
| base | structured | 3.6157 | 12.26 | +0.0000 |
| base | code | 4.2861 | 19.51 | +0.0000 |
| base | reasoning | 3.7822 | 13.76 | +0.0000 |
| base | agent | 3.9692 | 15.66 | +0.0000 |
| distill_first | general | 7.1436 | 141.40 | +2.4066 |
| distill_first | structured | 5.9408 | 61.43 | +2.3251 |
| distill_first | code | 7.0418 | 131.77 | +2.7557 |
| distill_first | reasoning | 6.4570 | 87.85 | +2.6748 |
| distill_first | agent | 6.8770 | 117.54 | +2.9078 |
| rl_only | general | 4.7375 | 26.68 | +0.0005 |
| rl_only | structured | 3.6155 | 12.26 | -0.0002 |
| rl_only | code | 4.2872 | 19.52 | +0.0011 |
| rl_only | reasoning | 3.7822 | 13.76 | +0.0000 |
| rl_only | agent | 3.9692 | 15.66 | +0.0000 |

## Held-out verifier accuracy per verifiable domain

| arm | domain | correct | total | accuracy |
| --- | --- | ---: | ---: | ---: |
| base | math_add | 0 | 5 | 0.0000 |
| base | math_div | 2 | 4 | 0.5000 |
| base | math_mul | 1 | 4 | 0.2500 |
| base | math_sub | 0 | 5 | 0.0000 |
| distill_first | math_add | 1 | 5 | 0.2000 |
| distill_first | math_div | 2 | 4 | 0.5000 |
| distill_first | math_mul | 1 | 4 | 0.2500 |
| distill_first | math_sub | 0 | 5 | 0.0000 |
| rl_only | math_add | 0 | 5 | 0.0000 |
| rl_only | math_div | 2 | 4 | 0.5000 |
| rl_only | math_mul | 1 | 4 | 0.2500 |
| rl_only | math_sub | 0 | 5 | 0.0000 |

## Headline comparison (with per-domain tables above)

- `distill_first`: params `107842`, steps `510`, tokens `116160`, verifier accuracy `0.2222`, max KL `0.020251`, final val BPC `6.6405`
- `rl_only`: params `107842`, steps `60`, tokens `960`, verifier accuracy `0.1667`, max KL `0.000605`, final val BPC `4.0552`

## Honesty locks

- D10/D11/D12 verdicts were not touched by this pilot.
- Pooled improvements are not quoted without the per-domain tables above.
- The distill-first arm never runs GRPO before cold-start SFT and distillation.
- Held-out hidden tests are disjoint from training and GRPO prompts.
- This is a CPU-only tiny-preset local-corpus pilot, not a full-scale model-quality claim.
