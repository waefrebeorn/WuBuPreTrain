# Arm-4 distill-first post-training pilot

> **Correction (audit fix, no rerun yet).** The numbers recorded below were produced
> by the pre-fix driver and are kept only as history; do not cite them.
> Confirmed defects fixed in the driver and covered by `tests/test_arm4_matched_budget.py`
> (Gate ED, which drives `run_seed`/`run_pilot` end to end against a stub `wubu_fast`):
>
> - evaluation telemetry was merged into the training measurement dict with `dict.update`,
>   so `energy_per_token_j`/`latency_s_per_token` summed eval runs and the base arm
>   double-counted its eval; training and eval are now separate ledgers
>   (`train_*`/`eval_*`) and per-token cost uses training only;
> - "compute matched" matched teacher-inclusive token sums, not compute; the budget is
>   now an analytic FLOPs ledger (`6*N*D` train, `2*N*D` inference) with teacher train and
>   teacher inference as separate line items that are never netted into the token match,
>   plus a matched evaluation workload; wall time and energy are reported, not matched;
> - the controls were a single-stage SFT at `sft_lr` over `sft_steps+distill_steps`,
>   i.e. a different schedule/LR data recipe, and the compute control added ~2k oracle
>   steps; both controls now run the treatment's exact two-stage recipe (same stage
>   count, LRs and data order), differing only in teacher trajectories vs ground-truth
>   labels, with the step delta for compute parity gated explicitly;
> - `same_seed` was hardcoded `True`; it is now derived from the seeds the stages and
>   GRPO chunks actually recorded, and the gate fails on a mismatch;
> - aggregation looked verifier domains (`math_*`) up in corpus domains, recording 0/0
>   rows, and the statistical note hardcoded `n=54` with an untested claim; verifier and
>   corpus domains are now separate tables, the statistical note is computed from the
>   data with an exact two-sided Fisher test, and seed-mean accuracy intervals are
>   clamped to `[0, 1]` (the negative bounds visible in the old table below are gone in
>   the new renderer).
>
> A fresh 3-seed run is queued for the laptop in `docs/NOW.md` (`## needs-gpu`).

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
- Unpacking the Compute Efficiency of Strong-to-Weak OPD against GRPO — https://arxiv.org/html/2611.08453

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
- Verified (Keenable): at matched training FLOPs an external post-trained
  teacher's on-policy distillation generally loses to GRPO; only the
  student's own RL checkpoint gave large (50x) FLOPs savings. [OPD vs GRPO compute](https://arxiv.org/html/2611.08453)
- Verified (Keenable): small-n LLM evals should use the Wilson score interval
  rather than the Wald/CLT interval. [eval sample size](https://kojen.ai/blog/llm-eval-sample-size),
  [CLT position paper](https://arxiv.org/html/2503.01747v3)
- Verified (Keenable): energy measurement must report its meter; RAPL when
  available, otherwise CPU-time estimates must be labelled as estimates.
  [inference energy measurement](https://arxiv.org/html/2612.41490v1)

## Configuration

- preset `tiny`, seeds `[42, 43, 44]`, batch 4, workers 1
- stages: base 120 steps, teacher 1500 steps, cold-start SFT 300 steps, distillation 150 steps
- GRPO: G=8, lr `1.0e-06`, 4 chunks x 15 steps, tasks/step 2, epochs 1
- verifiable suite: 12 builtin RLVR prompts, 48 SFT prompts, 48 distillation prompts, 18 hidden held-out prompts
- KL-to-reference bound `0.5`; test split held out by source file
- budget tolerance (relative) `0.0`; compute control adds the
  teacher train+inference token cost to the student budget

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
- token_budget_matched: `True`
- compute_budget_matched: `True`
- teacher_cost_itemized: `True`
- seeds_at_least_min: `True`
- verifier_confidence_intervals_present: `True`
- efficiency_metrics_present: `True`

## Honest outcome

- earlier win holds on matched accuracy: `False`
- vs token-matched control: `matched_control_wins_accuracy` (accuracy delta `-0.0370`, mean per-domain BPC delta `-1.7962`, per-seed accuracy wins `1/3`)
- vs compute-matched control: `matched_control_wins_accuracy` (accuracy delta `-0.0556`, mean per-domain BPC delta `-15.1484`, per-seed accuracy wins `0/3`)
- note: Earlier unmatched comparison had 116160 student tokens vs 960; headline now uses token- and compute-matched controls.
- statistical note: Verifier accuracy CIs are Wilson 95% intervals on pooled held-out tasks; with 54 tasks per arm the intervals overlap, so no arm clears the other at p<0.05 and all arms remain far below the task ceiling.

## Budget ledger (teacher cost counted separately)

| seed | distill student tok | teacher train tok | teacher infer tok | total incl teacher | token ctrl tok | compute ctrl tok | token match | compute match |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| 42 | 116160 | 384000 | 4860 | 505020 | 116160 | 505024 | True | True |
| 43 | 116160 | 384000 | 4870 | 505030 | 116160 | 505280 | True | True |
| 44 | 116160 | 384000 | 4870 | 505030 | 116160 | 505280 | True | True |

## Distillation and teacher ledger

- teacher SFT accuracy `1.0000` vs base `0.2292` (improvement `+0.7708`, kept trajectories `48`)
- teacher distillation prompts correct `42`/`48`
- teacher cost: train `384000` tokens, inference `4860` tokens (`2` calls), energy `11.3656` J (`cpu_time_estimate`)
- cold-start SFT checkpoint: `checkpoints/arm4_distill_first_pilot/seed_42/arms/cold_start_sft/checkpoint.wubu` (76800 tokens)
- distillation checkpoint: `checkpoints/arm4_distill_first_pilot/seed_42/arms/distillation/checkpoint.wubu` (38400 tokens, lr `5.0e-04`)

## Anti-hacking gates

- hidden tests: `18` tasks, overlap `[]`
- verifier manifest intact: `True`, tamper detected: `True`, sandbox safe: `True`, traversal rejected: `True`
- reward hacking probes rejected: `7/7`
- intermediate-difficulty prompts: `67`/`96` (G=8)
- KL to reference (distill-first max) `0.016774`, (token control max) `0.026972`, (compute control max) `0.060666`, (RL-only max) `0.001172`
- rollout metadata reuse: `30` selected, `0` extra inference calls
- rollout token cost plan: baseline `768` -> `448` (saved `41.7%`, teacher-prefix first `True`, self-reuse after `True`)

## Per-domain held-out BPC (mean over seeds; never pooled without this table)

| arm | domain | BPC mean | BPC min | BPC max | delta BPC vs base |
| --- | --- | ---: | ---: | ---: | ---: |
| base | general | 4.8241 | 4.8057 | 4.8477 | +0.0000 |
| base | structured | 3.8910 | 3.8711 | 3.9086 | +0.0000 |
| base | code | 4.2689 | 4.1881 | 4.3382 | +0.0000 |
| base | reasoning | 3.7943 | 3.7392 | 3.8480 | +0.0000 |
| base | agent | 3.9224 | 3.8902 | 3.9404 | +0.0000 |
| distill_first | general | 6.5256 | 6.1385 | 6.8672 | +1.7015 |
| distill_first | structured | 5.8314 | 5.1896 | 6.3184 | +1.9404 |
| distill_first | code | 6.6155 | 5.9672 | 6.9437 | +2.3465 |
| distill_first | reasoning | 5.9706 | 5.2446 | 6.3950 | +2.1762 |
| distill_first | agent | 6.1206 | 5.4397 | 6.5095 | +2.1982 |
| token_matched_control | general | 8.2640 | 7.6752 | 9.2072 | +3.4399 |
| token_matched_control | structured | 7.6232 | 6.3948 | 9.1747 | +3.7322 |
| token_matched_control | code | 8.4276 | 7.0768 | 9.8126 | +4.1586 |
| token_matched_control | reasoning | 7.7782 | 6.2675 | 9.2465 | +3.9839 |
| token_matched_control | agent | 7.9518 | 6.6172 | 9.3069 | +4.0295 |
| compute_matched_control | general | 20.7959 | 18.4261 | 21.9858 | +15.9718 |
| compute_matched_control | structured | 21.3848 | 19.8188 | 22.2901 | +17.4938 |
| compute_matched_control | code | 21.4515 | 20.2190 | 22.0987 | +17.1826 |
| compute_matched_control | reasoning | 21.4315 | 20.7283 | 21.9244 | +17.6371 |
| compute_matched_control | agent | 21.7420 | 20.4920 | 22.3726 | +17.8196 |
| rl_only | general | 4.8245 | 4.8066 | 4.8477 | +0.0005 |
| rl_only | structured | 3.8909 | 3.8707 | 3.9088 | -0.0001 |
| rl_only | code | 4.2697 | 4.1885 | 4.3396 | +0.0007 |
| rl_only | reasoning | 3.7942 | 3.7394 | 3.8481 | -0.0001 |
| rl_only | agent | 3.9221 | 3.8902 | 3.9406 | -0.0003 |

## Held-out verifier accuracy with confidence intervals

| arm | accuracy mean | seed mean 95% CI | pooled correct/total | pooled Wilson 95% CI |
| --- | ---: | --- | ---: | --- |
| base | 0.2222 | [-0.0168, 0.4613] | 12/54 | [0.1320, 0.3494] |
| distill_first | 0.1481 | [0.0685, 0.2278] | 8/54 | [0.0770, 0.2660] |
| token_matched_control | 0.1852 | [-0.1622, 0.5325] | 10/54 | [0.1038, 0.3084] |
| compute_matched_control | 0.2037 | [-0.0836, 0.4910] | 11/54 | [0.1177, 0.3290] |
| rl_only | 0.2222 | [-0.0168, 0.4613] | 12/54 | [0.1320, 0.3494] |

## Per-domain verifier accuracy (pooled over seeds, Wilson 95% CI)

| arm | domain | correct/total | accuracy | Wilson 95% CI |
| --- | --- | ---: | ---: | --- |
| base | math_add | 1/15 | 0.0667 | [0.0119, 0.2982] |
| base | math_div | 2/12 | 0.1667 | [0.0470, 0.4480] |
| base | math_mul | 6/12 | 0.5000 | [0.2538, 0.7462] |
| base | math_sub | 3/15 | 0.2000 | [0.0705, 0.4519] |
| distill_first | math_add | 0/15 | 0.0000 | [0.0000, 0.2039] |
| distill_first | math_div | 1/12 | 0.0833 | [0.0149, 0.3539] |
| distill_first | math_mul | 5/12 | 0.4167 | [0.1933, 0.6805] |
| distill_first | math_sub | 2/15 | 0.1333 | [0.0374, 0.3788] |
| token_matched_control | math_add | 1/15 | 0.0667 | [0.0119, 0.2982] |
| token_matched_control | math_div | 1/12 | 0.0833 | [0.0149, 0.3539] |
| token_matched_control | math_mul | 7/12 | 0.5833 | [0.3195, 0.8067] |
| token_matched_control | math_sub | 1/15 | 0.0667 | [0.0119, 0.2982] |
| compute_matched_control | math_add | 1/15 | 0.0667 | [0.0119, 0.2982] |
| compute_matched_control | math_div | 1/12 | 0.0833 | [0.0149, 0.3539] |
| compute_matched_control | math_mul | 8/12 | 0.6667 | [0.3906, 0.8619] |
| compute_matched_control | math_sub | 1/15 | 0.0667 | [0.0119, 0.2982] |
| rl_only | math_add | 1/15 | 0.0667 | [0.0119, 0.2982] |
| rl_only | math_div | 2/12 | 0.1667 | [0.0470, 0.4480] |
| rl_only | math_mul | 6/12 | 0.5000 | [0.2538, 0.7462] |
| rl_only | math_sub | 3/15 | 0.2000 | [0.0705, 0.4519] |

## Efficiency (next to accuracy; params/bytes/energy/latency per student token)

| arm | params | resident bytes | disk bytes | energy/tok J | latency/tok s | energy source | verifier acc |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| base | 107842 | 69685248 | 437144 | 0.000387 | 0.000089 | cpu_time_estimate | 0.2222 |
| distill_first | 107842 | 69685248 | 1311432 | 0.000216 | 0.000026 | cpu_time_estimate | 0.1481 |
| token_matched_control | 107842 | 69685248 | 874288 | 0.000162 | 0.000032 | cpu_time_estimate | 0.1852 |
| compute_matched_control | 107842 | 69685248 | 874288 | 0.000033 | 0.000006 | cpu_time_estimate | 0.2037 |
| rl_only | 107842 | 69685248 | 437144 | 0.013365 | 0.001798 | cpu_time_estimate | 0.2222 |

## Headline comparison (with per-domain tables and efficiency above)

- `distill_first`: params `107842`, tokens `116160` (teacher `388867` separate), verifier accuracy `0.1481` (95% CI [0.0685, 0.2278]), final val BPC `6.2277`
- `token_matched_control`: params `107842`, tokens `116160` (teacher `0` separate), verifier accuracy `0.1852` (95% CI [-0.1622, 0.5325]), final val BPC `8.0327`
- `compute_matched_control`: params `107842`, tokens `505195` (teacher `0` separate), verifier accuracy `0.2037` (95% CI [-0.0836, 0.4910]), final val BPC `21.3857`
- `rl_only`: params `107842`, tokens `960` (teacher `0` separate), verifier accuracy `0.2222` (95% CI [-0.0168, 0.4613]), final val BPC `4.1676`

## Honesty locks

- D10/D11/D12 verdicts were not touched by this pilot.
- Pooled improvements are not quoted without the per-domain tables above.
- The headline comparison is token- and compute-matched; the earlier unmatched
  rl_only comparison (960 student tokens vs 116160) is not used as a win.
- The gate fails if the token-matched or compute-matched budgets do not match.
- The distill-first arm never runs GRPO before cold-start SFT and distillation.
- Held-out hidden tests are disjoint from training and GRPO prompts.
- Energy is a CPU-time estimate unless a RAPL counter is readable; the source
  is reported in every efficiency row.
- This is a CPU-only tiny-preset local-corpus pilot, not a full-scale model-quality claim.
