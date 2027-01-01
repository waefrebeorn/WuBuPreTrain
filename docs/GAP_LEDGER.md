# WuBu Gap Ledger

_Generated 2027-01-01T07:18:02Z by `scripts/wubu_gap_ledger.py` from the live sources of truth. Rerun the script after every round; never hand-edit this file._

## Round history (previous rounds' cards: wins and losses)

### Round 2 - swarm-l275-gap-round-2 (2026-12-31)

Previous-round accounting: 0/10 round-1 cards have a matched-token A/B measurement (0 wins, 0 losses; 0/10 matched-token A/B). The atlas card's target domain_bpc.measured_domains is measured in the ledger at 0/13 (status fail), so it is not unmeasured; no card is claimed and all remain open in the ledger. Round 2 emits 10 new research cards (research/math_cards_gaps_2.json) covering the next 10 uncovered G7 gaps, led by native_window_tokens, early_consistency_256k, max_generation_tokens, stream_ring_bounded and stream_throughput_tok_s. Ledger at this round: 70 gaps total, 12 fail, 55 unmeasured, 2 pass, 1 measured.


### Round 1 - swarm-l225-gap-round-1 (2026-12-31)

Round 1 establishes the baseline ledger and emits 10 research cards (research/math_cards_gaps_1.json) against 10 open G7 gaps. No card has been A/B measured yet, so none is claimed as a win or loss.


### Round 0 - prior rounds (main history before swarm-l225-gap-round-1) (2026-12-31)

No earlier gap-round card evaluating a research gap was adopted: every measured training arm of the prior rounds is a loss or Pareto-neutral with overlapping CIs (numbers from docs/NOW.md Findings). The ~107 hypothesis cards in research/math_cards*.json were never scored on a matched-token A/B, so round 1 starts from this measured baseline.

- LOSS: Arm1 curriculum (long multi-seed): all 5 curricula worse BPC every seed; downstream768 0.344 vs best 0.350 (CI overlap), not adopted
- LOSS: Arm2 learnability/replay: pooled tie; naive spaced -1.04pp, learnunif -0.52pp, learnspaced -2.08pp, frozen +2.99pp; no Pareto win
- LOSS: Arm3 self-teacher long multi-seed: student_mixed BPC +0.142/+0.152/+0.093 (seeds 42/43/44); downstream768 281/768 tie baseline
- LOSS: Arm4 distill-first long multi-seed: verifier .167 vs tokenctrl .204 (CI overlap); downstream768 45/768=5.86% vs base 32.7%; base BPC regressed
- LOSS: Arm5 sparse MoE upcycle: dense wubu2.4375 grok1.8793 fineweb2.3140 vs upcycle 2.5238/1.9429/2.3526, worse every domain
- LOSS: Arm6 continual replay: old recovery +0.0051 vs control -0.010 (delta +0.0151); downstream452/768 vs454/768 (Wilson overlap); Pareto false
- LOSS: Arm8 async one-step delay: +0.179 BPC worse than sync, +0.141 with error feedback
- LOSS: Epsilon-Loxo-Rel: -0.096 BPC on one tiny seed but about 2x latency, so no Pareto win (5a3640d)
- LOSS: Two-node DiLoCo sync: 5.314 BPC vs 5.276 single-node at matched tokens (7d6ec34)
- LOSS: Nested multi-ball Poincare SSM: paired BPC delta +0.00007 (CI [-0.00008,+0.00021]) plus latency regression, default K=1 (docs/NESTED_MULTIBALL_SSM.md)
- LOSS: Unlearning pilot: forget BPC +0.118, verifier .5000 vs base .5167, downstream .2539 vs .2734 (CI overlap)
- LOSS: World-models pilot: general 4.886 vs 4.703 BPC, downstream768 .3281 vs .3359 (CI overlap)
- LOSS: Universal-merge zero-shot: merged identical receiver; per-domain val tie 3.1144; Pareto win only on energy/latency/resident, accuracy tie
- LOSS: Arm7 codec/canvas gate: PASS21/0 text exact image31.55 audio46.19 video30.53 budget256/256 -- gate only, no adoption claim

## Gap research cards (`research/math_cards_gaps_2.json`)

| card | goal | gap | title |
|---|---|---|---|
| `native-window-progressive-ladder` | G7 | `scorecard.context.native_window_tokens` | Progressive native-window ladder with long/short mixture and document masking |
| `output-early-consistency-256k` | G7 | `scorecard.output.early_consistency_256k` | 256K long-output SFT with planning scaffold and early-content consistency |
| `output-max-generation-256k` | G7 | `scorecard.output.max_generation_tokens` | Length-conditioned 262,144-token generation training and decode capacity probe |
| `stream-ring-bounded-ledger` | G7 | `scorecard.output.stream_ring_bounded` | Constant-memory streaming ring with write-before-evict ledger |
| `stream-throughput-speculative-decode` | G7 | `scorecard.output.stream_throughput_tok_s` | Bounded-cache speculative decoding with low-bit KV draft for streaming throughput |
| `agentic-multistep-verifiable-grpo` | G7 | `scorecard.agentic.multi_step_tool_success` | Self-evolving synthetic multi-step tool trajectories with executable checkers and GRPO |
| `agentic-ifeval-rlvr-constraint-mix` | G7 | `scorecard.agentic.ifeval_strict_prompt` | IFEval-RLVR constraint mixture with conflict-avoiding constraint taxonomy |
| `agentic-structured-reflection-recovery` | G7 | `scorecard.agentic.error_recovery_rate` | Structured reflection training on injected tool failures |
| `agentic-constrained-grammar-calls` | G7 | `scorecard.agentic.structured_call_valid_rate` | Grammar-constrained structured tool-call decoding with validity-correctness gate |
| `knowledge-calibrated-abstention` | G7 | `scorecard.knowledge.abstention_auroc` | Calibrated abstention and retrieval evidence gate for knowledge QA |

## Gap research cards (`research/math_cards_gaps_1.json`)

| card | goal | gap | title |
|---|---|---|---|
| `attn-window-progressive-training` | G7 | `scorecard.context.attn_window_tokens` | Progressive attention-window training with a dense-resumption tail |
| `long-doc-mix-length-overshoot` | G7 | `scorecard.context.bpc_gain_32k_vs_2k` | Long-document + short-floor mixture with length overshoot |
| `rope-base-progressive-ladder` | G7 | `scorecard.context.bpc_monotonic_2k_to_1m` | Per-stage RoPE base ramp + monotonic 2K to 1M BPC ladder gate |
| `ruler-multihop-var-tracking-synth` | G7 | `scorecard.context.multi_hop_ruler_1m` | Synthetic multi-hop variable-tracking curriculum (RULER-style) |
| `niah-multineedle-hardcurriculum` | G7 | `scorecard.context.multi_needle_niah_1m` | Multi-needle NIAH curriculum with depth buckets, distractors and entropy-verified context |
| `agentic-toolcall-trajectory-adapter` | G7 | `scorecard.agentic.bfcl_v3_overall` | Verifiable synthetic tool-call trajectory adapter and schema gate |
| `knowledge-mixed-training-fact-recall` | G7 | `scorecard.knowledge.mmlu_5shot` | Mixed knowledge injection with paraphrase QA and retrieval evidence |
| `long-output-repetition-guard` | G7 | `scorecard.output.repetition_rate_256k` | Antislop data filtering plus short-horizon process supervision for 256K output |
| `omni-unified-mixture-curriculum` | G7 | `scorecard.modality.cross_modal_image_text_r1` | Shared-modality mixture curriculum for the existing canvas codec |
| `atlas-domain-bpc-measurement` | G1 | `domain_bpc.measured_domains` | Materialize all 13 atlas val shards and measure per-domain held-out BPC |

## Summary

- gaps: 70 total, 12 fail, 55 unmeasured, 2 pass, 1 measured
- open priorities: top gap `scorecard.knowledge.arc_c` (priority 1.500, distance 1.000 x weight 1.50)

## Top gaps by (distance to target x goal weight)

| rank | gap | goal | metric | current | target | distance | weight | priority | trend |
|---|---|---|---|---|---|---|---|---|---|
| 1 | `scorecard.context.attn_window_tokens` | G7 | Attention/streaming window >= 1,024 tokens per layer | unmeasured | >=1024 | 1.000 | 1.50 | 1.500 | flat |
| 2 | `scorecard.context.bpc_gain_32k_vs_2k` | G7 | Held-out BPC improves by >= 0.05 from 2K to 32K context | unmeasured | >=0.05 | 1.000 | 1.50 | 1.500 | flat |
| 3 | `scorecard.context.bpc_monotonic_2k_to_1m` | G7 | Held-out BPC is non-increasing across 2K/8K/32K/128K/1M | unmeasured | ==1 | 1.000 | 1.50 | 1.500 | flat |
| 4 | `scorecard.context.multi_hop_ruler_1m` | G7 | Multi-hop tracing / variable tracking (RULER style) at 1M tokens | unmeasured | >=0.8 | 1.000 | 1.50 | 1.500 | flat |
| 5 | `scorecard.context.multi_needle_niah_1m` | G7 | Multi-needle NIAH accuracy at 1M tokens (real checkpoint) | unmeasured | >=0.9 | 1.000 | 1.50 | 1.500 | flat |
| 6 | `scorecard.context.native_window_tokens` | G7 | Native trained context window >= 1,048,576 model tokens | unmeasured | >=1048576 | 1.000 | 1.50 | 1.500 | flat |
| 7 | `scorecard.output.early_consistency_256k` | G7 | 256K output preserves early-content consistency >= 0.80 | unmeasured | >=0.8 | 1.000 | 1.50 | 1.500 | flat |
| 8 | `scorecard.output.max_generation_tokens` | G7 | Streaming generation capacity >= 262,144 tokens | unmeasured | >=262144 | 1.000 | 1.50 | 1.500 | flat |
| 9 | `scorecard.output.repetition_rate_256k` | G7 | 256K-token generation repetition rate (repeated 10-gram fraction) <= 0.05 | unmeasured | <=0.05 | 1.000 | 1.50 | 1.500 | flat |
| 10 | `scorecard.output.stream_ring_bounded` | G7 | Streaming output ring stays bounded (ring_count <= slots) | unmeasured | ==1 | 1.000 | 1.50 | 1.500 | flat |
| 11 | `scorecard.output.stream_throughput_tok_s` | G7 | Streaming generation throughput >= 200 tok/s on the measured device | unmeasured | >=200 | 1.000 | 1.50 | 1.500 | flat |
| 12 | `scorecard.agentic.bfcl_v3_overall` | G7 | BFCL v3 overall accuracy >= 50.0% (beats Qwen3-0.6B 46.4%) | unmeasured | >=50 | 1.000 | 1.50 | 1.500 | flat |
| 13 | `scorecard.agentic.error_recovery_rate` | G7 | Tool error recovery >= 0.50 | unmeasured | >=0.5 | 1.000 | 1.50 | 1.500 | flat |
| 14 | `scorecard.agentic.ifeval_strict_prompt` | G7 | IFEval strict prompt accuracy >= 64.2% (matches Qwen3-0.6B 64.2%) | unmeasured | >=64.2 | 1.000 | 1.50 | 1.500 | flat |
| 15 | `scorecard.agentic.multi_step_tool_success` | G7 | Multi-step tool task success >= 0.50 | unmeasured | >=0.5 | 1.000 | 1.50 | 1.500 | flat |

## Research queue (top 5 uncovered gaps)

- `scorecard.knowledge.arc_c` (G7, priority 1.500): ARC-c >= 56.2% (matches Gemma 3 4B 56.2%) -> open for a research card
- `scorecard.knowledge.arc_e` (G7, priority 1.500): ARC-e >= 82.4% (matches Gemma 3 4B 82.4%) -> open for a research card
- `scorecard.knowledge.calibration_ece` (G7, priority 1.500): Answer calibration ECE <= 0.05 -> open for a research card
- `scorecard.knowledge.retrieval_gain_pp` (G7, priority 1.500): WuBuMemory retrieval improves factual QA by >= 5.0 pp over weights-only -> open for a research card
- `scorecard.knowledge.triviaqa_5shot` (G7, priority 1.500): TriviaQA (5-shot) >= 65.8% (matches Gemma 3 4B 65.8%) -> open for a research card

## Sources of truth

### Usable-model scorecard (G7, failing and unmeasured)

| gap | goal | current | target | status | trend | note |
|---|---|---|---|---|---|---|
| `scorecard.context.attn_window_tokens` | G7 | unmeasured | >=1024 | unmeasured | flat | scorecard artifact missing; run scripts/wubu_usable_scorecard.py |
| `scorecard.context.bpc_gain_32k_vs_2k` | G7 | unmeasured | >=0.05 | unmeasured | flat | scorecard artifact missing; run scripts/wubu_usable_scorecard.py |
| `scorecard.context.bpc_monotonic_2k_to_1m` | G7 | unmeasured | ==1 | unmeasured | flat | scorecard artifact missing; run scripts/wubu_usable_scorecard.py |
| `scorecard.context.multi_hop_ruler_1m` | G7 | unmeasured | >=0.8 | unmeasured | flat | scorecard artifact missing; run scripts/wubu_usable_scorecard.py |
| `scorecard.context.multi_needle_niah_1m` | G7 | unmeasured | >=0.9 | unmeasured | flat | scorecard artifact missing; run scripts/wubu_usable_scorecard.py |
| `scorecard.context.native_window_tokens` | G7 | unmeasured | >=1048576 | unmeasured | flat | scorecard artifact missing; run scripts/wubu_usable_scorecard.py |
| `scorecard.output.early_consistency_256k` | G7 | unmeasured | >=0.8 | unmeasured | flat | scorecard artifact missing; run scripts/wubu_usable_scorecard.py |
| `scorecard.output.max_generation_tokens` | G7 | unmeasured | >=262144 | unmeasured | flat | scorecard artifact missing; run scripts/wubu_usable_scorecard.py |
| `scorecard.output.repetition_rate_256k` | G7 | unmeasured | <=0.05 | unmeasured | flat | scorecard artifact missing; run scripts/wubu_usable_scorecard.py |
| `scorecard.output.stream_ring_bounded` | G7 | unmeasured | ==1 | unmeasured | flat | scorecard artifact missing; run scripts/wubu_usable_scorecard.py |
| `scorecard.output.stream_throughput_tok_s` | G7 | unmeasured | >=200 | unmeasured | flat | scorecard artifact missing; run scripts/wubu_usable_scorecard.py |
| `scorecard.agentic.bfcl_v3_overall` | G7 | unmeasured | >=50 | unmeasured | flat | scorecard artifact missing; run scripts/wubu_usable_scorecard.py |
| `scorecard.agentic.error_recovery_rate` | G7 | unmeasured | >=0.5 | unmeasured | flat | scorecard artifact missing; run scripts/wubu_usable_scorecard.py |
| `scorecard.agentic.ifeval_strict_prompt` | G7 | unmeasured | >=64.2 | unmeasured | flat | scorecard artifact missing; run scripts/wubu_usable_scorecard.py |
| `scorecard.agentic.multi_step_tool_success` | G7 | unmeasured | >=0.5 | unmeasured | flat | scorecard artifact missing; run scripts/wubu_usable_scorecard.py |
| `scorecard.agentic.structured_call_valid_rate` | G7 | unmeasured | >=0.99 | unmeasured | flat | scorecard artifact missing; run scripts/wubu_usable_scorecard.py |
| `scorecard.knowledge.abstention_auroc` | G7 | unmeasured | >=0.8 | unmeasured | flat | scorecard artifact missing; run scripts/wubu_usable_scorecard.py |
| `scorecard.knowledge.arc_c` | G7 | unmeasured | >=56.2 | unmeasured | flat | scorecard artifact missing; run scripts/wubu_usable_scorecard.py |
| `scorecard.knowledge.arc_e` | G7 | unmeasured | >=82.4 | unmeasured | flat | scorecard artifact missing; run scripts/wubu_usable_scorecard.py |
| `scorecard.knowledge.calibration_ece` | G7 | unmeasured | <=0.05 | unmeasured | flat | scorecard artifact missing; run scripts/wubu_usable_scorecard.py |
| `scorecard.knowledge.mmlu_5shot` | G7 | unmeasured | >=52.81 | unmeasured | flat | scorecard artifact missing; run scripts/wubu_usable_scorecard.py |
| `scorecard.knowledge.retrieval_gain_pp` | G7 | unmeasured | >=5 | unmeasured | flat | scorecard artifact missing; run scripts/wubu_usable_scorecard.py |
| `scorecard.knowledge.triviaqa_5shot` | G7 | unmeasured | >=65.8 | unmeasured | flat | scorecard artifact missing; run scripts/wubu_usable_scorecard.py |
| `scorecard.capacity.checkpoint_max_bytes` | G7 | unmeasured | >=17179869184 | unmeasured | flat | scorecard artifact missing; run scripts/wubu_usable_scorecard.py |
| `scorecard.capacity.max_layers_supported` | G7 | unmeasured | >=36 | unmeasured | flat | scorecard artifact missing; run scripts/wubu_usable_scorecard.py |
| `scorecard.capacity.max_vocab_supported` | G7 | unmeasured | >=32768 | unmeasured | flat | scorecard artifact missing; run scripts/wubu_usable_scorecard.py |
| `scorecard.capacity.total_params` | G7 | unmeasured | >=600000000 | unmeasured | flat | scorecard artifact missing; run scripts/wubu_usable_scorecard.py |
| `scorecard.capacity.weight_resident_bytes` | G7 | unmeasured | <=8589934592 | unmeasured | flat | scorecard artifact missing; run scripts/wubu_usable_scorecard.py |
| `scorecard.modality.audio_generation_mos_ljsspeech` | G7 | unmeasured | >=3.7 | unmeasured | flat | scorecard artifact missing; run scripts/wubu_usable_scorecard.py |
| `scorecard.modality.audio_recognition_wer_librispeech` | G7 | unmeasured | <=10 | unmeasured | flat | scorecard artifact missing; run scripts/wubu_usable_scorecard.py |
| `scorecard.modality.cross_modal_image_text_r1` | G7 | unmeasured | >=0.5 | unmeasured | flat | scorecard artifact missing; run scripts/wubu_usable_scorecard.py |
| `scorecard.modality.grokking_heldout_jump_pp` | G7 | unmeasured | >=10 | unmeasured | flat | scorecard artifact missing; run scripts/wubu_usable_scorecard.py |
| `scorecard.modality.grokking_sustained` | G7 | unmeasured | ==1 | unmeasured | flat | scorecard artifact missing; run scripts/wubu_usable_scorecard.py |
| `scorecard.modality.image_generation_fid_cifar10` | G7 | unmeasured | <=30 | unmeasured | flat | scorecard artifact missing; run scripts/wubu_usable_scorecard.py |
| `scorecard.modality.image_recognition_vqav2` | G7 | unmeasured | >=62.4 | unmeasured | flat | scorecard artifact missing; run scripts/wubu_usable_scorecard.py |
| `scorecard.modality.video_generation_cider_msrvtt` | G7 | unmeasured | >=40 | unmeasured | flat | scorecard artifact missing; run scripts/wubu_usable_scorecard.py |
| `scorecard.modality.video_recognition_ucf101` | G7 | unmeasured | >=70 | unmeasured | flat | scorecard artifact missing; run scripts/wubu_usable_scorecard.py |
| `scorecard.context.pager_needle_topk_1m` | G7 | unmeasured | >=0.99 | unmeasured | flat | scorecard artifact missing; run scripts/wubu_usable_scorecard.py |
| `scorecard.context.pager_payload_verified_1m` | G7 | unmeasured | ==1 | unmeasured | flat | scorecard artifact missing; run scripts/wubu_usable_scorecard.py |
| `scorecard.context.ruler_13task_avg_1m` | G7 | unmeasured | >=0.8 | unmeasured | flat | scorecard artifact missing; run scripts/wubu_usable_scorecard.py |

### Per-domain held-out BPC (data atlas)

| gap | goal | current | target | status | trend | note |
|---|---|---|---|---|---|---|
| `data_atlas.val_shards_present` | G1 | 0 | >=13 | fail | flat | data/val/atlas_*.txt |
| `domain_bpc.agent_tool` | G1 | unmeasured | <=unmeasured | unmeasured | flat | per-domain held-out val BPC |
| `domain_bpc.audio_speech` | G1 | unmeasured | <=unmeasured | unmeasured | flat | per-domain held-out val BPC |
| `domain_bpc.code` | G1 | unmeasured | <=unmeasured | unmeasured | flat | per-domain held-out val BPC |
| `domain_bpc.knowledge_qa` | G1 | unmeasured | <=unmeasured | unmeasured | flat | per-domain held-out val BPC |
| `domain_bpc.long_context` | G1 | unmeasured | <=unmeasured | unmeasured | flat | per-domain held-out val BPC |
| `domain_bpc.math` | G1 | unmeasured | <=unmeasured | unmeasured | flat | per-domain held-out val BPC |
| `domain_bpc.measured_domains` | G1 | 0 | >=13 | fail | flat | artifact obj/gate/domain_bpc.json (scripts/data_cron.py --daily-bpc) |
| `domain_bpc.multilingual` | G1 | unmeasured | <=unmeasured | unmeasured | flat | per-domain held-out val BPC |
| `domain_bpc.sft_rlvr` | G1 | unmeasured | <=unmeasured | unmeasured | flat | per-domain held-out val BPC |
| `domain_bpc.stem_books` | G1 | unmeasured | <=unmeasured | unmeasured | flat | per-domain held-out val BPC |
| `domain_bpc.synthetic_cot` | G1 | unmeasured | <=unmeasured | unmeasured | flat | per-domain held-out val BPC |
| `domain_bpc.video_omni` | G1 | unmeasured | <=unmeasured | unmeasured | flat | per-domain held-out val BPC |
| `domain_bpc.vision_rgb` | G1 | unmeasured | <=unmeasured | unmeasured | flat | per-domain held-out val BPC |
| `domain_bpc.web_edu` | G1 | unmeasured | <=unmeasured | unmeasured | flat | per-domain held-out val BPC |

### CONFIRMED_WEAKNESS (D10/D11/D12, NIAH)

| gap | goal | current | target | status | trend | note |
|---|---|---|---|---|---|---|
| `weakness.niah_live_significance` | G7 | 0.2617 | <=0.05 | fail | flat | parsed from the NIAH recall line only; must be reported on that line |
| `weakness.d10` | G1 | 0 | >=1 | fail | flat | D10 stays CONFIRMED_WEAKNESS until D10/D11/D12 all clear chance at p < alpha on a real trained .wubu checkpoint (live sycophancy probe only). |
| `weakness.d11` | G1 | 0 | >=1 | fail | flat | D11 stays CONFIRMED_WEAKNESS until D10/D11/D12 all clear chance at p < alpha on a real trained .wubu checkpoint (live procedural suite only). |
| `weakness.d12` | G1 | 0 | >=1 | fail | flat | D12 stays CONFIRMED_WEAKNESS until D10/D11/D12 all clear chance at p < alpha on a real trained .wubu checkpoint (live meta-linguistic suite only). |
| `weakness.niah_live_recall` | G7 | 0.5 | >=0.9 | fail | flat | live NIAH stays CONFIRMED_WEAKNESS until recall >= 0.90 and p <= 0.05; current 2/4 = 50% (p = 0.2617) |

### Devil's Advocacy Board

| gap | goal | current | target | status | trend | note |
|---|---|---|---|---|---|---|
| `board.confirmed_weakness_charges` | G5 | 3 | <=0 | fail | flat | WuBu Automated Devil's Advocacy Board |

### Qwen-standard eval gaps

| gap | goal | current | target | status | trend | note |
|---|---|---|---|---|---|---|
| `qwen_eval.measured_benchmarks` | G1 | 0 | >=15 | fail | flat | checkpoints/qwen_baseline_report.json; reference mmlu,mmlu_redux,mmlu_pro,supergpqa,bbh,... |
| `qwen_eval.unmeasured_benchmarks` | G1 | 15 | <=0 | fail | flat | missing: mmlu, mmlu_redux, mmlu_pro, supergpqa, bbh, gpqa_diamond, gsm8k, math, humaneval, multipl_e, mbpp, crux_o, mgsm, mmmlu, include |

### Math gap map

| gap | goal | current | target | status | trend | note |
|---|---|---|---|---|---|---|
| `math.unwired_or_missing_constructs` | G1 | 672 | <=0 | fail | flat | CORE_INVENTORY.md=36; MATH_INVENTORY.md=412; NN_INVENTORY.md=50; SIGNAL_INVENTORY.md=51; TESTS_INVENTORY.md=86; THEORY_INVENTORY.md=37 |

### GPU parity / throughput

| gap | goal | current | target | status | trend | note |
|---|---|---|---|---|---|---|
| `gpu.device_parity_documented` | G2 | unmeasured | >=1 | unmeasured | flat | obj/gate/gpu_device_parity.json missing; device execution not measured |
| `gpu.device_toolchain_available` | G2 | 0 | >=1 | fail | flat | host nvcc=False hipcc=False |
| `gpu.recorded_tok_s` | G2 | 2371 | >=unmeasured | measured | flat | parsed from docs/NOW.md |

### Data coverage

| gap | goal | current | target | status | trend | note |
|---|---|---|---|---|---|---|
| `data.covered_targets` | G6 | 40 | >=40 | pass | flat |  |
| `data.uncovered_targets` | G6 | 0 | <=0 | pass | flat | config/data_paths.json uncovered=[] |

### Audit gates

| gap | goal | current | target | status | trend | note |
|---|---|---|---|---|---|---|
| `audit.header_gate` | G5 | unmeasured | >=1 | unmeasured | flat | obj/gate/header_gate.json (./scripts/check_all_headers.sh --json) |

## Method

Priority = normalized distance to target x goal weight (G7 1.5, G1 1.0, G3 0.9, G5 0.9, G6 0.8, G2 0.6, G4 0.6). Unmeasured targets carry the maximum distance 1.0 and are never counted as passing. Trend compares the distance against `research/gap_ledger_state.json` from the previous run (new/improved/flat/regressed).

