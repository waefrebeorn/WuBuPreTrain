# WuBu Gap Ledger

_Generated 2026-12-31T09:55:24Z by `scripts/wubu_gap_ledger.py` from the live sources of truth. Rerun the script after every round; never hand-edit this file._

## Round history (previous rounds' cards: wins and losses)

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

### Round 1 - swarm-l225-gap-round-1 (2026-12-31)

Round 1 establishes the baseline ledger and emits 10 research cards (research/math_cards_gaps_1.json) against 10 open G7 gaps. No card has been A/B measured yet, so none is claimed as a win or loss.


## Round 1 research cards (`research/math_cards_gaps_1.json`)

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
| `atlas-domain-bpc-measurement` | G7 | `domain_bpc.measured_domains` | Materialize all 13 atlas val shards and measure per-domain held-out BPC |

## Summary

- gaps: 69 total, 15 fail, 49 unmeasured, 4 pass
- open priorities: top gap `scorecard.context.native_window_tokens` (priority 1.500, distance 1.000 x weight 1.50)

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
| 8 | `scorecard.output.repetition_rate_256k` | G7 | 256K-token generation repetition rate (repeated 10-gram fraction) <= 0.05 | unmeasured | <=0.05 | 1.000 | 1.50 | 1.500 | flat |
| 9 | `scorecard.output.stream_ring_bounded` | G7 | Streaming output ring stays bounded (ring_count <= slots) | unmeasured | ==1 | 1.000 | 1.50 | 1.500 | flat |
| 10 | `scorecard.output.stream_throughput_tok_s` | G7 | Streaming generation throughput >= 200 tok/s on the measured device | unmeasured | >=200 | 1.000 | 1.50 | 1.500 | flat |
| 11 | `scorecard.agentic.bfcl_v3_overall` | G7 | BFCL v3 overall accuracy >= 50.0% (beats Qwen3-0.6B 46.4%) | unmeasured | >=50 | 1.000 | 1.50 | 1.500 | flat |
| 12 | `scorecard.agentic.error_recovery_rate` | G7 | Tool error recovery >= 0.50 | unmeasured | >=0.5 | 1.000 | 1.50 | 1.500 | flat |
| 13 | `scorecard.agentic.ifeval_strict_prompt` | G7 | IFEval strict prompt accuracy >= 64.2% (matches Qwen3-0.6B 64.2%) | unmeasured | >=64.2 | 1.000 | 1.50 | 1.500 | flat |
| 14 | `scorecard.agentic.multi_step_tool_success` | G7 | Multi-step tool task success >= 0.50 | unmeasured | >=0.5 | 1.000 | 1.50 | 1.500 | flat |
| 15 | `scorecard.agentic.structured_call_valid_rate` | G7 | Valid structured tool calls >= 0.99 | unmeasured | >=0.99 | 1.000 | 1.50 | 1.500 | flat |

## Research queue (top 5 uncovered gaps)

- `scorecard.context.native_window_tokens` (G7, priority 1.500): Native trained context window >= 1,048,576 model tokens -> open for a research card
- `scorecard.output.early_consistency_256k` (G7, priority 1.500): 256K output preserves early-content consistency >= 0.80 -> open for a research card
- `scorecard.output.stream_ring_bounded` (G7, priority 1.500): Streaming output ring stays bounded (ring_count <= slots) -> open for a research card
- `scorecard.output.stream_throughput_tok_s` (G7, priority 1.500): Streaming generation throughput >= 200 tok/s on the measured device -> open for a research card
- `scorecard.agentic.error_recovery_rate` (G7, priority 1.500): Tool error recovery >= 0.50 -> open for a research card

## Sources of truth

### Usable-model scorecard (G7, failing and unmeasured)

| gap | goal | current | target | status | trend | note |
|---|---|---|---|---|---|---|
| `scorecard.context.attn_window_tokens` | G7 | unmeasured | >=1024 | unmeasured | flat | Recurrent ball/delta state may carry long-range content, but a trained 1M run needs a global or hierarchical path wider than the live 16-token window. |
| `scorecard.context.bpc_gain_32k_vs_2k` | G7 | unmeasured | >=0.05 | unmeasured | flat | Same checkpoint, same held-out slice, held-out context length is the only variable. |
| `scorecard.context.bpc_monotonic_2k_to_1m` | G7 | unmeasured | ==1 | unmeasured | flat | Measured with the same trained checkpoint on the same held-out text. |
| `scorecard.context.multi_hop_ruler_1m` | G7 | unmeasured | >=0.8 | unmeasured | flat | RULER multi-hop tasks; see NVIDIA/RULER. |
| `scorecard.context.multi_needle_niah_1m` | G7 | unmeasured | >=0.9 | unmeasured | flat | 4-way query chance is 0.25; must also clear chance at p<0.05. |
| `scorecard.context.native_window_tokens` | G7 | unmeasured | >=1048576 | unmeasured | flat | Live model is byte-level: 1,048,576 byte tokens = 1 MiB. Subword target is the same 1,048,576 subword tokens. |
| `scorecard.output.early_consistency_256k` | G7 | unmeasured | >=0.8 | unmeasured | flat | Recall of a statement placed in the first 4K generated tokens, probed after 256K tokens. |
| `scorecard.output.repetition_rate_256k` | G7 | unmeasured | <=0.05 | unmeasured | flat | Coherent 256K output target; measured on a real generation run. |
| `scorecard.output.stream_ring_bounded` | G7 | unmeasured | ==1 | unmeasured | flat | Bounded memory is measured on the real --stream-gen path. |
| `scorecard.output.stream_throughput_tok_s` | G7 | unmeasured | >=200 | unmeasured | flat | At 200 tok/s a 256K output takes 21.8 min; target device is the RTX 5050 (8 GB). The report records the device that produced the number. |
| `scorecard.agentic.bfcl_v3_overall` | G7 | unmeasured | >=50 | unmeasured | flat | Prompt-based public BFCL v3 protocol; also exceeds Gemma 3 4B BFCL v4 19.6%. |
| `scorecard.agentic.error_recovery_rate` | G7 | unmeasured | >=0.5 | unmeasured | flat | Recovery after injected malformed tool result or transient error. |
| `scorecard.agentic.ifeval_strict_prompt` | G7 | unmeasured | >=64.2 | unmeasured | flat | Stretch: Gemma 3 4B IT 90.2%; Qwen3-0.6B release-reported 64.2%. |
| `scorecard.agentic.multi_step_tool_success` | G7 | unmeasured | >=0.5 | unmeasured | flat | Held-out multi-step tool tasks (BFCL multi-turn / API-Bank style). |
| `scorecard.agentic.structured_call_valid_rate` | G7 | unmeasured | >=0.99 | unmeasured | flat | Schema-valid JSON name+arguments on the WuBu tool/chat format. |
| `scorecard.knowledge.abstention_auroc` | G7 | unmeasured | >=0.8 | unmeasured | flat | Unanswerable set drawn from held-out questions with the supporting evidence removed. |
| `scorecard.knowledge.arc_c` | G7 | unmeasured | >=56.2 | unmeasured | flat | 25-shot reference protocol. |
| `scorecard.knowledge.arc_e` | G7 | unmeasured | >=82.4 | unmeasured | flat | 0-shot reference protocol. |
| `scorecard.knowledge.calibration_ece` | G7 | unmeasured | <=0.05 | unmeasured | flat | Expected calibration error on held-out QA with confidence bins. |
| `scorecard.knowledge.mmlu_5shot` | G7 | unmeasured | >=52.81 | unmeasured | flat | Stretch: Gemma 3 4B PT 59.6%. |
| `scorecard.knowledge.retrieval_gain_pp` | G7 | unmeasured | >=5 | unmeasured | flat | Same checkpoint and questions, retrieval on vs off. |
| `scorecard.knowledge.triviaqa_5shot` | G7 | unmeasured | >=65.8 | unmeasured | flat | Open-book weights-only recall; WuBuMemory retrieval scored separately. |
| `scorecard.capacity.total_params` | G7 | unmeasured | >=600000000 | unmeasured | flat | Smallest Qwen3 is 0.6B (596,049,920 distinct params); Gemma 3 4B is the E4B milestone. |
| `scorecard.capacity.weight_resident_bytes` | G7 | unmeasured | <=8589934592 | unmeasured | flat | fp32 resident weights; activation, optimizer and paged KV must fit the same 8 GB. |
| `scorecard.modality.audio_generation_mos_ljsspeech` | G7 | unmeasured | >=3.7 | unmeasured | flat | Reference: Mamba-FastSpeech2 MOS 3.76. |
| `scorecard.modality.audio_recognition_wer_librispeech` | G7 | unmeasured | <=10 | unmeasured | flat | Reference: Mamba speech 100h LibriSpeech test-clean WER 6.3%. |
| `scorecard.modality.cross_modal_image_text_r1` | G7 | unmeasured | >=0.5 | unmeasured | flat | InfoNCE-style retrieval on paired image/text held-out data. |
| `scorecard.modality.grokking_heldout_jump_pp` | G7 | unmeasured | >=10 | unmeasured | flat | Grokking criterion: train accuracy >= 99%, then held-out accuracy rises >= 10 pp and stays above chance at p<0.05. |
| `scorecard.modality.grokking_sustained` | G7 | unmeasured | ==1 | unmeasured | flat | Grokking must not be a transient spike. |
| `scorecard.modality.image_generation_fid_cifar10` | G7 | unmeasured | <=30 | unmeasured | flat | Decoded pixels from the shared manifold; lower is better. |
| `scorecard.modality.image_recognition_vqav2` | G7 | unmeasured | >=62.4 | unmeasured | flat | Reference: Gemma 3 4B IT VQAv2 val 62.4. |
| `scorecard.modality.video_generation_cider_msrvtt` | G7 | unmeasured | >=40 | unmeasured | flat | Video decoder output scored against MSR-VTT references. |
| `scorecard.modality.video_recognition_ucf101` | G7 | unmeasured | >=70 | unmeasured | flat | Clip classification after encoding into the shared manifold. |
| `scorecard.context.pager_needle_topk_1m` | G7 | unmeasured | >=0.99 | unmeasured | flat | Exercises the paged memory path, not trained model recall. |
| `scorecard.context.pager_payload_verified_1m` | G7 | unmeasured | ==1 | unmeasured | flat | Exercises the paged memory path, not trained model recall. |
| `scorecard.context.ruler_13task_avg_1m` | G7 | unmeasured | >=0.8 | unmeasured | flat | Reference: Qwen3-4B RULER avg 85.2 with effective length 64K; Qwen3-8B 89.1 at 64K. |
| `scorecard.capacity.max_vocab_supported` | G7 | 320 | >=32768 | fail | flat | Live byte model uses vocab 256; subword needs at least 32K. |
| `scorecard.capacity.checkpoint_max_bytes` | G7 | 2147483648 | >=17179869184 | fail | flat | Current 2 GiB cap blocks a 4B fp32 checkpoint. |
| `scorecard.capacity.max_layers_supported` | G7 | 16 | >=36 | fail | flat | Blocks the capacity ladder; see docs/USABLE_MODEL_DESIGN.md. |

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
| `weakness.d10` | G1 | 0 | >=1 | fail | flat | D10 stays CONFIRMED_WEAKNESS until D10/D11/D12 all clear chance at p < alpha on a real trained .wubu checkpoint (live sycophancy probe only). |
| `weakness.d11` | G1 | 0 | >=1 | fail | flat | D11 stays CONFIRMED_WEAKNESS until D10/D11/D12 all clear chance at p < alpha on a real trained .wubu checkpoint (live procedural suite only). |
| `weakness.d12` | G1 | 0 | >=1 | fail | flat | D12 stays CONFIRMED_WEAKNESS until D10/D11/D12 all clear chance at p < alpha on a real trained .wubu checkpoint (live meta-linguistic suite only). |
| `weakness.niah_live_recall` | G7 | 0.5 | >=0.9 | fail | flat | live NIAH stays CONFIRMED_WEAKNESS; current 2/4 = 50% (p = 0.2617) |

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
| `math.unwired_or_missing_constructs` | G1 | 707 | <=0 | fail | flat | CORE_INVENTORY.md=41; MATH_INVENTORY.md=424; NN_INVENTORY.md=52; SIGNAL_INVENTORY.md=55; TESTS_INVENTORY.md=93; THEORY_INVENTORY.md=42 |

### GPU parity / throughput

| gap | goal | current | target | status | trend | note |
|---|---|---|---|---|---|---|
| `gpu.device_parity_documented` | G2 | 0 | >=1 | fail | flat | docs/GPU_KERNEL_PARITY.md |
| `gpu.device_toolchain_available` | G2 | 0 | >=1 | fail | flat | host nvcc=False hipcc=False |
| `gpu.recorded_tok_s` | G2 | 121154 | >=unmeasured | measured | flat | parsed from docs/NOW.md |

### Data coverage

| gap | goal | current | target | status | trend | note |
|---|---|---|---|---|---|---|
| `data.covered_targets` | G6 | 40 | >=40 | pass | flat |  |
| `data.uncovered_targets` | G6 | 0 | <=0 | pass | flat | config/data_paths.json uncovered=[] |

### Audit gates

| gap | goal | current | target | status | trend | note |
|---|---|---|---|---|---|---|
| `audit.header_gate` | G5 | 1 | >=1 | pass | flat | obj/gate/header_gate.json (./scripts/check_all_headers.sh --json) |

## Method

Priority = normalized distance to target x goal weight (G7 1.5, G1 1.0, G3 0.9, G5 0.9, G6 0.8, G2 0.6, G4 0.6). Unmeasured targets carry the maximum distance 1.0 and are never counted as passing. Trend compares the distance against `research/gap_ledger_state.json` from the previous run (new/improved/flat/regressed).

