# Training-discourse absorption map for the geodesic manifold

This document aggregates the 2026 training discourse into one absorption surface for the WuBu base model. Every family is located by stage and dimension, then mapped to an arm and an efficiency law. No family is adopted because it exists; it is adopted only when its own gate prints green on this tree and its efficiency ledger beats the current arm under matched compute.

Efficiency law for every arm: report parameters, resident bytes, VRAM/RAM/disk footprint, energy per token, latency per token, and Pareto position against accuracy. Accuracy-only headlines are forbidden; efficiency-only headlines without same-seed gates are equally forbidden.

Stage axis from the comprehensive all-stage framework: data and tokenization → pretraining → post-training broad sense SFT → preference alignment/RL → continual optimization, with six dimensions data, objective, optimization strategy, system constraints, evaluation, risk/governance. Cross-stage coupling is forward constraint pretraining→post-training and reverse empowerment post-training/evaluation→data/pretraining. Comparison discipline requires parameter count N, token count D, compute C bases; conclusions without bases are hypotheses pending verification. (https://arxiv.org/html/2610.33451)

## 1. Data and tokenization

Absorbed discourse:
- Collection, cleaning, deduplication, mixing; tokenizer vocabulary size vs throughput; compression rate, coverage, fairness; copyright/privacy/toxicity governance. Vocabulary size and coverage bound multilingual/multimodal fairness. BPE and Unigram/SentencePiece representative. Discrete-tokenizer survey covers generation comprehension recommendation IR. (https://arxiv.org/html/2610.33451)
- Data strategies organize pretraining into stable training and annealing; most pretraining work targets stable training; post-training data strategy is multi-granularity control across task-level mixing, selection, curriculum. Selection taxonomy: rule filtering, external-model scoring, target-model signals; partitions human domains, semantic space, gradient space, performance modeling, optimization reformulation. Post-training selection methods include LESS, DynamixSFT, OASIS, EVIC, AutoMixAlign, VersaTune, IFD, ADG, Chameleon. (https://arxiv.org/html/2610.21681)
- Scaling-law comparability depends on data quality and mixture, a long-neglected variable. (https://arxiv.org/html/2610.33451)

Geodesic mapping:
- Keep one tokenizer contract per modality family; measure compression rate, coverage, fairness before scale.
- Selection arms score rule/external/target-model and gradient-space partitions; never tune on eval-only data.
- Annealing arm upsampled high-quality math/code; stable-training arm phase mix first.
- Gate: contamination probe, coverage table, per-domain BPC, same-seed selection ablation.

## 2. Pretraining objectives

Absorbed discourse:
- Pretraining acquires general representations from large-scale unlabeled corpora via self-supervised objectives; objective spectrum purely self-supervised NTP/MLM/denoising → weakly supervised contrast image-text contrast → strongly supervised instructions/preferences/verifiable rewards. Multimodal pretraining combines contrastive + matching + NTP rather than new losses. (https://arxiv.org/html/2610.33451)
- SSL consolidated into small objective families: causal LM for text, contrastive multimodal CLIP-style, masked prediction, joint embedding. Contrastive pretraining aligns augmented views; masked pretraining reconstructs masked regions. MPT theory connects masked pretraining and contrastive learning; masking crucial for meaningful representations. (http://jmlr.org/papers/volume27/25-0477/25-0477.pdf; https://ai.fuzue.tech/self-supervised-learning)
- Multimodal alignment uses InfoNCE-type contrastive and image-text matching. (https://arxiv.org/html/2610.33451)
- PTEC optimizes per-domain SSL tasks under explicit equilibrium constraint preserving per-domain task optima. (https://www.emergentmind.com/topics/self-supervised-pre-training-tasks-e7d0adb5-a810-4f62-8c5b-ff6c21113ed7)

Geodesic mapping:
- Do not assume NTP alone absorbs every discourse. Run objective arms: NTP baseline, masked/span denoising where structure justifies, contrastive heads for alignment surfaces, hybrid per-domain equilibrium only after per-domain gate.
- Objective arm must report same-seed BPC, downstream per-domain table, and objective-specific collapse guard.
- Never mix eval-only data into pretraining objective arms.

## 3. Scaling and compute/data efficiency

Absorbed discourse:
- Chinchilla re-estimated data-to-parameter ratio; more tokens better data mainstream. Kaplan/Chinchilla comparability depends on data quality/mixture. (https://arxiv.org/html/2610.33451)
- Unifying survey organizes data efficiency what to train, memory efficiency how to fit, compute budget awareness when/where spend FLOPs; memory footprint parameters optimizer states activations attacked by data-centric coresetting CoLM QLESS Addax, optimizer-centric blockwise HiFT BAdam, radical zeroth-order subspace SubZero LOZO AdaZeta, quantization-centric DQT Q-LoRA QA-LoRA QST PEQA. (https://arxiv.org/html/2606.10706)
- Resource-efficient survey: layer-wise training, structured pruning during pretraining, modular sparse MoE reduce training cost/memory significantly; quantization weight/activation/fixed-point; KD transfers teacher to student reducing inference cost while preserving performance; LoRA/QLoRA reduce optimizer/activation footprints mild inference overhead unless merged; quantization/FlashAttention inference-centric shrink FLOPs/KV; distillation stands out reducing training and inference by shrinking model; structured sparsity inference contingent kernel support. (https://dl.acm.org/doi/10.1145/3845797)
- Structural optimizations survey covers attention, FFN, normalization, positional embedding efficient designs; compression quantization pruning KD approximation parameter sharing; guidelines combine multiple optimizations organically. (https://dl.acm.org/doi/10.1016/j.neunet.2026.108900)
- On-device survey: distillation pairs naturally with quantization/pruning to recover accuracy lost from aggressive compression; quantization reduces bytes moved, sparsity lowers effective multiplies; KD stabilizing signal low-bit student match higher-fidelity teacher or own full-precision behavior; LLM-QAT data-free QAT + self-distillation extends KV cache quantization gains persist long contexts; KD with low rank most training efficient line but lacks structured distillation protocol generalizing tasks. (https://link.springer.com/article/10.1007/s10462-026-11538-1)
- Quantization survey representation optimization system evaluation application frontier; LLM-QAT sequences full-precision LM trains quantized without original corpus; EfficientQAT RedPajama block-wise then end-to-end; LR-QAT SlimPajama low-rank updates under quantization; BitDistiller QAT confidence-aware self-distillation sub-4-bit. (https://arxiv.org/pdf/2612.04985)
- QAT target-centric survey weights activations KV cache gradients; target-specific properties error propagation numerical format transferability; promising distribution-aware KV RoPE outliers; adaptive vector-quantized token-wise precision learned codebooks; retrieval-oriented attention-relevant tokens. (https://aclanthology.org/2026.emnlp-main.1401.pdf)
- Production-relevant pillar techniques compose: deployed model quantized and pruned and distilled. (https://www.cs.uoregon.edu/Reports/AREA-202606-Nguyen.pdf)

Geodesic mapping:
- Efficiency arm per pretrain stage: quantization-aware pretrain/finetune, structured pruning during pretraining, sparse MoE modular, distillation shrink, low-rank optimizer state where stable.
- Gate efficiency ledger plus same-seed accuracy; no compression without recovery gate.
- Compose only after each component gate green; composition gate required.

## 4. Curriculum data selection replay annealing

Absorbed discourse and mapping already in `docs/TRAINING_DIVERSIFICATION_DESIGN.md` Arm1/Arm2. This discourse is absorbed there, not duplicated.

## 5. Synthetic data distillation

Absorbed discourse:
- Small-model families commonly use synthetic data explicit curation; distillation from larger teacher and RL beyond preference each >half 22 families. Distillation scaling laws predict student performance teacher/student compute split; distillation outperforms supervised pretraining only up to compute level depending student size/teacher reuse; very strong teachers saturate/reverse logit distillation; small undertrained teachers still help. (https://arxiv.org/html/2501.05465)
- Infinite compute pretrain data-efficient teacher sample unconditionally mix real synthetic avoid collapse; fresh student outperform teacher. (https://proceedings.iclr.cc/paper_files/paper/2026/file/79682ef54677a2cb3dfb8383b372037f-Paper-Conference.pdf)
- Synthetic Bootstrapped Pretraining learns inter-document relations synthesizes corpus joint training compute-matched 3B/6B. (https://proceedings.iclr.cc/paper_files/paper/2026/file/382a8606a85ca6ec7c06185a1a95ce8b-Paper-Conference.pdf)
- Generative Curation distills curation small cascade rewrites docs utility. (https://arxiv.org/pdf/2612.02061)
- KD text-based teacher-generated texts CoT instructions vs representation-based logits hidden activations open-source. (https://direct.mit.edu/tacl/article-pdf/doi/10.1162/TACL.a.692/2606908/tacl.a.692.pdf)
- Recursive synthetic data can collapse; guard real-data floor diversity. (https://arxiv.org/html/2610.33451 references model collapse Nature 631 755-759 via https://arxiv.org/abs/2305.17493)

Geodesic mapping in design doc Arm3, plus collapse detector and teacher-quality oracle.

## 6. MoE sparse upcycling pruning distillation

Absorbed discourse and mapping in design doc Arm5. Efficiency law same.

## 7. Post-training SFT PEFT

Absorbed discourse:
- SFT/IFT supervised instruction-response follows instructions; PEFT updates small parameters LoRA QLoRA adapter prefix/p-tuning; post-training broad all after pretraining narrow preference/RL after SFT. (https://arxiv.org/html/2610.33451)
- PEFT survey 50 innovations LoRA-inspired taxonomy additive selective reparameterization dynamic rank sparsity model-guided quantization; sparsity quantization hybrids deploy edge less memory similar full fine-tuning sensitive very low-bit; PEFT cut trainable params without much accuracy. (https://link.springer.com/article/10.1007/s10462-026-11620-8)
- Memory-efficient fine-tuning survey text-based representation KD low-rank factorization; GRASS structured sparse projections; GaLore-mini blocks share second-order optimizer state; quantization paradigms QAT PTQ. (https://direct.mit.edu/tacl/article-pdf/doi/10.1162/TACL.a.692/2606908/tacl.a.692.pdf)
- SFT data construction synthesis filtering; selection methods table above. (https://arxiv.org/html/2610.21681)

Geodesic mapping:
- Cold-start SFT arm first; PEFT only when full FT efficiency ledger worse and gate green; report merge cost and inference overhead.
- Selection arms from data strategies; no SFT pack tuned on eval-only data.

## 8. Preference alignment RL

Absorbed discourse:
- RLHF reward model then PPO; RLAIF AI feedback; DPO direct preference pairs no reward model/RL loop; RLVR rule-based rewards math/code verifiable; Pass@1 vs Pass@K debate yet unsystematic conclusion. (https://arxiv.org/html/2610.33451)
- Post-training 2026 GRPO DAPO RLVR synthetic self-play replaced RLHF dominant; SPIN distinguish own outputs human progressively improve no additional human annotation; SPICE self-play external docs; agentic post-training RL environments multi-turn rollouts tool verification decoupled agent/environment; NeMo Gym 21 environments 1.2M rollouts; MOSAIC refusal. (https://llm-stats.com/blog/research/post-training-techniques-2026) non-peer-reviewed D; treat as practitioner guide hypothesis until gate.
- RL survey debate self-play DSP-RL multi-agent check itself; self-play fine-tuning single model iteratively distilled stronger versions both roles candidate critique adversary revise reward internal judge; system architects leverage self-play primarily synthetic data generator bootstrap weaker via distillation rather than live alignment protocol. (https://dl.acm.org/doi/full/10.1145/3834858)
- Distill-first small claims design doc Arm4 citations.

Geodesic mapping:
- Distill-first before RL; GRPO verifier only after hidden-test gate; rollout reuse; KL early stop; refusal arm separate gate.

## 9. Agentic RL self-play environments

Absorbed discourse:
- Agentic RL reframes LLMs passive sequence generators autonomous decision-making agents dynamic worlds; contrasts degenerate single-step MDPs LLM RL temporally extended POMDPs Agentic RL; synthesizes 500+ works tasks environments frameworks benchmarks. (https://arxiv.org/pdf/2509.02547)
- RL iterative self-training third class combines reflection reasoning task generation self-sustaining loop unbounded self-improvement without human labels; learning loops self-play search-guided refinement emulates AlphaZero. (https://arxiv.org/pdf/2509.02547)
- Agentic environment engineering survey environment modeling synthesis evaluation application; self-play constructs effective training environment from agent itself or role-specialized variants; environment evolution endogenous to self-play. (https://ar5iv.labs.arxiv.org/html/2606.12191)
- Self-improvements survey multi-agent self-play supplies grounded feedback without new task specs; SPAG two-player adversarial improves policy self-play RL. (https://arxiv.org/pdf/2607.13104)
- Sample-efficient self-training self-play post-training depends self-training self-play RLVR as high-quality human text exhausts; G-Zero self-play open-ended zero data; SPIRAL zero-sum multi-agent multi-turn RL incentivizes reasoning. (https://arxiv.org/html/2612.10086v1)
- Training process LLM agents pipeline environment setup data trajectory construction learning-signal design optimization objectives schemes. (https://aclanthology.org/2026.aacl-long.35/)
- Endogenous observations agent self-evolution survey self-feedback reflection self-play tool learning execution feedback trajectories memory. (https://aclanthology.org/2026.findings-emnlp.1196.pdf)

Geodesic mapping:
- Agentic arm environments must be deterministic sandbox, tamper-proof verifier, trajectory ledger; self-play only bootstrap synthetic data then distill, not live alignment protocol until gate says otherwise.
- Report environment coverage, rollout cost, reward hacking probes, hidden tests.

## 10. World models

Absorbed discourse:
- World models survey multi-axis taxonomy architecture representation format dynamics formulation input modality learning paradigm downstream; methodological state-space recurrent transformer diffusion physics-informed language-augmented; reasoning imagination planning latent policy counterfactual planning uncertainty; applications robotics driving video prediction multimodal agents RL scientific medical. Defining design choice future predictions observation space raw pixels vs learned latent space; most successful operate latent space implications predictive accuracy computational efficiency downstream. (https://arxiv.org/pdf/2606.00133v1)
- LLM/VLM world models taxonomy pixel-space generative simulators latent-space predictive neurosymbolic code-coupled autoregressive foundation hybrid mixtures; autoregressive next-token induces internal representations structure causality temporal dynamics; sufficiently large models encode latent state abstractions simplified world models baseline whether explicit components necessary. (https://arxiv.org/html/2612.00190)
- World models embodied VLA survey 58 studies Jan2024-Jun2026 functional taxonomy integration assignment; diffusion transformers dominate world model action; autoregressive transformers unified token; recurrent state-space rare; dual-system slow predictor fast action head; autoregressive image-token generation bottleneck. (https://dx.doi.org/10.3389/frai.2026.1992762)
- Tutorial world models physical AI common training paradigm world model align imagination reality learning real trajectories replay buffer; core transformer autoregressive predictor future latent tokens sequential NLL observed latent sequence action-conditioned dynamics multi-agent scene evolution latent. (https://arxiv.org/html/2606.12783)
- World action models survey dream less act more; autoregression trunk streams future substrate action-facing; WorldVLA serializes language image action one autoregressive token framework; PhysGen continuous-latent counterpart physical tokens. (https://ar5iv.labs.arxiv.org/html/2606.20781)
- Video world modeling four families continuous latents diffusion/flow discrete tokens autoregressive/masked hybrid tokenizer diffusion decoder semantically aligned representations understanding. (https://arxiv.org/html/2610.31668)
- Autoregressive latent world model components trained sequence codec transition refinement head preceding frozen; transition autoregressive windows survey anchors. (https://arxiv.org/html/2612.33459v1)

Geodesic mapping:
- World-model arm latent-space first, observation-space only if gate shows necessity; components codec transition refinement frozen sequence; replay buffer real trajectories.
- Efficiency ledger: latent token count, rollout cost, reconstruction gate, action-conditioned accuracy.

## 11. KV cache training-aware compression

Absorbed discourse:
- Serving survey focuses serving-time off-the-shelf; broader survey distinguishes long context memory augmentation kernel fusion operator scheduling training-time KV compression fine-tuning KV reuse; KVCC central reduces memory; low-rank methods learn extra params requiring training out scope sKis; structural compression layer head channel token; DeltaKV residual long-range similarity. (https://aclanthology.org/2026.findings-acl.1916.pdf)
- KV-CAT continued pretraining incentivizes compressible representations; train-time KV sparsification policy masks KV slots during training forces fewer slots learn representations amenable post-hoc compression; improves quality-budget tradeoff downstream retrieval long-context QA perplexity compressed-prefix continuation. (https://arxiv.org/pdf/2605.05971)
- KV optimization five directions eviction compression hybrid memory novel attention combinations; KVQuant first token FP16 due large attention even less important; aggressive compression preserving fidelity ultra-long feasible; table KVQuant memory3.7-6.9x speedup1.7x <0.1 ppl 3-bit long-context challenges dequant. (https://arxiv.org/html/2603.20397)
- I/O survey GQA combined reduce KV cache I/O16-32x relative full-precision MHA; attention sparsity visual textual modality-aware KV more aggressive visual tokens savings beyond modality-agnostic; CacheGen learned codebooks PCIe. (https://link.springer.com/article/10.1007/s10462-026-11651-1)
- Memory-centric compression long context selective memory; KV methods estimate future utility recency accumulated attention attention sinks query head layer importance quantization merging low-rank reuse; encoder-decoder context compression large-scale training trade-off performance compression speed peak memory. (https://arxiv.org/html/2610.21165)
- Rate-distortion memory compaction formalism layers KV cache; trainable sparse attention training-free heuristics fix compaction operator after model trained ask frozen weights tolerate; on learnability training-free end query-adaptivity query-agnostic; XKV cross-layer aligned singular vector. (https://arxiv.org/html/2607.08032)

Geodesic mapping:
- Training-aware KV arm: KV-CAT style sparsification during continued pretraining; quantization-aware KV training; modality-aware visual aggressive; cross-layer/head/channel structural only with gate.
- Report cache budget quality tradeoff, KV I/O reduction, long-context recovery.

## 12. Speculative decoding distillation

Absorbed discourse:
- Optimal speculative decoding survey unified analysis factors bound acceleration; draft alignment KD transfers teacher lightweight student; DistillSpec adapts KD SSM generate own training data avoiding conventional distillation reliance task-specific outputs ground-truth labels; self-drafting comparison layer skipping subnetworks target hidden states future token predictor external corpora historical outputs context caches; training skip-policy optimization early-exit adaptation architectural extensions specialized little-to-none; layer configs may not generalize; retrieval coverage matching sensitivity. (https://dl.acm.org/doi/full/10.1145/3846171)
- Multimodal speculative survey drafter capacity distilled target architecture weight sharing knowledge transfer; feature-level distillation explicitly matches drafter target logit hidden-state; MASSV two-stage projector pretraining paired image-text then self-data distillation target VLM compact drafter; Spec-LLaVA online logit distillation drafter training aligning output distribution target each token. (https://www.preprints.org/manuscript/202603.2344)
- SpecKD plug-and-play dynamic token-level gating propose-and-verify outperforms strong KD baselines stable training capable students SOTA; on-policy/off-policy student-generated outputs mitigate exposure bias. (https://arxiv.org/html/2510.24021v1)
- TVP matched well-tuned training TV matches or surpasses several published draft-training objectives fine-tuning fixed TV KL mixture same training scratch; draft training often distillation cross-entropy forward KL. (https://arxiv.org/pdf/2611.00588)
- Speculative decoding less speculative than you think draft distribution closer target training methods; PTP sampling randomness auxiliary inputs jointly predict multiple future tokens. (https://arxiv.org/html/2611.27891v1)

Geodesic mapping:
- Draft arm only after target gate green; KD draft alignment DistillSpec-style own data; self-drafting layer skipping/early exit only when generalization gate green; multimodal draft feature-level distillation; TV/KL objective arm same-seed acceptance rate, tokens/s, energy/token.
- Report draft overhead, acceptance rate, target consistency.

## 13. Hardware-aware NAS AutoML

Absorbed discourse:
- NLP NAS survey task-oriented text representation classification sequence modeling generation info extraction; search efficiency bottleneck; training-free reduce search cost ~three orders enabling rapid exploration; evolutionary competitive 5000-15000 evaluations; gradient GPU-days instability discretization gaps; training-free three-orders speedup cost7-12% performance loss; multi-objective generative search. (https://link.springer.com/article/10.1007/s10462-026-11550-5)
- HW-NAS ACO HW-NAS multi-objective accuracy hardware efficiency latency energy memory; real-world accuracy only insufficient; estimators avoid training/executing every candidate every schedule; cross-layer cross-device co-search distributed pipeline-parallel compiler schedules interact architectural partitioning; NACOS jointly optimize segmentation tensor slicing compiler transformations tiling communication overlap minimize end-to-end latency memory hardware topology. (https://dx.doi.org/10.1016/j.sysarc.2025.103645)
- LLM-NAS partitions search space complexity niches prompt context search feedback generations; predictor accuracy estimation latency lookup training-free; stronger Pareto hypervolume IGD low online overhead. (https://dl.acm.org/doi/pdf/10.1145/3795101.3805321?download=true)
- LLMForge multi-backend HW-NAS infinite-head attention edge; converts pretrained model elastic supernet jointly trains sampled subnetworks shared weights avoiding separate candidate training; five pretrained135M-4B; eight configs reduces modeled energy per token median8.4% relative uniform scaling matched supernet validation loss; supernet trains at most0.0082% base pretraining tokens; physical hardware lower measured energy per token7.6% Pixel Watch5 decode energy4.0-8.9% H100. (https://arxiv.org/abs/2605.17653)
- HERCULES hardware-efficient robust continual NAS framework roadmap integrated algorithmic architectural hardware-software co-design lifelong. (https://arxiv.org/pdf/2605.04103)

Geodesic mapping:
- Architecture arm HW-NAS multi-objective energy latency memory accuracy; training-free estimators first, evolutionary/gradient only when budget gate green; LLM-NAS niche feedback acceptable only as search operator with training-free eval and Pareto gate; supernet shared weights only if supernet loss gate green and pretraining token budget tiny.
- Report Pareto coverage hypervolume IGD, measured energy per token on target hardware, not only modeled.

## 14. Asynchronous distributed training RL

Absorbed discourse:
- Edge LLM training survey asynchronous robustness bounds staleness fault-tolerant communication WAN fail default; axes pretraining vs fine-tuning coordination synchronous asynchronous infrequent-synchronization; async workers push updates whenever finish local; benefit higher utilization stragglers heterogeneity; cost staleness update computed outdated when applied; bounded-staleness SSP canonical workers proceed asynchronous bounded lag staleness explicit knob; slower devices weaker links stragglers stale updates non-iid amplifies optimization error delayed uneven participation; temporal staleness effects dominate async geo-distributed. (https://arxiv.org/pdf/2610.32215v2)
- One-step gradient delay not barrier large-scale async pipeline parallel LLM pretraining; optimizer-agnostic Error Feedback-inspired correction mitigate delay; async runs stable; Async PP + Error Feedback closes final gap sync baseline entirely same hyperparameters first successful no quality degradation; fixed staleness crucial stable Async PP larger depths; robust optimizers Muon AdaMuon SOAP NorMuon Error Feedback recovers roughly50-70% degradation delayed training. (https://arxiv.org/html/2606.30634)
- Bringing order async SGD optimality data-dependent delays momentum; existing delay-adaptive learning rates staleness-aware filtering attenuate/discard delayed gradients bias simpler faster samples overrepresented complex delayed suppressed; momentum framework preserve information delayed gradients mitigate staleness; first optimal convergence rates data-dependent delays convex nonconvex smooth. (https://arxiv.org/html/2605.02043v2)
- FRESCO consistency control async pipeline parallel training; instability inconsistent gradient computations; error signals coupled forward-time features not parameter states; chain inconsistency partial gradients chained across parameter versions; gradient staleness chain-consistent no current param; protection capacity accumulate reapply once constraints expire resembling error feedback; delayed updates stale reuse nontrivial. (https://arxiv.org/pdf/2611.11238)
- Training-inference mismatch LLM RL policy lag trainer updates bias next update enlarges lag feedback loop; importance ratio factors training-inference discrepancy policy staleness needs log-probs old weights; asynchronous GRPO collapse staleness-induced update bias positive feedback across sync periods sustains; COPC couples correction policy ratio advantage estimate; GAC successive gradients aligned projects update off stale-aligned; SAT shrinks one side PPO trust region log-ratio proxy staleness; GMC-GRPO caps importance mass group bounds bias trajectory weighted estimators; stale but stable staleness-adaptive trust regions asynchronous RL. (https://arxiv.org/pdf/2610.40945)
- A-3PO async LLM training staleness-aware proximal policy approximation; decoupled PPO successful deal high data staleness async RL; decoupled loss improves coupled-loss standard PPO GRPO stability introducing proximal policy decouple off-policy correction importance weight from policy update trust region; staleness-aware proximal probability interpolation eliminates computation cost proximal policies decoupled loss retaining trust-region; 1.5B8B up to1.8x speedup comparable task performance superior stability vs decoupled PPO sync baselines larger scales. (https://arxiv.org/html/2512.06547v2)
- CAC async non-blocking bounded staleness distributed ML; existing relaxed consistency either force fast workers wait stragglers stale-synchronous or no upper bound data staleness async negatively quality/performance; CAC guarantees upper bound data staleness async without forcing fast wait slow. (https://dl.acm.org/doi/10.1016/j.future.2025.108317)
- Staleness-learning rate scaling laws async RLHF; high-throughput RLHF decouple rollout generation policy optimization learner updates stale rollouts; async GRPO discrepancy policy generated rollouts current learner off-policy bias destabilize; two-phase stable improvement abrupt degradation interaction staleness LR structured regimes; stale rollouts per-step surrogate-gradient bias O(S eta) local smoothness; decomposition behavior policy explicit surrogate gradient. (https://arxiv.org/html/2607.01083v2)

Geodesic mapping:
- Async arms only bounded staleness SSP/CAC; Error Feedback mandatory; fixed staleness knob; momentum preserve delayed gradients; FRESCO consistency before async pipeline; async RL staleness-LR scaling and A-3PO proximal policy before async GRPO.
- Gate same-seed sync baseline, async-EF final gap, speedup, staleness-age discard effectiveness, rollout staleness bias O(S eta) bound.

## 15. Continual optimization

Absorbed discourse and mapping in design doc Arm6; plus model editing unlearning distillation pruning quantization under continual optimization broad post-training. (https://arxiv.org/html/2610.33451)

## 16. Multimodal unified training

Absorbed discourse and mapping in design doc Arm7; discourse includes tokenization objective evaluation structural challenges pure-text paradigm. (https://arxiv.org/html/2610.33451)

## 17. Federated learning

Absorbed discourse:
- FedLLM opportunities challenges: training billion-parameter models on heterogeneous devices costly; non-IID distributions difficult; model poisoning security; excessive communication overhead; lack standardized benchmarks; personalization vs global consistency unresolved. Emerging solutions differential privacy secure aggregation homomorphic encryption. (https://link.springer.com/article/10.1007/s10994-026-07142-7)
- FedLLM survey focuses federated fine-tuning and prompt learning; only model updates exchanged, reduces privacy risks collective diverse dataset; challenges efficiency personalization privacy security. (https://arxiv.org/html/2409.15723v3)
- Federated distillation parameter exchange communication costs and compatible architectures; FD schemes for LLMs; FD and parameter-based FL expose different information, neither uniformly more private; existing FD reduces exposure by limiting transmitted knowledge constructing proxy data or integrating DP secure aggregation encryption. (https://dl.acm.org/doi/full/10.1145/3857792)
- Edge FedLLM robustness privacy trustworthiness lifecycle pretraining deployment; communication cost system heterogeneity privacy scalability; edge pruning quantization; trade-offs privacy robustness performance. (https://www.icck.org/article/abs/jrsc.2026.942513)

Geodesic mapping:
- Federated arm only when training must consume private multi-client data without centralizing raw data; otherwise centralized C11 pipeline stays owner.
- Gate privacy ledger: raw-data minimization, communication bytes per round, poisoning defense recall, personalization/global consistency trade-off same-seed.
- Federated distillation only if parameter exchange incompatible or too costly; report information exposure model.

## 18. Machine unlearning model editing

Absorbed discourse:
- Unlearning families: exact unlearning through data partitioning sharded isolated sliced aggregated training; approximate parameter-level gradient/preference optimization gradient ascent negative preference; representation/output-level activation steering model editing inference-time guardrails. (https://doi.org/10.2139/ssrn.7433765)
- LLM unlearning cyber defense three-level framework behavioral suppression representation attenuation true forgetting; method families gradient ascent/descent influence parameter saliency low-rank adapters localized editing; non-gradient model editing knowledge editing DP inference-time input modification; gradient-based dominate due compatibility scaling. (https://arxiv.org/html/2607.16227)
- Unlearning methods data-centric parameter-centric architecture-centric hybrid other; evaluation benchmarks metrics forgetting effectiveness knowledge retention robustness; open scalable efficiency formal guarantees cross-language multimodal adversarial relearning; hybrid ensemble-student distillation prompt interventions editing-unlearning hybrids; auxiliary memory retrieval localize edits. (https://arxiv.org/pdf/2601.13264)
- When forgetting fails: 50 methods training-time post-training inference; existing predominantly behavioral suppression rather than robust knowledge erasure; targeted info recoverable adversarial prompting few-shot re-adaptation low-bit quantization; full retraining expensive selective editing efficient; training-time DP-SGD SISA too expensive impractical; across every method forgotten knowledge recoverable fine-tuning quantization prompt manipulation. (https://hal.science/hal-05653389v1/document)
- Multimodal unlearning vision language video audio; interventions data side during training architecture-constrained edits decoding; training-free closed-form parameter representation edits; architecture editing locate-then-unlearn prune freeze controlled regrowth. (https://aclanthology.org/2026.findings-acl.1379.pdf)
- Dynamic model evolution software engineering unlearning privacy copyright security; editing knowledge freshness behavioral repair; continual temporal drift capability expansion; 42 studies 11 unlearning 13 editing 18 continual. (https://doi.org/10.1016/j.knosys.2026.117457)
- Lifecycle alignment safety usability lightweight adaptation PEFT adapters knowledge editing machine unlearning second front eroding/restoring safety; open multimodal cross-lingual safety dynamic value pluralism clearer guarantees editing unlearning. (https://dl.acm.org/doi/10.1016/j.neunet.2026.108996)

Geodesic mapping:
- Unlearning arm only after forget-set gate: behavioral suppression alone is failure; require recovery probes adversarial prompting few-shot re-adaptation low-bit quantization fine-tuning before claiming erasure.
- Editing arm knowledge freshness behavioral repair; report residual prior knowledge and retrain cost.
- Architecture editing locate-then-unlearn prune freeze regrowth only with capability retention gate.

## 19. Agent memory training

Absorbed discourse:
- Agent memory write-manage-read loop coupled perception action; taxonomy temporal scope representational substrate control policy; mechanism families context-resident compression retrieval-augmented stores reflective self-improvement hierarchical virtual context policy-learned management; benchmarks Agentic Memory MemBench MemoryAgentBench MemoryArena. (https://arxiv.org/html/2603.07670)
- Agentic Memory trains store retrieve update summarize discard as callable tools via three-stage RL supervised warm-up task-level outcome rewards step-level GRPO; learned policies discover non-obvious strategies preemptive summarization before context full but training cost substantial. (https://arxiv.org/html/2603.07670)
- Unified memory taxonomy natural language tokens intermediate representations parameters; decouple memory abstractions from model-specific inference/training. (https://aclanthology.org/2026.aacl-long.169/)
- Memory life cycle storage substrate system role; cognitive-inspired concepts lightweight motivation; roadmap persistent adaptive auditable safe. (https://arxiv.org/abs/2610.35089)
- Foundation agent memory substrate internal parametric external retrieval; cognitive sensory working episodic semantic procedural; subject user-centric personalization agent-centric experience; single/multi-agent; evolution prompting fine-tuning RL policies. (https://arxiv.org/html/2602.06052)
- Storage reflection experience evolutionary framework trajectory preservation refinement abstraction. (https://arxiv.org/html/2605.06716)
- Adaptation agentic AI post-training memory skills T1 agent-agnostic reusable modules any agent call; T2 agent-supervised uses agent outputs train memory systems skill libraries lightweight subagents; compare cost flexibility generalization deep research software dev computer use drug discovery. (https://arxiv.org/abs/2512.16301)
- Agent training process history management trajectory short-term memory efficient encoding retrieval optimize sequential decision; Memory-R1 manage utilize memories via RL. (https://aclanthology.org/2026.aacl-long.35/)

Geodesic mapping:
- Memory arm separate module, not parametric absorption by default; learned memory policy only after distill/SFT gate and cost ledger per operation.
- Gate retrieval accuracy task completion memory cost per operation recovery; no benchmark eval-only leakage.
- WuBuMemory existing module is absorption surface; training discourse here governs policy-learned management, not raw storage.

## 20. Adversarial robustness training

Absorbed discourse:
- Most robustness studies focus data preprocessing optimization training strategies model architecture optimization post-processing; adversarial training categorizes single-step multi-step integrated adversarial depending iterations auxiliary model; continuous adaptive training and continuous adversarial IPO proposed for LLMs. Fundamental challenges inherent robustness-accuracy efficiency trade-off under empirical risk minimization; vast majority optimize pre-defined simplified threat model leading poor OOD attacks different norms semantic perturbations physical world; need break Min Max framework new definitions objectives. (https://link.springer.com/article/10.1007/s10462-026-11558-x)
- Position paper: adversarial ML for LLMs problems less clearly defined harder to solve even more challenging evaluate; decade may fail meaningful progress; nonrigorous evaluations hinder. (https://proceedings.mlr.press/v306/rando26a.html)
- Data security survey defenses adversarial training data cleaning output guardrails RLHF data augmentation RAG agent; AT offers moderate robustness gain at cost clean accuracy, RLHF frequently reduces hallucinations improved AUROC, data augmentation tends mitigate social bias without degrading task performance. (https://link.springer.com/article/10.1007/s44443-026-01200-9)
- LLM safety survey defenses adversarial training robust fine-tuning differential privacy content filtering; stages input-level safety training-time alignment inference-time guarding. (https://link.springer.com/article/10.1007/s10994-026-07060-8)
- Trustworthy foundation SLR vulnerabilities rarely isolated prompt model data deployment interact high-stakes; training-time defences improve robustness before deployment; prompt-based adversarial example generation expands AT set improves resilience crafted inputs. (https://link.springer.com/article/10.1007/s10207-026-01339-6)

Geodesic mapping:
- Robustness arm only with OOD attack battery beyond pre-defined threat model; report ASR clean accuracy efficiency robustness ledger.
- Do not claim robustness progress from in-distribution AT alone; position paper caution applies.
- Guardrails separate inference-time layer; training-time alignment gate before guardrails.

## 21. RAG training

Absorbed discourse:
- RAG survey training retriever encoder dense methods goals semantic representations accelerate encoding domain-specific representations; training generator updates parameters or retrieval fusion modules; LLM training resource/time; PEFT LoRA addresses fine-tuning; only fine-tuning fusion low convergence overfitting; jointly tuning generator and fusion better if sufficient resources; independently versus jointly training retriever and generator; challenges computational complexity large-scale retrieval marginalization latent documents training instability retrieval collapse interdependent retriever-generator feedback loops. Training paradigms with and without KB updates. (https://link.springer.com/article/10.1007/s10462-026-11605-7)
- RAG role expanded into training-time augmentation low-resource; RADA retrieval-enhanced data augmentation constructing synthetic training instances improved generalization sparse domains; retrieval-informed sampling strategies curriculum design especially biomedical scientific labeled data expensive; LLM performance enhanced shaping training context. (https://arxiv.org/html/2610.01936)
- RAG addresses static parametric knowledge staleness hallucinations limited domain adaptability weak traceability high updating costs. (https://link.springer.com/article/10.1007/s10462-026-11716-1)

Geodesic mapping:
- RAG training arm only retrieval-informed curriculum or retriever-generator joint when gate beats parametric-only arm under matched compute.
- Report retrieval collapse probe, retriever/generator cost ledger, KB update cost, traceability.
- External knowledge stays module; parametric absorption default only if same-seed gate says otherwise.

## 22. Neuro-symbolic training

Absorbed discourse:
- Neurosymbolic LLM survey limited systematic understanding how symbolic AI effectively integrated; taxonomy symbolic integration roadmap; fewer studies target early intervention pretraining training tightly integrated algorithm-level; pretraining/fine-tuning symbolic information can influence learning objectives or task-specific adaptation; inference/post-training preserve params shape retrieval verification reasoning control; training/post-training LLMs symbolic encoders/decoders constructing symbolic resources knowledge graphs logic embeddings. (https://link.springer.com/article/10.1007/s10796-026-10794-4)
- Neuro-symbolic survey 2020-mid2026 four themes performance understandability reliability ethics; three structural patterns training-time coupling I2 symbolic rules constraints KGs ontologies shape training or learned representations via loss regularizer compiler accounts largest share measured performance gains; cost overhead artifact-validity risk mis-specified stale knowledge propagating learned representations. (https://neurosymbolic-ai-journal.com/system/files/nai-paper-981_0.pdf)
- Task-directed survey frameworks rule mining rule enforcement program synthesis; FedNSL federated DocRE; variational expectation maximization constrains rule search space reducing training rounds competitive. (https://arxiv.org/pdf/2603.03177)
- Neuro-symbolic pathways AGI NSV Loop compositional reasoning trustworthy deployment formal guarantees safety-critical; differentiable neural perception discrete symbolic computation; examples accuracy and data reduction industry accuracy improvement symbolic validation nonpeer D. (https://link.springer.com/article/10.1007/s13748-026-00463-7)
- Neuro-symbolic NLP taxonomy Kautz integration types injective federative; federative architectures consistently outperform injective but underexplored; F-G symbolic modules training data generators neural components symbolic generator ensures generated data satisfies formal requirements neural learns verified dataset; injective approaches small gains1-2% vanish more training data. (https://pmc.ncbi.nlm.nih.gov/articles/PMC13236960/)
- LLM NSC taxonomy neural models support symbolic reasoning symbolic mechanisms guide neural collaborative systems during learning/inference; integration data-level augmentation symbolic supervision inference-time augmentation reasoning tools representation-level formal symbolic languages. (https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7182798)
- Mathematical reasoning integrated survey AlphaGeometry neural proposer specialized symbolic engine; coupling LLMs decision procedures SMT solvers computer-algebra underexplored early LLM+Z3 SageMath Lean-hammer substantial gains pure-LLM baselines; reward hacking RLVR training. (https://arxiv.org/html/2606.08728)

Geodesic mapping:
- Neuro-symbolic training arm only federative architectures or training-time coupling with artifact-validity gate; injective small gains alone not adoption.
- Symbolic generator verified dataset gate before neural learns; stale/mis-specified knowledge probe.
- Math reasoning verified discovery arm separate reward-hacking gate.

## Absorption discipline

- External surveys are reference only. Reimplement scoring composition ledger executor argv in C11 behind `make test_<name>` fail-closed.
- Every citation above is a discourse pointer, not proof this tree will reproduce it; only our gate output counts.
- A method family with no arm yet is an open gap, not an accepted method.
- When two families conflict, run both same-seed and report both efficiency ledgers; do not average.
- Aggregate all discourse does not mean accumulate every method; it means map every family, choose by gate, and delete duplicates into one owner.
