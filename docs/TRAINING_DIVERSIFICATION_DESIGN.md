# WuBu base-model training diversification design

Status: design proposal grounded in 2026 online research. No arm below is claimed measured until its own gate prints green on this tree; baseline numbers quoted from `README.md`/`WUBU_SPEC.md` are historical owner-run results, not audit-gate reproductions.

Current training is one kind: fixed mixed corpus, single next-token objective, one geometry preset, sequential stable training, and a single final checkpoint. The design below splits pretraining into measurable arms and gates each arm separately before scaling the headline.

## Arm 1 — phased data curriculum instead of one fixed mix

Research basis:
- Data mix and curriculum are separate controls; phased pretraining varies domain proportions across phases, keeps reasoning-heavy data later, changes distribution gradually, and uses staged general-to-code/tool-use/long-context/agent data (A Survey of Large Language Models, https://link.springer.com/content/pdf/10.1007/s11704-026-60308-3.pdf).
- Multi-stage pipelines pair curriculum with strategic replay to curb forgetting; curricula sequence by difficulty or learnability, and late-stage annealing is distinct from offline filtering (A Data-Centric Perspective on the Lifecycle of LLMs, https://arxiv.org/html/2612.34128).
- Curriculum pretraining over 200 models up to 100B tokens cut steps 18–45% to baseline; warmup curriculum before random sampling sustained up to 3.5%; best difficulty signals were compression ratio, lexical diversity MTLD, and readability Flesch Reading Ease (Beyond Random Sampling, https://aclanthology.org/2026.eacl-long.271/).

Design:
1. Phase pretraining into general foundation -> domain/structured mix -> reasoning/code/long-context/agent data, with gradual domain reweighting between phases.
2. Score difficulty by compression ratio, MTLD, Flesch; use pacing or interleaved curricula, not only vanilla easy-first.
3. Keep a warmup-curriculum window before standard random sampling.
4. Anneal on upsampled high-quality math/code data; do not mix eval-only data into training.

Gate: same-seed step/token-matched baseline versus curriculum arm; report steps to baseline BPC, final held-out BPC/PPL per domain, and difficulty-signal ablations. Never quote pooled improvement without per-domain table.

## Arm 2 — learnability-aware sampling and replay scheduling

Research basis: Learnability curricula prioritize examples by difficulty or reward variance; late-stage annealing modulates exposure (Data-Centric survey above). Spaced Repetition Training recovers 5–37 pp old-knowledge accuracy lost by naive continual pretraining while preserving new knowledge (https://arxiv.org/pdf/2608.17530). Replay of pretraining data greatly reduces forgetting; self-generated replay can substitute when pretraining data is unavailable (Forgetting in Language Models, https://arxiv.org/html/2605.26097).

Design:
1. Sample by learnability window: prompts the current model solves sometimes, not always/never.
2. Schedule old-domain replay with SM-2-style spaced repetition rather than uniform replay.
3. When continuing on new data, replay pretraining data or self-generated data; keep low LR where capacity is saturated.

Gate: old-domain benchmark recovery pp, new-domain gain, stability-plasticity tradeoff versus naive CPT and uniform replay.

## Arm 3 — synthetic data and distillation arms, chosen by compute split

Research basis:
- Small-model families commonly use synthetic data and explicit curation; distillation from a larger teacher and RL beyond preference optimization each appear in more than half of 22 families (SLMs Can Still Pack a Punch, https://arxiv.org/html/2501.05465).
- Distillation scaling laws predict student performance from teacher/student compute split; distillation outperforms supervised pretraining only up to a compute level depending on student size or teacher reuse; very strong teachers can saturate or reverse logit distillation, small undertrained teachers can still help (same survey).
- Pretraining under infinite compute: train data-efficient teacher, sample unconditionally, mix real and synthetic tokens to avoid collapse; fresh student can outperform teacher (ICLR 2026, https://proceedings.iclr.cc/paper_files/paper/2026/file/79682ef54677a2cb3dfb8383b372037f-Paper-Conference.pdf).
- Synthetic Bootstrapped Pretraining learns inter-document relations then synthesizes corpus for joint training; compute-matched 3B/6B experiments (https://proceedings.iclr.cc/paper_files/paper/2026/file/382a8606a85ca6ec7c06185a1a95ce8b-Paper-Conference.pdf).
- Generative Curation distills curation into a small cascade and rewrites documents for utility (https://arxiv.org/pdf/2612.02061).

Design:
1. Run privileged self-teacher loop first; keep only oracle-better teacher positions.
2. Choose distillation only when teacher/student compute split favors it; reuse one teacher across students when possible.
3. Mix real tokens with teacher-sampled synthetic tokens; guard model collapse with real-data floor and diversity checks.
4. Reuse saved teacher RL rollouts instead of separate generation pass where pass rates and log-likelihoods are already recorded (Don't Discard Your Rollouts, https://arxiv.org/pdf/2611.26803).
5. Vendor external frameworks as reference only; reimplement scoring/composition/ledger/executor argv in C11 behind `make test_<name>` with fail-closed gates.

Gate: same-seed student BPC and downstream score versus supervised-pretraining-only arm; teacher-quality gate; collapse detector on synthetic fraction; rollout-reuse accuracy versus canonical distillation at zero extra inference cost.

## Arm 4 — post-training staged as distill-first, then verifiable RL

Research basis:
- Small model and bigger model already does task well -> distill first, RL later; DeepSeek distillation into small models beat direct RL; Qwen3-8B on-policy distillation beat RL by 7-10 points at ~1/10 compute (LLM Field Guide 08, https://pongsak.dev/2026/11/06/llm-field-guide-08-adapting-a-model/; Hitchhiker's Guide, https://arxiv.org/abs/2606.24937).
- GRPO verifier tasks: curate prompts current model solves sometimes; G=8 balances variance and cost (DL4Sci GRPO notes, https://elynncc.github.io/rl-book/docs/04-rl-for-llms/04-rlvr-grpo/).
- SPEC-Distill teacher prefixes as early scaffold then speculative self-reuse cut online rollout tokens ~60% and rollout time 10.90->7.06 hours on Qwen3-4B (https://aclanthology.org/2026.emnlp-main.814.pdf).
- Rollout reuse from GRPO metadata matches canonical distillation across maths/coding (arXiv 2611.26803 above).

Design:
1. Cold-start SFT on good trajectories before RL.
2. Distill from stronger teacher first; only add GRPO on verifiable tasks with isolated sandbox and tamper-proof verifier.
3. Use intermediate-difficulty prompts; G=8; tiny LR ~1e-6 for preference/GRPO unless measured otherwise.
4. Prefer teacher-prefix scaffolding early, then speculative self-reuse; reuse rollout metadata.
5. Anti-hacking gates: hidden tests, KL early stop, group degeneracy guard.

Gate: verifier accuracy on held-out tasks with Wilson 95% CIs, reward hacking probes, KL to reference, rollout token cost; token- and compute-matched non-teacher controls over at least 3 seeds with teacher train+inference cost counted separately, per-domain BPC, and efficiency (`params`, resident bytes, disk footprint, energy/token, latency/token); the gate fails on unmatched budgets.

## Arm 5 — capacity growth through sparse MoE and upcycling, not only dense scaling

Research basis:
- MoE survey five dimensions: expert granularity, topology, routing freedom, load-balancing scope, execution; 2026 common combination token-choice Top-k + fine-grained experts + optional shared path + global/batch-wise balance or ALF + topology-limited routing + dropless kernels/communication overlap + runtime placement (https://ar5iv.labs.arxiv.org/html/2608.08650).
- MoE scaling law factors: data size, total size, activated size, number active experts, shared-expert ratio; 450 controlled experiments (https://aclanthology.org/2026.emnlp-main.1227.pdf).
- Sparse upcycling converts dense checkpoint into MoE to avoid training from scratch; drop-upcycling and partial re-initialization combat expert homogeneity; dense equal-quality model may be simpler/cheaper at small deployments (https://zenodo.org/records/21610062/files/04_moe-training-sparse-upcycling.pdf).
- Expert pruning mid-training then distillation: Inkling 2 Mini pruned 384->128 experts per layer then distilled (SLM survey above).
- Balancing scope crucial for specialization while maintaining utilization; small-scale testbed 50M active/270M total generalizes 35x (https://arxiv.org/pdf/2604.07030v1).

Design:
1. Grow capacity by fine-grained experts with shared expert and Top-k routing; keep per-token compute bounded.
2. Upcycle existing dense checkpoint rather than from-scratch MoE; apply drop-upcycling/partial reinit if experts homogenize.
3. Sweep activated experts/shared ratio at small scale before large commitment; report scaling-law factors.
4. Prune dead experts mid-training only with fitness gate and distillation recovery.

Gate: expert utilization and specialization metrics, load balance without token dropping, upcycle parity versus from-scratch MoE at matched compute, inference cost per token.

## Arm 6 — continual learning with replay, spaced repetition, and capacity-aware updates

Research basis above Arm2 plus:
- Small models fewer heads more forgetting; LightLoRA sparse fine-tuning for SLM continual learning (https://aclanthology.org/2026.emnlp-main.1099.pdf).
- Time-incremental CPT did not cause catastrophic forgetting when data implicitly replays pre-cutoff content; forgetting is property of disjoint regimes (https://arxiv.org/html/2609.23916v1).
- Component-level interventions: V/O rollback improves prior-domain Wiki while leaving new domains nearly unchanged; MLP rollback recovers Wiki but damages new domains; Q/K rollback no recovery (https://aclanthology.org/2026.findings-emnlp.1583.pdf).
- SCALE width upscaling inserts lightweight expansions into linear modules while freezing pretrained parameters, preserves residual/attention topologies (https://aclanthology.org/2026.findings-acl.2037.pdf).
- Upscaling reuses learned behavior when training larger; include English replay during target-language CPT (https://aclanthology.org/2026.findings-aacl.221.pdf).

Design:
1. Continual arms replay pretraining/self-generated data; use spaced repetition scheduling.
2. Prefer V/O-targeted rollback probes before global rollback; log component-level intervention profiles.
3. Use width upscaling with frozen pretrained parameters for capacity without perturbing base functionality.
4. Include general replay in domain CPT; avoid disjoint regimes.

Gate: old-domain recovery, new-domain gain, stability-plasticity tradeoff, component rollback probe table.

## Arm 7 — unified multimodal pretraining through one token/latent interface

Research basis:
- Unified MLLMs any-to-any; tokenizers continuous or discrete; audio codec VQ-VAE EnCodec SoundStream WavTokenizer (https://aclanthology.org/2026.findings-acl.1853.pdf).
- Unified tokenization bottleneck: modality-specific tokenizers produce misaligned abstractions and uneven lengths; shared continuous latent spaces, shared discrete codebooks, variable-rate hierarchical compression, tokenizer-scheduler co-design (https://arxiv.org/html/2609.19445).
- Native all-modal next-token autoregression: Chameleon Janus-Pro map all modalities into shared token space; modal quantizers/VAEs pretrained independently and frozen; images/audio/text same gradient treatment same softmax (Toward Native Multimodal Modeling, https://aclanthology.org/2026.findings-emnlp.220.pdf).
- One transformer early fusion all modalities often MoE; multimodal input/output decoder heads VAE/DiT/codec (Frontier VLM survey, https://arxiv.org/pdf/2501.02189).
- Omnimodal embeddings hybrid distillation; semantic vs acoustic tokens SpeechTokenizer RepCodec Language-Codec (https://arxiv.org/html/2611.00172v1).

Design:
1. Encode all modalities through one canvas/codec contract before pretrain claims; single encoder head as doctrine.
2. Pretrain modal quantizers/VAEs independently and freeze before joint training; shared token stream or shared latent space.
3. Prefer variable-rate hierarchical compression to keep sequence lengths balanced; tokenizer-scheduler co-design for KV reuse.
4. Split semantic and acoustic tokens where speech is required; measure token counts per modality.

Gate: modality roundtrip PSNR/SNR or equivalent codec gate, cross-modal retrieval/alignment, unified next-token loss parity, per-modality token budget.

## Arm 8 — asynchronous distributed training with staleness controls

Already covered by async-training recipes; do not adopt unbounded async. Every arm names staleness and control:
- one-step delay with Error Feedback before claiming speed; same-seed sync versus async-EF gate and quote both BPC delta and speedup.
- clip gradients under async delays; discard/downweight stale updates by age; ordered local momentum aggregation; rescale worker stepsizes to worker speed; bound weight-version inconsistency PACI/FRESCO; couple staleness budgets to task difficulty; off-policy corrections for stale rollouts.
Gate: same-seed sync baseline, async-EF BPC delta, speedup, staleness-age discard effectiveness.

Status (measured on the live `wubu_fast` training path): runtime controls landed as `--async-delay 1|2`,
`--async-max-staleness`, `--async-stale-decay`, `--async-grad-clip`, `--async-ef`. Gate:
`scripts/wubu_async_train_gate.py` (same-seed sync/async/EF plus control checks for EF banner,
staleness drop, stale decay and gradient clipping). At 5 steps seed 42: sync 4.6369 train / 6.5838
BPC, async one-step 4.9308 / 6.7628 BPC (+0.179), async+EF 4.8401 / 6.7246 BPC (+0.141), measured
throughput speedup 0.8-1.2x across reruns (noise-level at 5 steps). EF recovers ~0.038 BPC of the
gap but async remains worse than sync; `delay=2` with `max_staleness=1` dropped 1 of 4 gradients.
The earlier 23dd4be finding (-0.1007 BPC at scale) stands: Arm 8 is not a quality win. See
`docs/ASYNC_STALENESS_CONTROLS.md`.

## Cross-cutting rules

- Measure chance before model; large suites n240 independent seeds far-distractor control; per-family and CI beside pooled p; locks move only live gate agrees with large suites.
- Report SKIP as failure; ablate before scaling headline; quote arm that moved gate not run that moved BPC.
- Every arm gets own suite run on its checkpoint; no lock moves on curriculum-fixture-only evidence.
- Amoeba lifecycle: train diagnose mutate validate archive rollback repeat; every batch closes gaps; at zero open gaps spawn fresh research axis.
- Budget from body: aligned 56,376,832-param geometry ~1.13B tokens Chinchilla; micro honest run 150-300M tokens; growth to 70M must come with more data.
- Never name model by parameter count; runtime dims; no fixed geometry/capacity/schedule per revolver doctrine.

## Immediate next steps

1. Land Arm1 pilot on current tiny/base preset with same-seed Euclidean and Poincare controls; report steps-to-baseline and per-domain BPC.
2. Land Arm3 privileged self-teacher first, then teacher-sampled synthetic mix arm with collapse detector.
3. Land Arm4 distill-first pilot on SFT pack; only then GRPO verifier arm with hidden tests.
4. Land Arm5 upcycling pilot from existing dense checkpoint; report expert utilization and load balance.
5. Land Arm6 replay/spaced-repetition pilot on domain CPT; report old-domain recovery.
6. Land Arm7 codec/canvas roundtrip gate before any multimodal pretrain claim.
7. Re-run full 106-gate regression after each arm; no push until green.
