# AetherHub Multi-Pool Sync + Omni Curation (Gate AE)

Phase 6 Lane 5 adds two config-driven subsystems and one strict gate:

- **Part A** — DiLoCo-style multi-pool synchronization with Nesterov outer
  momentum and geodesic absorption into the shared Poincaré-ball checkpoint
  (`include/wubu_aether_sync.h`, `src/wubu_aether_sync.c`).
- **Part B** — a NeMo-Curator-style Omni curation pipeline
  (`scripts/wubu_omni_curator_pipeline.py`) with SemDeDup, fastText-style
  quality filtering, multimodal metadata, Nemotron-4-style SDG and the
  D10/D11/D12 sniff scoreboard recomputed before and after curation.
- **Gate AE** — `scripts/wubu_aether_sync_gate.py`, wired into
  `scripts/wubu_regression_eval.sh` and the `eval-aether-sync` Make target.

No version suffixes are used in filenames, symbols, structs or binaries.
Every curvature, radius, hyperparameter and threshold is supplied by config,
CLI or tensor; nothing in the C module hardcodes a manifold constant.

## Part A — Multi-pool AetherHub sync

### Local worker step

Each pool holds a Poincaré-ball replica. `wubu_aether_sync_run_local` runs H
local Riemannian steps:

1. the pool objective callback emits a Euclidean gradient;
2. `wubu_riem_riemannian_grad` conformally precondition it;
3. `wubu_riem_clip_tangent` bounds the tangent step;
4. `wubu_riem_exp_map` moves on the manifold;
5. `wubu_absorb_clamp` enforces `c * ||x||^2 <= max_bn2`;
6. the pseudo-gradient delta is `log_shared(local)`, with its geodesic norm
   measured by `wubu_absorb_dist`.

Compute-speed heterogeneity scales the number of local steps per round
(`speed_scale / max_speed`) so a slower pool still contributes without blocking
faster pools. Pool weights and staleness are both caller supplied; the outer
step scales each contribution by `weight / (1 + staleness_decay * staleness)`.

### Outer step

`wubu_aether_sync_outer_step`:

1. aggregates active pool pseudo-gradients by effective weight;
2. applies Nesterov momentum (`momentum` in `[0, 1)`);
3. blends in the weighted `wubu_riem_einstein_midpoint` consensus;
4. absorbs the tangent update through `wubu_riem_exp_map` from the shared
   checkpoint (geodesic, never Euclidean averaging);
5. clamps the result inside `max_bn2` and records the maximum boundary ratio;
6. broadcasts the new shared checkpoint back into every online replica
   (DiLoCo/SNOO fast-weight sync) and clears its pseudo-gradient, so the next
   round's delta measures only that round's local trajectory. Without this
   broadcast the tangent delta accumulates drift from all earlier rounds and
   feeds stale directions into the Nesterov velocity buffer
   (`tests/test_aether_sync_broadcast.c` is the strict numeric regression).

A pool that drops mid-round (`wubu_aether_sync_set_pool_online(..., false)`) is
removed from the weight numerator and denominator; the outer step still
advances and `stalled_rounds` stays zero. Resuming calls
`wubu_aether_sync_resume_pool`, which resets the replica to the current shared
checkpoint with zero staleness and zero local step count so it re-enters cleanly.

### Communication budget

`wubu_aether_sync_comms` reports bytes per token:

- synchronous: every local step exchanges a full model in both directions for
  every active pool;
- DiLoCo: one pseudo-gradient push per pool plus one broadcast per round.

With `gate_ae_pools=8` and `gate_ae_inner_steps=100` the default reduction is
177.8× (threshold `>= 10.0×`).

### Plato's Key absorption of donors

`wubu_aether_absorb_donors` wraps the progressive grafting engine from
`wubu_plato_absorb.h`:

- `wubu_absorb_graft_init` anchors the shared checkpoint;
- `wubu_absorb_graft_step` absorbs each donor checkpoint one geodesic step at a
  time with a deterministic replay/forget guard;
- `wubu_absorb_dist` reports mean donor geodesic distance before and after;
- `max_bn2` is recomputed after the absorption.

Checkpoint-level alignment is available through
`wubu_aether_sync_runtime_absorb`, a thin wrapper around
`wubu_absorb_runtime_hook`.

### AetherHub manifest / validation stamp

The sync gate writes a config-only manifest (pool ids, weights, speeds) and a
`validated.stamp` matching the `tools/gpu_full_send/orchestrator.py` contract
(`validated`, `commit`, `validated_at`, `gate`) plus a manifest digest. No
endpoints, credentials, provider keys or personal data are stored. Gate AE
fails when the stamp is missing, malformed, commit-mismatched, or bound to a
different manifest digest.

## Part B — NeMo-Curator-style Omni curation

`scripts/wubu_omni_curator_pipeline.py` is Apache-2.0 semantics compatible and
contains no NVIDIA weights, vendored source or remote calls.

### Stages

1. **Semantic dedup (SemDeDup)**
   - deterministic hashed content embeddings;
   - deterministic k-means (`ceil(sqrt(n))` clusters by default, override via
     `--dedup-n-clusters`);
   - cosine threshold `--dedup-cos-threshold` with representative removal
     inside each cluster;
   - optional CUDA cosine matmul when torch/CUDA is available, canonical CPU
     fallback otherwise.
2. **Quality classifier**
   - fastText-style hashed n-gram features plus dense linguistic features;
   - logistic classifier trained from a seeded synthetic train split;
   - per-document `quality_label` and `quality_score` under a configurable
     `--classifier-threshold`.
3. **Multimodal curation**
   - image `aesthetic_score` (configurable feature weights);
   - video `scene_segments` + `boundaries` using `--scene-sim-threshold`;
   - audio `snr_db` + `speaker_count` using `--speaker-cos-threshold`;
   - empty or non-finite requested metadata fails the gate.
4. **Nemotron-4-style SDG**
   - seeded reasoning, preference and reversal rows;
   - symbolic verification for every row (arithmetic, utility maximum, string
     reversal);
   - duplicate-prompt guard.
5. **D10/D11/D12 sniff scoreboard**
   - loads `scripts/wubu_sniff_tests.py` directly;
   - reuses its item generators and report builders (`sycophancy_report`,
     `meta_linguistic_report`, `summarize_accuracy`);
   - evaluates the same retrieval-style sniffer on the raw corpus and the
     curated corpus, writing before/after values and per-charge deltas.

## Gate AE thresholds

All defaults live in the regression runner `CONFIG_SPEC` (`gate_ae_*`) and can
also be overridden on `make eval-aether-sync`:

| Check | Default |
| --- | --- |
| Sync comms reduction | `>= 10.0×` |
| DiLoCo vs synchronous BPC parity | `<= 0.02` |
| Heterogeneous `4x` speed gap | `<= 0.02` |
| Donor absorption BPC delta | `<= 0.03` |
| `max_bn2` / absorbed `max_bn2` | `<= 0.80` |
| Dropped pool stalled rounds | `0` |
| SemDeDup removed | `>= 15%` |
| SemDeDup recall / FPR | `>= 0.90` / `<= 0.05` |
| Classifier low-q rejected / high-q retained | `>= 80%` / `>= 95%` |
| Multimodal metadata fields | non-empty finite |
| SDG rows / duplicate prompts / invalid verifications | `>= 64` / `0` / `0` |
| Sniff best gain / worst regression | `>= 1.0 pp` / `<= 0.5 pp` |
| Secret leaks | `0` |
| Validation stamp | present and valid |

Any missing or non-finite metric fails the gate. Both the gate evaluator and
`tests/test_omni_curator_pipeline.py` include planted-failing mutations for
each numeric threshold and reject them.

## Sources

Research inputs (live `keenable` lookups on 2026-12-26):

- DiLoCo: Distributed Low-Communication Training — <https://arxiv.org/abs/2311.08105>
- SNOO: Step-K Nesterov Outer Optimizer — <https://arxiv.org/html/2510.15830>
- Cosine-Gated Adam-Decay: staleness-aware outer optimization for Decoupled DiLoCo — <https://arxiv.org/html/2605.09126v1>
- MaxText DiLoCo theory (per-round fast-weight sync) — <https://raw.githubusercontent.com/AI-Hypercomputer/maxtext/493d592/docs/reference/core_concepts/diloco.md>
- Decoupled DiLoCo for Resilient Distributed Pre-training — <https://arxiv.org/html/2604.21428v1>
- HeLoCo: asynchronous low-communication under data and device heterogeneity — <https://arxiv.org/abs/2606.00271>
- Scalable Decentralized Training on Heterogeneous GPU Clusters — <https://arxiv.org/abs/2612.39911>
- Democratizing LLM Training with the Edge — <https://arxiv.org/html/2610.32215v1>
- Distributed MoE Pretraining with DiLoCo — <https://arxiv.org/abs/2612.01273>
- INTELLECT-1 Technical Report — <https://lightbulbpartners.com/research/intellect-1>
- MaxText DiLoCo documentation — <https://maxtext.readthedocs.io/en/maxtext-v0.2.5/tutorials/diloco_pretraining.html>
- NVIDIA NeMo Curator (Apache-2.0) — <https://github.com/NVIDIA-NeMo/Curator>
- NeMo Curator documentation — <https://docs.nvidia.com/nemo/curator/latest/>
- Semantic Deduplication (SemDeDup) — <https://docs.nvidia.com/nemo/curator/latest/curate-text/process-data/deduplication/semdedup>
- SemDeDup paper — <https://arxiv.org/html/2303.09540>
- SemDeDup code — <https://github.com/facebookresearch/SemDeDup>
- Image curation — <https://docs.nvidia.com/nemo/curator/latest/curate-images>
- Video curation — <https://docs.nvidia.com/nemo/curator/latest/curate-video>
- Audio curation — <https://docs.nvidia.com/nemo/curator/latest/curate-audio>
- Classifier-based quality filtering — <https://docs.nvidia.com/nemo/curator/curate-text/process-data/quality-assessment/classifier>
- Distributed data classification — <https://docs.nvidia.com/nemo/curator/curate-text/process-data/quality-assessment/distributed-classifier>
- Nemotron-CC curation recipe — <https://github.com/NVIDIA-NeMo/Nemotron/blob/main/src/nemotron/recipes/data/curation/nemotron-cc>
- Nemotron-CC step 3 quality classification — <https://github.com/NVIDIA-NeMo/Nemotron/blob/main/src/nemotron/recipes/data/curation/nemotron-cc/step_3-quality_classification.py>
- Nemotron-CC blog — <https://developer.nvidia.com/blog/building-nemotron-cc-a-high-quality-trillion-token-dataset-for-llm-pretraining-from-common-crawl-using-nvidia-nemo-curator>
- Nemotron-4 340B Technical Report — <https://arxiv.org/abs/2406.11704>
- Nemotron-4-340B-Instruct model card — <https://huggingface.co/nvidia/Nemotron-4-340B-Instruct>
- Synthetic Data Generation pipeline — <https://docs.nvidia.com/nemo-framework/user-guide/24.09/datacuration/syntheticdata.html>
- Nemotron-4 SDG blog — <https://developer.nvidia.com/blog/leverage-our-latest-open-models-for-synthetic-data-generation-with-nvidia-nemotron-4-340b>
- NeMo Curator product page — <https://developer.nvidia.com/nemo-curator>
- NeMo Curator accuracy blog — <https://developer.nvidia.com/blog/enhancing-generative-ai-model-accuracy-with-nvidia-nemo-curator>
