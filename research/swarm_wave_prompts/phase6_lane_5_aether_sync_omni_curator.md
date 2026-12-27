# Phase 6 Lane 5: Multi-Pool AetherHub Sync (Plato's Key Absorption) + NeMo-Curator-Style Omni Curation for D10/D11/D12 (Gate AE)

Owned files (disjoint): `include/wubu_aether_sync.h` (new), `src/wubu_aether_sync.c` (new), `scripts/wubu_omni_curator_pipeline.py` (new), `tests/test_aether_sync.c` (new), `tests/test_omni_curator_pipeline.py` (new), `docs/AETHER_SYNC_OMNI.md` (new), `scripts/wubu_aether_sync_gate.py` (new), `research/swarm_wave_prompts/phase6_lane_5_aether_sync_omni_curator.md` (this prompt).
Shared hot-file anchors (append-only, unique to this lane): `Makefile` phony target `eval-aether-sync` plus new `SRCS`/`TEST_SUITES` entries for `wubu_aether_sync` and `test_aether_sync` only; `scripts/wubu_regression_eval.sh` Gate `AE` (`gate_AE`, `[AE]="E"`, `GATE_ORDER`/`SCHEDULE_ORDER`/`GATE_DEPS` entry) and `CONFIG_SPEC` keys `gate_ae_*`.

Goal (part A — distributed sync):
1. Add a DiLoCo-style outer synchronization module on top of `include/wubu_plato_absorb.h` (`wubu_absorb_graft_step`, `wubu_absorb_dist`, `wubu_absorb_runtime_hook`, `wubu_absorb_graft_init`) and `include/wubu_riemann_opt.h`. Inner workers run `H` local steps and push a pseudo-gradient delta; the outer step performs Nesterov momentum and **geodesic absorption** into the shared Poincare-ball checkpoint (Plato's Key manifold absorption) rather than Euclidean averaging.
2. Model `n_pools` heterogeneous free pools (e.g. ModelScope AMD, Radeon Cloud, Kaggle dual T4, Colab T4, ModelScope A10) with config-driven per-pool weight/staleness; a pool that drops mid-round must be excluded without stalling the outer step, and a resumed pool must re-enter cleanly.
3. Integrate with the existing AetherHub orchestration surface (`scripts/wubu_gpu_full_send.sh` manifest/validation-stamp contract) via config only — no secrets, no hardcoded endpoints.

Goal (part B — NeMo Curator-style Omni curation):
4. Add `scripts/wubu_omni_curator_pipeline.py` implementing the NeMo Curator wiring (Apache-2.0 semantics, no vendored NVIDIA weights) with stages driven by config:
   - **Semantic dedup (SemDeDup)**: embedding -> cluster -> cosine threshold -> rep removal; GPU accelerated when available, deterministic CPU fallback; all thresholds from config.
   - **Classifier-based quality filtering**: fastText-style + classifier score threshold; emits per-document quality labels.
   - **Multimodal curation**: image aesthetic score, video scene segmentation (segment count + boundaries), audio SNR + speaker diarization count.
   - **Nemotron-4-style SDG**: generate verifiable synthetic rows (reasoning/preference/reversal) with a seeded generator and a duplicate guard.
5. Recompute the D10/D11/D12 sniff scoreboard after curation via `scripts/wubu_sniff_tests.py` and write the before/after numbers into the gate JSON.
6. `scripts/wubu_aether_sync_gate.py` and `tests/test_omni_curator_pipeline.py` must include planted-failing fixtures; the gate exits non-zero on any violated numeric threshold.

Strict numeric failing gates (fail loudly, never warn):
- Sync communication: with `gate_ae_pools` (default `8`) pools and `gate_ae_inner_steps` (default `100`), bytes communicated per token must be `>= gate_ae_min_comms_reduction` (default `10.0`) times lower than per-step synchronous sync, while final held-out BPC stays within `gate_ae_max_bpc_parity` (default `0.02`) of the synchronous control measured in the same run.
- Plato absorption: absorbing `gate_ae_donors` (default `3`) donor checkpoints must keep held-out BPC delta `<= gate_ae_max_merge_bpc_delta` (default `0.03`) and `max_bn2 <= gate_ae_bn2_max` (default `0.80`).
- Heterogeneity: pools with a `4x` compute-speed spread must converge to within `gate_ae_max_bpc_parity` (default `0.02`) of equal-speed pools.
- Drop/join: a pool dropping mid-round must be excluded and the outer step must still advance (`0` stalled rounds).
- SemDeDup must remove `>= gate_ae_min_dedup_removed_pct` (default `15.0`) of a seeded duplicate set with recall `>= 0.90` and false-positive rate `<= 0.05`.
- Classifier filter must reject `>= gate_ae_min_lowq_rejected_pct` (default `80.0`) of injected low-quality rows while retaining `>= gate_ae_min_highq_retained_pct` (default `95.0`) of high-quality rows.
- Multimodal curation must emit non-empty finite numeric metadata for every requested modality (`aesthetic_score`, `scene_segments`, `snr_db`, `speaker_count`); an empty field is FAIL.
- SDG must emit `>= gate_ae_min_sdg_rows` (default `64`) verifiable rows with `0` duplicate prompts and `0` invalid symbolic verifications.
- D10/D11/D12 after curation: at least one charge improves by `>= gate_ae_min_sniff_gain_pp` (default `1.0`) and no charge regresses by more than `gate_ae_max_sniff_regress_pp` (default `0.5`).
- Secret/leak check: `0` API keys or credentials in artifacts; validation stamp present and valid.
- Any missing or non-finite metric in the gate JSON must fail the gate.

Sources / graph-hop (all URLs from live `keenable` calls on 2026-12-26):
- DiLoCo: Distributed Low-Communication Training — https://arxiv.org/abs/2311.08105
- Decoupled DiLoCo for Resilient Distributed Pre-training — https://arxiv.org/html/2604.21428v1
- HeLoCo: asynchronous low-communication under data and device heterogeneity — https://arxiv.org/abs/2606.00271
- Scalable Decentralized Training on Heterogeneous GPU Clusters — https://arxiv.org/abs/2612.39911
- Democratizing LLM Training with the Edge — https://arxiv.org/html/2610.32215v1
- Distributed MoE Pretraining with DiLoCo — https://arxiv.org/abs/2612.01273
- INTELLECT-1 Technical Report — https://lightbulbpartners.com/research/intellect-1
- MaxText DiLoCo documentation — https://maxtext.readthedocs.io/en/maxtext-v0.2.5/tutorials/diloco_pretraining.html
- NVIDIA NeMo Curator (Apache-2.0) — https://github.com/NVIDIA-NeMo/Curator
- NeMo Curator documentation (latest) — https://docs.nvidia.com/nemo/curator/latest/
- Semantic Deduplication (SemDeDup) — https://docs.nvidia.com/nemo/curator/latest/curate-text/process-data/deduplication/semdedup
- SemDeDup paper — https://arxiv.org/html/2303.09540
- SemDeDup code — https://github.com/facebookresearch/SemDeDup
- Image curation (aesthetic, NSFW, CLIP, dedup) — https://docs.nvidia.com/nemo/curator/latest/curate-images
- Video curation (scene detection, clip extraction, motion filtering) — https://docs.nvidia.com/nemo/curator/latest/curate-video
- Audio curation (ASR, quality filtering, diarization) — https://docs.nvidia.com/nemo/curator/latest/curate-audio
- Classifier-based quality filtering — https://docs.nvidia.com/nemo/curator/curate-text/process-data/quality-assessment/classifier
- Distributed data classification — https://docs.nvidia.com/nemo/curator/curate-text/process-data/quality-assessment/distributed-classifier
- Nemotron-CC curation recipe (dedup -> quality -> SDG) — https://github.com/NVIDIA-NeMo/Nemotron/blob/main/src/nemotron/recipes/data/curation/nemotron-cc
- Nemotron-CC step 3 quality classification — https://github.com/NVIDIA-NeMo/Nemotron/blob/main/src/nemotron/recipes/data/curation/nemotron-cc/step_3-quality_classification.py
- Nemotron-CC blog — https://developer.nvidia.com/blog/building-nemotron-cc-a-high-quality-trillion-token-dataset-for-llm-pretraining-from-common-crawl-using-nvidia-nemo-curator
- Nemotron-4 340B Technical Report — https://arxiv.org/abs/2406.11704
- Nemotron-4-340B-Instruct model card — https://huggingface.co/nvidia/Nemotron-4-340B-Instruct
- Synthetic Data Generation pipeline — https://docs.nvidia.com/nemo-framework/user-guide/24.09/datacuration/syntheticdata.html
- Nemotron-4 SDG blog — https://developer.nvidia.com/blog/leverage-our-latest-open-models-for-synthetic-data-generation-with-nvidia-nemotron-4-340b
- NeMo Curator product page — https://developer.nvidia.com/nemo-curator
- NeMo Curator accuracy blog — https://developer.nvidia.com/blog/enhancing-generative-ai-model-accuracy-with-nvidia-nemo-curator

Exit criteria: `make clean && make -j4 all && make -j4 fast` (0 warnings under `-Werror`), `make -j4 test` (100% pass), `make -j4 san` (ASan+UBSan+LSan 100% pass, 0 leaks, 0 UB), and `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` 100% PASS with Gate `AE` green; commit cleanly on branch. Do not implement anything outside the owned files and shared hot-file anchors.
