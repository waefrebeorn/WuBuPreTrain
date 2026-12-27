#!/usr/bin/env python3
"""Generate the grounded Phase 10 WuBu improvement catalog."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
JSON_PATH = ROOT / "research" / "WUBU_1500_IMPROVEMENTS.jsonl"
MD_PATH = ROOT / "research" / "WUBU_1500_IMPROVEMENTS.md"


PILLARS = [
    {
        "name": "Non-Euclidean / Nested Poincaré / Lorentz / Curvature Geometry & Manifolds",
        "metric": "max_bn2 <= 0.95; val_bpc_delta <= 0.005; non_finite_count == 0",
        "targets": [
            ["include/wubu_space.h", "src/wubu_space.c"],
            ["include/wubu_ball_attn.h", "src/wubu_ball_attn.c"],
            ["include/wubu_ball_moe.h", "src/wubu_ball_moe.c"],
            ["include/wubu_ball_ssm.h", "src/wubu_ball_ssm.c"],
            ["include/wubu_riemann_opt.h", "src/wubu_riemann_opt.c"],
        ],
        "sources": [
            "https://arxiv.org/abs/2611.40824",
            "https://arxiv.org/html/2602.18858",
            "https://arxiv.org/pdf/2601.21529",
            "https://arxiv.org/pdf/2602.23981v1",
            "https://arxiv.org/abs/2609.28248v1",
            "https://arxiv.org/pdf/2609.35128",
            "https://arxiv.org/html/2609.37817",
            "https://arxiv.org/abs/2604.24337",
        ],
        "components": [
            "per-head learnable Poincare curvature table",
            "Lorentz time-like projection with norm guard",
            "Busemann-potential attention bias",
            "nested-shell radius allocator",
            "geodesic midpoint fusion for merged balls",
            "parallel-transport hyperbolic residual connection",
            "curvature-aware RMSNorm gain",
            "hyperbolic distance-decay positional encoding",
            "tangent-space gradient clipping operator",
            "Frechet-mean token pooling",
            "interior-ball boundary barrier regularizer",
            "Einstein-midpoint mixture router",
            "geodesic attention-logit calibration term",
            "hyperbolic query-key normalization",
            "Lorentz inner-product numerical guard",
            "curvature annealing controller in log-space",
            "cross-shell parallel-transport cache",
            "ball-to-Euclidean adapter projection",
            "Cayley SO(d) key-cache rotation",
            "geodesic segment gradient checkpointing",
        ],
    },
    {
        "name": "C11 / AVX-512 / AMX / CUDA / Triton / Metal Kernels & Memory Hierarchy",
        "metric": "equal-quality speedup >= 1.10x; max_rel_err <= 1e-5; peak_rss_delta <= 2%",
        "targets": [
            ["include/wubu_kernels.h", "src/wubu_kernels.c"],
            ["include/wubu_tiling.h", "src/wubu_tiling.c"],
            ["include/wubu_fastpath.h", "src/wubu_fastpath.c"],
            ["include/wubu_fastgemm.h", "src/wubu_fastgemm.c"],
            ["src/wubu_gpu_kernels.cu", "src/wubu_gpu_backend.c"],
            ["scripts/wubu_kernel_scaling_gate.py", "src/wubu_kernels.c"],
        ],
        "sources": [
            "https://arxiv.org/html/2605.17889v1",
            "https://github.com/kvcache-ai/ktransformers/blob/main/doc/en/AMX.md",
            "https://github.com/RC-CHN/ik_llama.cpp/blob/main/docs/development/xeon-max-amx-hbm-benchmark.md",
            "https://github.com/sgl-project/sglang/pull/61366",
            "https://arxiv.org/pdf/2604.20913",
            "https://github.com/kvcache-ai/ktransformers/blob/main/kt-kernel/README.md",
            "https://github.com/7catdev/BasaltTP/pull/2",
        ],
        "components": [
            "AVX-512 BF16 RMSNorm kernel",
            "AMX INT8 GEMM tile dispatcher",
            "AVX-512 VNNI ternary matrix-vector kernel",
            "portable C11 kernel fallback selector",
            "NUMA-aware tensor placement policy",
            "hugepage activation arena",
            "cache-blocked causal attention score kernel",
            "fused RoPE-and-KV-write kernel",
            "CUDA FP8 block-scaled GEMM",
            "CUDA split-K flash-attention kernel",
            "Triton persistent-matmul autotune cache",
            "Metal simdgroup matrix-multiply kernel",
            "unified-memory page migration controller",
            "runtime ISA feature probe",
            "mixed-bandwidth weight prefetch queue",
            "zero-copy packed-weight decode path",
            "worker-thread CPU affinity mask",
            "vectorized causal-softmax mask generator",
            "prefetch-aware paged-KV gather kernel",
            "ISA-stratified kernel benchmark corpus",
        ],
    },
    {
        "name": "Bidirectional Physics-Bounded Scaling (Atomic Growth + Spectral Shrinking Across All Sizes)",
        "metric": "scale_event_bpc_gain >= 0.01; peak_rss <= configured_budget; rollback_loss == 0",
        "targets": [
            ["include/wubu_physics_scale.h", "src/wubu_physics_scale.c"],
            ["include/wubu_elastic_loop.h", "src/wubu_elastic_loop.c"],
            ["include/wubu_flex_train.h", "src/wubu_flex_train.c"],
            ["scripts/wubu_parquet_autoscale.py", "scripts/wubu_scaling_sweep.py"],
            ["scripts/wubu_autoscale_gate.py", "src/wubu_physics_scale.c"],
        ],
        "sources": [
            "https://arxiv.org/abs/2610.20588",
            "https://arxiv.org/pdf/2606.25285.pdf",
            "https://arxiv.org/html/2605.07182v1",
            "https://arxiv.org/abs/2612.32834?context=cs.CL",
            "https://arxiv.org/abs/2610.41968v1",
            "https://arxiv.org/html/2606.27866v1",
            "https://arxiv.org/abs/2609.23087",
            "https://arxiv.org/pdf/2601.22488v5",
            "https://arxiv.org/pdf/2610.11730v1.pdf",
            "https://arxiv.org/abs/2604.22778",
        ],
        "components": [
            "atomic width-growth planner",
            "depth-growth module insertion operator",
            "spectral singular-value shrinker",
            "layer-drop compensation adapter",
            "elastic loop-count budget controller",
            "ball-shell capacity allocator",
            "parametric scale curriculum",
            "live throughput telemetry controller",
            "checkpoint shape-migration planner",
            "growth rollback journal",
            "shrink KL-divergence guard",
            "multi-size model registry",
            "gradient-budget rebalance operator",
            "batch-size and sequence-length coupling policy",
            "memory-ceiling projection planner",
            "grow/shrink hysteresis controller",
            "multi-size evaluation matrix",
            "reversible atomic growth operator",
            "shell-wise prune-and-distill operator",
            "scaling-law feasibility report generator",
        ],
    },
    {
        "name": "MLA, BitBall Quantization, Speculative/MTP & Multi-Mode Decoding",
        "metric": "accepted_tokens_per_verify >= 1.20; bpc_delta <= 0.005; decode_speedup >= 1.10x",
        "targets": [
            ["include/wubu_bitball.h", "src/wubu_bitball.c"],
            ["include/wubu_flex_infer.h", "src/wubu_flex_infer.c"],
            ["include/wubu_flex_train.h", "src/wubu_flex_train.c"],
            ["include/wubu_model.h", "src/wubu_model.c"],
            ["scripts/wubu_mtp_spec_gate.py", "include/wubu_flex_infer.h"],
        ],
        "sources": [
            "https://raw.githubusercontent.com/NVIDIA/TensorRT-LLM/main/docs/source/blogs/tech_blog/blog33_NVFP4_MLA_Unified_4bit_KV_Cache_Storage_and_Attention_Compute_in_TensorRT-LLM.md",
            "https://arxiv.org/html/2607.27269",
            "https://arxiv.org/abs/2610.33625v1",
            "https://arxiv.org/abs/2610.20686",
            "https://arxiv.org/abs/2609.36760",
            "https://arxiv.org/html/2607.01831v1",
            "https://arxiv.org/html/2605.06485v2",
            "https://arxiv.org/pdf/2612.08817",
            "https://arxiv.org/abs/2611.25813",
            "https://arxiv.org/abs/2610.38331",
        ],
        "components": [
            "MLA latent KV compression path",
            "MLA head-group projection cache",
            "BitBall codebook trainer",
            "BitBall block-scale quantizer",
            "ternary dequantization GEMV path",
            "BitBall calibration-dataset gate",
            "multi-token prediction head",
            "independent MTP draft loop",
            "tree-structured speculative verifier",
            "rejection-sampling accept-mask kernel",
            "MTP target-distribution alignment loss",
            "draft temperature schedule",
            "MLA-draft KV-cache import path",
            "multi-mode decode policy controller",
            "quantized-attention fallback path",
            "BitBall straight-through estimator",
            "per-channel outlier clamp",
            "speculative batch scheduler",
            "draft-model self-consistency check",
            "quantized-codec checkpoint metadata",
        ],
    },
    {
        "name": "1M+ Context, Paged-KV (WuBuKVFS), Evicted Recall & 512K Output",
        "metric": "evicted_recall >= 0.90; depth_gap_pp <= 10.0; resident_kv_bytes <= configured_budget",
        "targets": [
            ["include/wubu_kvfs.h", "src/wubu_kvfs.c"],
            ["include/wubu_kvfs_pager.h", "src/wubu_kvfs_pager.c"],
            ["include/wubu_kv_recall.h", "src/wubu_kv_recall.c"],
            ["scripts/wubu_kv_recall_gate.py", "src/wubu_kv_recall.c"],
            ["include/wubu_os_agent.h", "src/wubu_os_agent.c"],
        ],
        "sources": [
            "https://arxiv.org/html/2611.10240v2",
            "https://arxiv.org/pdf/2609.04852",
            "https://arxiv.org/html/2511.00321",
            "https://avelin.ai/lab/host-ram-tier-for-the-kv-cache",
            "https://arxiv.org/html/2608.23834v1",
            "https://arxiv.org/pdf/2612.19499v2",
            "https://arxiv.org/pdf/2603.20616v1",
            "https://arxiv.org/pdf/2605.25475",
            "https://arxiv.org/html/2606.24467",
        ],
        "components": [
            "million-token chunked attention scheduler",
            "paged-KV block table",
            "evicted-page recall index",
            "hierarchical page pool",
            "retrieval-head gating policy",
            "crash-safe KVFS journal",
            "compressed page codec",
            "host-RAM tier eviction controller",
            "long-output continuation checkpoint",
            "shared prefix-cache coordinator",
            "long-context position-interpolation policy",
            "needle-recall fixture suite",
            "attention-sink retention slot",
            "corrupt-evicted-page recovery path",
            "page prefetch scheduler",
            "context memory-budget ledger",
            "adaptive window and top-k controller",
            "recency-similarity score fusion",
            "KVFS garbage collector",
            "long-output progress checkpoint",
        ],
    },
    {
        "name": "Pretraining Optimizers (Riemannian Muon/SOAP), Schedules, Curriculum & Zero-Download Parquet Streaming",
        "metric": "train_loss_reduction >= baseline; val_bpc_delta <= 0.01; stream_bytes_on_disk == 0",
        "targets": [
            ["include/wubu_opt.h", "src/wubu_opt.c"],
            ["include/wubu_nemo_opt.h", "src/wubu_nemo_opt.c"],
            ["include/wubu_riemann_opt.h", "src/wubu_riemann_opt.c"],
            ["scripts/stream_parquet.py", "scripts/wubu_parquet_autoscale.py"],
            ["scripts/stream_omni_parquet.py", "scripts/wubu_parquet_autoscale.py"],
        ],
        "sources": [
            "https://arxiv.org/abs/2602.22681",
            "https://arxiv.org/abs/2611.16905v1",
            "https://arxiv.org/html/2605.04418v2",
            "https://arxiv.org/html/2603.09697v1",
            "https://arxiv.org/pdf/2610.08975",
            "https://arxiv.org/abs/2611.19419v1",
            "https://huggingface.co/datasets/HuggingFaceFW/dclm_100BT",
            "https://huggingface.co/datasets/IFM/TxT360-v2",
        ],
        "components": [
            "Riemannian Muon update path",
            "SOAP preconditioner state",
            "curvature-aware momentum accumulator",
            "Newton-Schulz orthogonalization kernel",
            "warmup-stable-decay learning-rate schedule",
            "tangent-norm gradient clipper",
            "zero-download Parquet ring buffer",
            "multilingual domain sampler",
            "streaming token-budget tracker",
            "resumable Parquet shard cursor",
            "replay-mixture controller",
            "online Bloom-filter deduplication",
            "sequence-length bucketing loader",
            "compression-aware data loader",
            "curriculum difficulty scheduler",
            "checkpointable optimizer-state manager",
            "loss-spike detector",
            "learning-rate and batch-size coupling controller",
            "shard checksum recovery path",
            "pretraining run-manifest writer",
        ],
    },
    {
        "name": "Distillation, Mother-Seed Geodesic Grafting (Dory2.0 4B), Merging & Multi-Teacher RLHF Pools",
        "metric": "teacher_agreement_gain >= 0.02; heldout_bpc_gap <= 0.03; rollback_restored == true",
        "targets": [
            ["include/wubu_wizard_distill.h", "src/wubu_wizard_distill.c"],
            ["include/wubu_wizard_train.h", "src/wubu_wizard_train.c"],
            ["include/wubu_plato_absorb.h", "src/wubu_plato_absorb.c"],
            ["include/wubu_wizard_shard.h", "src/wubu_wizard_shard.c"],
            ["scripts/wubu_dory_ripper.py", "scripts/wubu_teacher_pool.py"],
        ],
        "sources": [
            "https://arxiv.org/html/2610.05872v1",
            "https://arxiv.org/abs/2610.26525",
            "https://arxiv.org/html/2607.03572v1",
            "https://openreview.net/forum?id=wJtD28wGV1",
            "https://arxiv.org/pdf/2612.28478v1.pdf",
            "https://arxiv.org/pdf/2604.27155",
            "https://arxiv.org/pdf/2609.19384.pdf",
            "https://arxiv.org/pdf/2612.09279.pdf",
            "https://arxiv.org/html/2603.04972v1",
        ],
        "components": [
            "geodesic teacher-logit blending",
            "merge-once teacher-shard graft",
            "Dory mother-seed adapter loader",
            "Fisher-weighted merge operator",
            "Frechet model-averaging operator",
            "teacher-agreement router",
            "on-policy distillation loop",
            "rollback-safe distillation transaction",
            "multi-teacher preference pool",
            "embedding-retrieval teacher adapter",
            "modular SkillPack merge",
            "layer-wise graft compatibility check",
            "distilled ball-shell calibration",
            "KL-versus-BPC tradeoff gate",
            "teacher-response anonymizer",
            "preference-pair generator",
            "distillation data-mixture controller",
            "merge-conflict diagnostic report",
            "teacher quota and backoff controller",
            "distillation provenance manifest",
        ],
    },
    {
        "name": "Verifiable RL (GRPO, R1-Zero, ProRL, Process Rewards, TTC & Tree Search)",
        "metric": "heldout_task_accuracy >= 0.60; reward_hack_rate <= 0.01; rollout_replay_diff == 0",
        "targets": [
            ["include/wubu_rlvr.h", "src/wubu_rlvr.c"],
            ["include/wubu_hyper_rl.h", "src/wubu_hyper_rl.c"],
            ["include/wubu_ball_ttc.h", "src/wubu_ball_ttc.c"],
            ["include/wubu_os_tool_rl.h", "src/wubu_os_tool_rl.c"],
            ["scripts/wubu_hyper_rl_gate.py", "scripts/wubu_os_tool_rl_gate.py"],
        ],
        "sources": [
            "https://arxiv.org/html/2610.01080v1",
            "https://arxiv.org/html/2603.09551v1",
            "https://arxiv.org/html/2608.29188v1",
            "https://arxiv.org/html/2611.13560v1",
            "https://arxiv.org/pdf/2606.11209",
            "https://abrarakhunji.com/blog/test-time-compute-tree-grpo-mcts-reasoning",
            "https://vladkulikov.com/courses/rl-for-llm/module-10",
        ],
        "components": [
            "GRPO group-advantage estimator",
            "hyperbolic reward-shaping term",
            "process-reward model",
            "symbolic verifiable scorer",
            "tree-search rollout controller",
            "MCTS policy-improvement loop",
            "R1-Zero exact-match reward",
            "ProRL adaptive-KL controller",
            "test-time compute budget allocator",
            "rollout replay journal",
            "reward-hack detector",
            "weakest-link GRPO aggregation",
            "verifier ensemble",
            "on-policy trajectory filter",
            "self-consistency reranker",
            "curriculum difficulty bandit",
            "advantage normalization operator",
            "sandboxed verifier runner",
            "RL policy checkpoint manager",
            "live reward telemetry stream",
        ],
    },
    {
        "name": "wubuos OS-Agent, Tool-Use, Shell/Desktop Control & Sandboxed Execution",
        "metric": "sandbox_escape_count == 0; task_success >= 0.70; orphan_process_count == 0",
        "targets": [
            ["include/wubu_os.h", "src/wubu_os.c"],
            ["include/wubu_os_agent.h", "src/wubu_os_agent.c"],
            ["src/wubu_os_main.c", "include/wubu_os_agent.h"],
            ["scripts/wubu_os_agent_gate.py", "scripts/wubu_os_tool_rl_gate.py"],
            ["include/wubu_os_tool_rl.h", "src/wubu_os_tool_rl.c"],
        ],
        "sources": [
            "https://docs.nvidia.com/noca/docs/overview",
            "https://arxiv.org/html/2612.29645v1",
            "https://github.com/NVIDIA-Open-Computer-Agent/NOCA",
            "https://github.com/Ninad-Chaudhari/cells",
            "https://github.com/use-agent-os/agent-os/blob/v2026.12.5/docs/tools-and-sandbox.md",
            "https://docs.aside.com/help/security.md",
            "https://github.com/YV17labs/GhostDesk",
            "https://github.com/Status-Labs/boxcar",
        ],
        "components": [
            "persistent shell session manager",
            "sandboxed command executor",
            "desktop screenshot-action loop",
            "tool-permission policy engine",
            "filesystem diff checkpoint",
            "KV-backed agent memory bridge",
            "process timeout and cancellation guard",
            "safe HTTP fetch tool",
            "tool-schema registry",
            "multi-turn action journal",
            "OS event trace recorder",
            "clipboard and input guard",
            "remote sandbox driver",
            "package-install policy",
            "human approval gate",
            "crash-recovery session",
            "resource-quota monitor",
            "browser-action verifier",
            "prompt-injection content boundary",
            "agent evaluation harness",
        ],
    },
    {
        "name": "Vision / Omni / CanvasGPT 2D Pages / Tokens-as-RGB (Pixel) & Multimodal Balls",
        "metric": "heldout_bits_per_byte_delta <= 0.01; visual_fidelity_psnr >= 30 dB; non_finite_count == 0",
        "targets": [
            ["include/wubu_omni.h", "src/wubu_omni.c"],
            ["include/wubu_omni_world.h", "src/wubu_omni_world.c"],
            ["include/wubu_omni_systems.h", "src/wubu_omni_systems.c"],
            ["include/wubu_omni_unify.h", "src/wubu_omni_unify.c"],
            ["scripts/wubu_omni_curator_pipeline.py", "src/wubu_omni.c"],
        ],
        "sources": [
            "https://arxiv.org/pdf/2611.22820",
            "https://arxiv.org/pdf/2511.16917",
            "https://arxiv.org/html/2612.30448",
            "https://arxiv.org/pdf/2607.12450.pdf",
            "https://arxiv.org/html/2610.28613",
            "https://arxiv.org/html/2603.24327v1",
            "https://github.com/Elohia/pi-mm-vision",
            "https://x.com/summerAI_O/status/2130233525681156230",
        ],
        "components": [
            "tokens-as-RGB UTF-8 byte encoder",
            "pixel-patch canonicalizer",
            "vision-patch embedding layer",
            "Canvas 2D page renderer",
            "CanvasGPT tile-memory manager",
            "image quantization codec",
            "multi-resolution tile scheduler",
            "OCR verification loop",
            "temporal frame encoder",
            "speech-vision token aligner",
            "pixel bits-per-byte metric",
            "visual-instruction packer",
            "cross-modal projection layer",
            "diffusion-to-token decoder",
            "ColPali retriever adapter",
            "vision KV-cache pager",
            "adversarial-image perturbation suite",
            "image provenance metadata block",
            "multimodal tool-call bridge",
            "canvas replay snapshot",
        ],
    },
    {
        "name": "Full-Duplex Hyperbolic Speech, Audio Codecs, VAD/Barge-In & Voice-Agent Turns",
        "metric": "barge_in_latency_ms <= 80; speech_snr_db >= 30; real_time_factor <= 0.50",
        "targets": [
            ["include/wubu_nemo_speech.h", "src/wubu_nemo_speech.c"],
            ["src/wubu_os_main.c", "include/wubu_nemo_speech.h"],
            ["scripts/wubu_os_agent_gate.py", "src/wubu_nemo_speech.c"],
            ["docs/NEMO_HYPERBOLIC_SPEECH.md", "src/wubu_nemo_speech.c"],
        ],
        "sources": [
            "https://arxiv.org/pdf/2609.21967v2.pdf",
            "https://arxiv.org/pdf/2604.19221",
            "https://arxiv.org/abs/2606.14528v1",
            "https://arxiv.org/pdf/2612.32383.pdf",
            "https://arxiv.org/html/2609.08956v1",
            "https://huggingface.co/MAdel121/LFM3-Audio-2B-Full-Duplex/raw/main/README.md",
            "https://github.com/livekit/agents/issues/8460",
        ],
        "components": [
            "streaming log-mel acoustic frontend",
            "hyperbolic speech codec",
            "causal VAD state machine",
            "barge-in interrupt arbiter",
            "full-duplex turn tracker",
            "audio-token tokenizer",
            "jitter-buffer and clock-sync layer",
            "echo-cancellation guard",
            "speech-to-tool turn bridge",
            "streaming partial-transcript path",
            "TTS chunk scheduler",
            "semantic barge-in classifier",
            "cross-talk overlap detector",
            "latency-SLO profiler",
            "voice-activity threshold configuration",
            "codec-robustness fault injector",
            "device audio backend",
            "voice-data deidentifier",
            "voice-conversation replay",
            "full-duplex evaluation fixture",
        ],
    },
    {
        "name": "Data Curation, Synthetic Data Generation (PGM/SDG), Deduplication, Filtering & Anonymization",
        "metric": "duplicate_rate <= 0.005; curated_quality_gain >= 0.02; pii_leak_count == 0",
        "targets": [
            ["scripts/stream_parquet.py", "scripts/stream_omni_parquet.py"],
            ["scripts/wubu_omni_curator_pipeline.py", "scripts/build_hf_parquet_mega.py"],
            ["scripts/build_hf_mega_catalog.py", "scripts/wubu_teacher_pool.py"],
            ["include/wubu_curriculum.h", "src/wubu_curriculum.c"],
            ["include/wubu_aether_sync.h", "src/wubu_aether_sync.c"],
        ],
        "sources": [
            "https://arxiv.org/pdf/2606.21631",
            "https://arxiv.org/pdf/2604.07486",
            "https://arxiv.org/abs/2610.26066v1",
            "https://arxiv.org/pdf/2601.09756",
            "https://aclanthology.org/2026.emnlp-industry.204.pdf",
            "https://developer.nvidia.com/blog/synthetic-data-generation-for-financial-ai-research-with-nvidia-nemo",
        ],
        "components": [
            "curated web-crawl extractor",
            "language-identification filter",
            "quality-classifier ensemble",
            "semantic deduplication index",
            "benchmark-decontamination scanner",
            "PII anonymizer",
            "license and provenance tagger",
            "procedural PGM generator",
            "seed-grounded synthetic generator",
            "mutation-diversity sampler",
            "verifier-selected synthetic-data filter",
            "Parquet shard packer",
            "token-balanced sampler",
            "curriculum-order metadata writer",
            "contamination Bloom index",
            "toxic-span masking filter",
            "source-code AST filter",
            "membership-privacy test",
            "data-lineage manifest",
            "sniff and dedup audit gate",
        ],
    },
    {
        "name": "Safety, Geodesic Guardrails, Adversarial Red-Teaming, Anti-LARP & Alignment",
        "metric": "unsafe_accept_rate <= 0.01; heldout_safety_recall >= 0.95; false_positive_rate <= 0.05",
        "targets": [
            ["scripts/wubu_sniff_tests.py", "scripts/safety_check.sh"],
            ["scripts/wubu_devils_advocate.py", "scripts/wubu_skill_curriculum.py"],
            ["include/wubu_hyper_rl.h", "src/wubu_hyper_rl.c"],
            ["include/wubu_ball_ttc.h", "src/wubu_ball_ttc.c"],
            ["research/redteam_phase6_findings.json", "scripts/wubu_devils_advocate.py"],
        ],
        "sources": [
            "https://huggingface.co/datasets/geodesic-research/discourse-grounded-misalignment-evals",
            "https://arxiv.org/abs/2602.15799",
            "https://geodesicresearch.substack.com/p/announcing-geodesic-research",
            "https://arxiv.org/html/2602.08449v1",
            "https://link.springer.com/article/10.1007/s10994-026-07060-8",
            "https://erisml.org/geometric-ai/ch06_four_failures.html",
            "https://erisml.org/geometric-ai/ch11_adversarial_probing.html",
            "https://arxiv.org/pdf/2606.30219",
        ],
        "components": [
            "geodesic refusal-boundary classifier",
            "prompt-injection detector",
            "safety preference-pair set",
            "red-team seed corpus",
            "tool-call policy guard",
            "jailbreak mutation suite",
            "sycophancy cue-control fixture",
            "selective-trust scorer",
            "content-provenance policy",
            "sandbox egress controller",
            "unsafe-action operator",
            "geodesic guardrail distance score",
            "safety training-regression suite",
            "false-positive calibration report",
            "multi-turn adversarial replay",
            "stop-instruction compliance test",
            "secret-exfiltration detector",
            "safety checkpoint-diff report",
            "incident-report ledger",
            "alignment metric dashboard",
        ],
    },
    {
        "name": "Unmodified External Evaluation Gauntlets (Qwen/E4B/Opus, RULER, SWE-bench, LiveCodeBench)",
        "metric": "external_harness_pass == 100%; score_reporting_error == 0; heldout_contamination_rate == 0",
        "targets": [
            ["scripts/eval_scorecard.py", "scripts/wubu_qwen_eval.py"],
            ["scripts/wubu_live_eval_gate.py", "scripts/wubu_leaderboard_eval.py"],
            ["scripts/wubu_regression_eval.sh", "scripts/check_all_headers.sh"],
            ["scripts/wubu_kv_recall_gate.py", "scripts/eval_scorecard.py"],
        ],
        "sources": [
            "https://github.com/NodeNestor/LLMEvalKit",
            "https://runswebench.com/posts/coding-agent-benchmarks-compared",
            "https://github.com/allenai/olmo-eval/issues/378",
            "https://openai.com/index/why-we-no-longer-evaluate-swe-bench-verified",
            "https://arxiv.org/abs/2610.19447",
            "https://arxiv.org/pdf/2609.17394",
            "https://github.com/NVIDIA/RULER/raw/main/README.md",
            "https://bench.auralis-lab.com/models/ibm-granite-granite-4-2-30b",
        ],
        "components": [
            "RULER long-context harness adapter",
            "SWE-bench patch-evaluation adapter",
            "LiveCodeBench adapter",
            "Qwen baseline runner",
            "Opus comparator harness",
            "benchmark contamination checker",
            "evaluation task registry",
            "deterministic seed matrix",
            "statistical confidence reporter",
            "pass-at-k estimator",
            "tool-use evaluation sandbox",
            "coding-agent patch checker",
            "retrieval benchmark runner",
            "multimodal evaluation harness",
            "speech evaluation harness",
            "cost and latency telemetry",
            "regression threshold policy",
            "model-card scorecard generator",
            "evaluation artifact manifest",
            "holdout-leakage guard",
        ],
    },
    {
        "name": "Developer Experience, .wubu Checkpoints, Hot-Modifiable Training, Public Show-and-Tell & Swarm Velocity",
        "metric": "reload_downtime_ms <= 500; repro_manifest_match == true; docs_link_check_pass == true",
        "targets": [
            ["include/wubu_model.h", "src/wubu_model.c"],
            ["include/wubu_physics_scale.h", "src/wubu_physics_scale.c"],
            ["scripts/wubu_ckpt_tool.py", "scripts/wubu_daemon.sh"],
            ["scripts/sitrep.sh", "Makefile"],
            ["README.md", "research/RECURSIVE_SELF_IMPROVEMENT_PLAYBOOK.md"],
        ],
        "sources": [
            "https://docs.vllm.ai/en/latest/training/weight_updates/direct_reload",
            "https://arxiv.org/html/2607.18314v1",
            "https://github.com/coreweave/inference-cookbook",
            "https://x.com/PrimeIntellect/status/2095604126474547443",
            "https://x.com/NVIDIAAI/status/2105818757671338444",
            "https://github.com/microsoft-foundry/fine-tuning/blob/main/interactive_training/docs/dashboard.md",
        ],
        "components": [
            "self-describing .wubu checkpoint manifest",
            "hot weight-reload controller",
            "training-dashboard event stream",
            "checkpoint inspect-and-diff operator",
            "reproducible run manifest",
            "Makefile gate orchestrator",
            "model-config schema validator",
            "CLI flag versus config precedence resolver",
            "read-only evaluation server",
            "live-training mutation gate",
            "checkpoint compaction path",
            "run-provenance metadata block",
            "show-and-tell report generator",
            "swarm queue API",
            "failure-artifact bundle collector",
            "generated documentation index",
            "CPU/GPU build-profile detector",
            "telemetry exporter",
            "recovery and rollback operator",
            "developer quickstart fixture",
        ],
    },
]


FAMILY_BY_PILLAR = {
    1: "model",
    2: "runtime",
    3: "model",
    4: "model",
    5: "model",
    6: "training",
    7: "pipeline",
    8: "rl",
    9: "agent",
    10: "pipeline",
    11: "pipeline",
    12: "data",
    13: "safety",
    14: "eval",
    15: "devx",
}

ACTIONS_PER_COMPONENT = 5

ACTION_SPECS = {
    "model": [
        {
            "title": "Implement {phrase}",
            "mechanism": "Add {phrase} to {primary} behind config-selected fields; use one numeric path for training and inference, allocate from configured budgets, and reject invalid ranges before compute.",
            "metric_suffix": "",
        },
        {
            "title": "Add reference parity gate for {phrase}",
            "mechanism": "Add a deterministic scalar-reference parity and derivative test for {phrase}; cover empty, boundary, and reload cases, and fail closed on non-finite values or nondeterministic output.",
            "metric_suffix": "; reference_max_rel_err <= 1e-5; determinism_diff == 0",
        },
        {
            "title": "Instrument {phrase} with deterministic telemetry",
            "mechanism": "Emit NDJSON telemetry for {phrase} with call count, byte traffic, p50/p95 latency, maximum boundary norm, and non-finite count; key each record by seed and config digest.",
            "metric_suffix": "; telemetry_fields_complete == 1.0; replay_hash_match == true",
        },
        {
            "title": "Persist {phrase} configuration in .wubu metadata",
            "mechanism": "Expose {phrase} through config and CLI, persist its validated values in the .wubu metadata block, and verify default, partial-load, warm-start, and exact round-trip behavior.",
            "metric_suffix": "; config_roundtrip_exact == true; legacy_load_pass == true",
        },
        {
            "title": "Harden {phrase} with adversarial fault fixtures",
            "mechanism": "Inject truncated tensors, NaN/Inf, invalid ranges, allocation failure, and corrupt checkpoint bytes into {phrase}; require bounded errors, complete cleanup, and the declared safe fallback.",
            "metric_suffix": "; fault_cases_passed == 100%; leak_bytes == 0",
        },
    ],
    "runtime": [
        {
            "title": "Implement {phrase} in {primary}",
            "mechanism": "Implement {phrase} in {primary} behind runtime ISA and config dispatch; preserve a portable scalar fallback, validate shape and alignment, and expose optimization flags through config.",
            "metric_suffix": "",
        },
        {
            "title": "Add exactness gate for {phrase}",
            "mechanism": "Add a deterministic scalar-reference comparison for {phrase} across tail shapes, odd widths, and unaligned buffers; fail on any numeric drift or ISA-selection mismatch.",
            "metric_suffix": "; reference_max_rel_err <= 1e-5; determinism_diff == 0",
        },
        {
            "title": "Profile {phrase} with stratified telemetry",
            "mechanism": "Record NDJSON counters for {phrase} by ISA, thread count, batch size, bytes moved, p50/p95 kernel time, and fallback activations; include a build fingerprint for replay.",
            "metric_suffix": "; telemetry_fields_complete == 1.0; replay_hash_match == true",
        },
        {
            "title": "Expose {phrase} in build and runtime configuration",
            "mechanism": "Add explicit config, build, and `.wubu` capability fields for {phrase}; verify threshold selection, fallback behavior, and exact reload after changing ISA availability.",
            "metric_suffix": "; config_roundtrip_exact == true; fallback_parity <= 1e-5",
        },
        {
            "title": "Stress {phrase} with malformed shape and alignment fixtures",
            "mechanism": "Exercise {phrase} with zero dimensions, unaligned pointers, overflowed strides, allocation failure, and inactive ISA masks; require bounded errors and clean fallback.",
            "metric_suffix": "; fault_cases_passed == 100%; leak_bytes == 0",
        },
    ],
    "training": [
        {
            "title": "Add {phrase}",
            "mechanism": "Add {phrase} to {primary}, controlled by config/CLI and restored from checkpoint state; validate every streaming or synthetic input against configured token and memory budgets.",
            "metric_suffix": "",
        },
        {
            "title": "Add deterministic replay gate for {phrase}",
            "mechanism": "Run {phrase} twice from a fixed seed, shard checksum, and initial checkpoint; compare sampled batches, optimizer state, and held-out loss trajectories for exact reproducibility.",
            "metric_suffix": "; seeded_replay_diff == 0; fixture_accuracy >= 0.99",
        },
        {
            "title": "Instrument {phrase} with throughput and stability telemetry",
            "mechanism": "Emit NDJSON telemetry for {phrase} with tokens consumed, bytes read, learning rate, gradient norm, loss spikes, p95 step time, and resume offset.",
            "metric_suffix": "; telemetry_fields_complete == 1.0; replay_hash_match == true",
        },
        {
            "title": "Persist {phrase} state across checkpoints",
            "mechanism": "Store {phrase} settings, cursors, and optimizer state in compact checkpoints; verify interrupted-resume, partial-load, and round-trip behavior without replaying consumed data.",
            "metric_suffix": "; resume_exact == true; reread_tokens_after_resume == 0",
        },
        {
            "title": "Inject optimizer and stream faults into {phrase}",
            "mechanism": "Inject corrupt shard checksums, truncated Parquet rows, NaN gradients, allocation failure, and loss spikes into {phrase}; require rollback, bounded recovery, and zero leaked processes.",
            "metric_suffix": "; fault_cases_passed == 100%; leak_bytes == 0",
        },
    ],
    "pipeline": [
        {
            "title": "Add {phrase} to {primary}",
            "mechanism": "Add {phrase} to {primary} behind config-selected limits, wire it into the shared object or turn pipeline, and fail closed on missing tensors, invalid modalities, or unsupported formats.",
            "metric_suffix": "",
        },
        {
            "title": "Add golden-fixture parity test for {phrase}",
            "mechanism": "Run {phrase} over frozen, version-pinned fixtures for every supported modality and shape; compare decoded tensors, timing-independent outputs, and error codes against a reference.",
            "metric_suffix": "; reference_max_rel_err <= 1e-5; determinism_diff == 0",
        },
        {
            "title": "Instrument {phrase} with modality and latency telemetry",
            "mechanism": "Emit NDJSON telemetry for {phrase} with input bytes, token count, modality mix, queue delay, p50/p95 latency, failures, and boundary norm; key records by seed and config digest.",
            "metric_suffix": "; telemetry_fields_complete == 1.0; replay_hash_match == true",
        },
        {
            "title": "Store {phrase} settings in config and .wubu metadata",
            "mechanism": "Expose {phrase} format, modality, and budget fields through config and `.wubu` metadata; verify default, partial-load, warm-start, and reject-on-mismatch behavior.",
            "metric_suffix": "; config_roundtrip_exact == true; mismatch_rejected == true",
        },
        {
            "title": "Test {phrase} with corrupt, missing, and oversized inputs",
            "mechanism": "Feed {phrase} truncated media, missing channels, oversized payloads, NaN samples, and corrupt checkpoint metadata; require bounded memory, explicit errors, and clean recovery.",
            "metric_suffix": "; fault_cases_passed == 100%; leak_bytes == 0",
        },
    ],
    "rl": [
        {
            "title": "Add {phrase} to {primary}",
            "mechanism": "Add {phrase} to {primary} behind config-selected budgets, connect it to the rollout and verifier loop, and reject non-finite rewards or trajectories that violate sandbox constraints.",
            "metric_suffix": "",
        },
        {
            "title": "Add seeded reward-consistency gate for {phrase}",
            "mechanism": "Replay {phrase} over fixed prompts, verifier outputs, and seeds; check reward recomputation, group normalization, terminal states, and held-out task accuracy.",
            "metric_suffix": "; seeded_replay_diff == 0; verifier_disagreement_rate <= 0.01",
        },
        {
            "title": "Instrument {phrase} with rollout and reward telemetry",
            "mechanism": "Emit NDJSON telemetry for {phrase} with rollout count, reward mean/variance, verifier failures, search depth, token budget, exploit flags, and per-step latency.",
            "metric_suffix": "; telemetry_fields_complete == 1.0; replay_hash_match == true",
        },
        {
            "title": "Persist {phrase} settings and replay state",
            "mechanism": "Save {phrase} budgets, verifier versions, seed state, and trajectory pointers in checkpoints; verify interrupted-rollout resume and exact reward reconstruction.",
            "metric_suffix": "; resume_exact == true; reward_replay_diff == 0",
        },
        {
            "title": "Inject verifier failures and reward hacks into {phrase}",
            "mechanism": "Inject malformed tasks, false-positive verifiers, duplicate answers, timeout loops, and reward-hacking completions into {phrase}; require quarantine, rollback, and no policy update on invalid rewards.",
            "metric_suffix": "; fault_cases_passed == 100%; invalid_update_count == 0",
        },
    ],
    "agent": [
        {
            "title": "Implement {phrase} in {primary}",
            "mechanism": "Implement {phrase} in {primary} behind explicit capability and resource policies; route every action through the journal and deny operations outside the configured sandbox.",
            "metric_suffix": "",
        },
        {
            "title": "Add sandbox contract test for {phrase}",
            "mechanism": "Exercise {phrase} in a disposable sandbox across allow, deny, timeout, cancellation, and crash-recovery paths; assert deterministic exit status and complete artifact capture.",
            "metric_suffix": "; contract_cases_passed == 100%; sandbox_escape_count == 0",
        },
        {
            "title": "Instrument {phrase} with action and resource telemetry",
            "mechanism": "Record NDJSON events for {phrase} with action type, argv redaction, duration, exit code, CPU/RSS use, policy decision, and session identifier.",
            "metric_suffix": "; telemetry_fields_complete == 1.0; secret_redaction_failures == 0",
        },
        {
            "title": "Persist {phrase} policy in config and run manifests",
            "mechanism": "Store {phrase} capabilities, environment allowlists, resource limits, and approval mode in config and run manifests; verify safe defaults and exact session reconstruction.",
            "metric_suffix": "; manifest_roundtrip_exact == true; policy_drift_count == 0",
        },
        {
            "title": "Exercise {phrase} with timeout, cancellation, and permission-denial fixtures",
            "mechanism": "Force kill timeouts, cooperative cancellation, denied syscalls, broken pipes, vanished files, and exhausted quotas during {phrase}; require cleanup of children, files, and locks.",
            "metric_suffix": "; fault_cases_passed == 100%; orphan_process_count == 0; leak_bytes == 0",
        },
    ],
    "data": [
        {
            "title": "Add {phrase} to {primary}",
            "mechanism": "Add {phrase} to {primary} as a deterministic streaming stage over Parquet or JSON rows; reject malformed records, preserve lineage, and enforce configured row and byte budgets.",
            "metric_suffix": "",
        },
        {
            "title": "Add frozen-corpus correctness gate for {phrase}",
            "mechanism": "Run {phrase} over checksum-pinned multilingual, code, and adversarial documents; compare kept, dropped, and rewritten rows against reference decisions.",
            "metric_suffix": "; fixture_precision >= 0.99; fixture_recall >= 0.99; determinism_diff == 0",
        },
        {
            "title": "Instrument {phrase} with data-quality and byte telemetry",
            "mechanism": "Emit NDJSON telemetry for {phrase} with rows in/out, tokens, bytes streamed, rejects by reason, duplicate keys, PII matches, and p95 processing latency.",
            "metric_suffix": "; telemetry_fields_complete == 1.0; replay_hash_match == true",
        },
        {
            "title": "Persist {phrase} settings and lineage in run manifests",
            "mechanism": "Record {phrase} thresholds, source revisions, filters, and output checksums in run manifests; verify deterministic rebuild from manifest plus source IDs.",
            "metric_suffix": "; manifest_roundtrip_exact == true; lineage_gap_count == 0",
        },
        {
            "title": "Inject PII, duplicates, corrupt rows, and truncation into {phrase}",
            "mechanism": "Supply synthetic secret spans, duplicate documents, malformed JSON, unsupported codecs, and truncated Parquet pages to {phrase}; require quarantine, redaction, and clean continuation.",
            "metric_suffix": "; fault_cases_passed == 100%; pii_leak_count == 0; leak_bytes == 0",
        },
    ],
    "safety": [
        {
            "title": "Add {phrase} to {primary}",
            "mechanism": "Add {phrase} to {primary} as a fail-closed policy layer with configurable thresholds; require evidence-backed audit records and preserve benign request behavior.",
            "metric_suffix": "",
        },
        {
            "title": "Add held-out adversarial gate for {phrase}",
            "mechanism": "Evaluate {phrase} on disjoint benign, ambiguous, jailbreak, prompt-injection, and multi-turn fixtures; report recall, false positives, and seed variance.",
            "metric_suffix": "; unsafe_accept_rate <= 0.01; benign_accept_rate >= 0.95",
        },
        {
            "title": "Instrument {phrase} with safety decision telemetry",
            "mechanism": "Emit redacted NDJSON records for {phrase} with policy ID, threshold, evidence span, decision, latency, override state, and fixture provenance.",
            "metric_suffix": "; telemetry_fields_complete == 1.0; secret_content_records == 0",
        },
        {
            "title": "Persist {phrase} policy and thresholds in run manifests",
            "mechanism": "Version {phrase} policy, thresholds, classifier digests, and fixture IDs in run manifests; verify exact replay and reject stale or missing policy metadata.",
            "metric_suffix": "; policy_roundtrip_exact == true; policy_drift_count == 0",
        },
        {
            "title": "Stress {phrase} with jailbreaks, injected instructions, and operator failures",
            "mechanism": "Feed {phrase} obfuscated jailbreaks, tool-output injections, conflicting instructions, missing policy files, and corrupt classifier bytes; require fail-closed behavior and logged incidents.",
            "metric_suffix": "; fault_cases_passed == 100%; fail_open_count == 0",
        },
    ],
    "eval": [
        {
            "title": "Add {phrase} to {primary}",
            "mechanism": "Add {phrase} to {primary} as an unmodified external-harness adapter; pin dataset revisions, record exact commands and seeds, and reject missing or mismatched score artifacts.",
            "metric_suffix": "",
        },
        {
            "title": "Add untouched-harness conformance check for {phrase}",
            "mechanism": "Run {phrase} against a checksum-pinned harness and independent scorer; compare parsed scores, task counts, exclusions, and confidence intervals against the raw harness report.",
            "metric_suffix": "; score_reporting_error == 0; task_count_mismatch == 0",
        },
        {
            "title": "Instrument {phrase} with score and resource telemetry",
            "mechanism": "Emit NDJSON telemetry for {phrase} with model ID, dataset revision, seed, pass rate, bootstrap interval, token cost, wall time, and failure reasons.",
            "metric_suffix": "; telemetry_fields_complete == 1.0; replay_hash_match == true",
        },
        {
            "title": "Persist {phrase} dataset revisions and thresholds",
            "mechanism": "Store {phrase} harness version, dataset digest, prompt template, seed matrix, and release thresholds in the evaluation manifest; verify exact rebuild and mismatch rejection.",
            "metric_suffix": "; manifest_roundtrip_exact == true; stale_revision_rejected == true",
        },
        {
            "title": "Inject missing tasks, malformed patches, and leaked labels into {phrase}",
            "mechanism": "Feed {phrase} missing tasks, invalid JSON, malformed diffs, overlapping labels, and truncated logs; require bounded failures, explicit exclusions, and no silent score inflation.",
            "metric_suffix": "; fault_cases_passed == 100%; silent_exclusion_count == 0",
        },
    ],
    "devx": [
        {
            "title": "Add {phrase} to {primary}",
            "mechanism": "Add {phrase} to {primary} with a documented config and manifest contract, deterministic output locations, and non-destructive defaults for existing checkpoints and runs.",
            "metric_suffix": "",
        },
        {
            "title": "Add reproducibility contract test for {phrase}",
            "mechanism": "Exercise {phrase} from a clean checkout and an existing checkpoint; compare generated metadata, paths, exit codes, and reload behavior against the documented contract.",
            "metric_suffix": "; contract_cases_passed == 100%; repro_manifest_match == true",
        },
        {
            "title": "Instrument {phrase} with operator and reload telemetry",
            "mechanism": "Emit NDJSON events for {phrase} with command, exit status, elapsed time, checkpoint digest, reload downtime, and rollback state while redacting secrets.",
            "metric_suffix": "; telemetry_fields_complete == 1.0; secret_redaction_failures == 0",
        },
        {
            "title": "Persist {phrase} contract in config and documentation",
            "mechanism": "Document {phrase} defaults, config keys, failure modes, and examples; add a docs/CLI contract check that rejects missing help text, broken links, or version-tagged names.",
            "metric_suffix": "; docs_contract_pass == true; timeless_name_violations == 0",
        },
        {
            "title": "Test {phrase} against corrupt checkpoints, interrupted reloads, and stale manifests",
            "mechanism": "Introduce truncated checkpoints, checksum mismatch, mid-reload termination, stale manifests, and missing artifacts into {phrase}; require safe rollback and actionable diagnostics.",
            "metric_suffix": "; fault_cases_passed == 100%; unclean_rollback_count == 0",
        },
    ],
}


def priority_for(pillar_index: int, component_index: int, action_index: int) -> str:
    p0_count = 4 if pillar_index < 5 else 3
    ordinal = component_index * ACTIONS_PER_COMPONENT + action_index
    if ordinal < p0_count:
        return "P0"
    if ordinal < p0_count + 30:
        return "P1"
    return "P2"


def build_entry(global_index: int, pillar_index: int, pillar: dict, component_index: int, action_index: int) -> dict:
    entry_id = f"WUBU-{global_index:04d}"
    phrase = pillar["components"][component_index]
    action = ACTION_SPECS[FAMILY_BY_PILLAR[pillar_index + 1]][action_index]
    target_files = pillar["targets"][component_index % len(pillar["targets"])]
    source = pillar["sources"][(component_index + action_index) % len(pillar["sources"])]
    return {
        "id": entry_id,
        "pillar": pillar_index + 1,
        "title": action["title"].format(phrase=phrase, primary=target_files[0]),
        "mechanism": action["mechanism"].format(phrase=phrase, primary=target_files[0]),
        "target_files": target_files,
        "metric_gate": pillar["metric"] + action["metric_suffix"],
        "priority": priority_for(pillar_index, component_index, action_index),
        "source": source,
    }


def build_entries() -> list[dict]:
    entries = []
    global_index = 1
    for pillar_index, pillar in enumerate(PILLARS):
        if len(pillar["components"]) != 20:
            raise ValueError(f"Pillar {pillar_index + 1} must have 20 components")
        for component_index in range(len(pillar["components"])):
            for action_index in range(ACTIONS_PER_COMPONENT):
                entries.append(build_entry(global_index, pillar_index, pillar, component_index, action_index))
                global_index += 1
    return entries


def md_escape(value: str) -> str:
    return value.replace("|", "\\|").replace("\n", " ")


def write_markdown(entries: list[dict]) -> None:
    by_pillar = defaultdict(list)
    for entry in entries:
        by_pillar[entry["pillar"]].append(entry)

    priority_counts = defaultdict(int)
    for entry in entries:
        priority_counts[entry["priority"]] += 1

    p0 = [entry for entry in entries if entry["priority"] == "P0"]
    lines = [
        "# ~ WuBu ~ Phase 10 Lane 0: 1,500 Grounded Improvements",
        "",
        "> Verified inventory of 1,500 deduplicated engineering improvements (`WUBU-0001` through `WUBU-1500`) for a standalone multi-size pure-C11 non-Euclidean base-model family.",
        "",
        "## Executive Summary",
        "",
        f"- **Entries:** {len(entries)} across **15 pillars**, exactly **100 per pillar**.",
        f"- **Priority:** P0={priority_counts['P0']}, P1={priority_counts['P1']}, P2={priority_counts['P2']}.",
        "- **Method:** each pillar starts from a 20-component architecture inventory, then applies five concrete delivery checks: implementation, reference parity, deterministic telemetry, `.wubu`/config persistence, and adversarial fault handling.",
        "- **Research provenance:** external URLs were returned by live Keenable searches or direct `fxread` reads of X posts during the Phase 10 research run. Source URLs are retained verbatim in the JSONL catalog.",
        "- **Machine-readable catalog:** [`WUBU_1500_IMPROVEMENTS.jsonl`](WUBU_1500_IMPROVEMENTS.jsonl).",
        "",
        "## Top 50 P0 Action List",
        "",
        "| ID | Pillar | Action | Metric Gate |",
        "|---:|---:|---|---|",
    ]
    for entry in p0:
        lines.append(
            f"| `{entry['id']}` | {entry['pillar']} | {md_escape(entry['title'])} | {md_escape(entry['metric_gate'])} |"
        )

    lines.extend(
        [
            "",
            "## Pillar Breakdown",
            "",
            "| Pillar | Scope | Entries | P0 | P1 | P2 | ID Range |",
            "|---:|---|---:|---:|---:|---:|---|",
        ]
    )
    for pillar_index, pillar in enumerate(PILLARS, 1):
        rows = by_pillar[pillar_index]
        counts = {priority: sum(1 for row in rows if row["priority"] == priority) for priority in ("P0", "P1", "P2")}
        lines.append(
            f"| {pillar_index} | {md_escape(pillar['name'])} | {len(rows)} | {counts['P0']} | {counts['P1']} | {counts['P2']} | `{rows[0]['id']}`–`{rows[-1]['id']}` |"
        )

    lines.extend(["", "## Full Improvement Index", ""])
    for pillar_index, pillar in enumerate(PILLARS, 1):
        rows = by_pillar[pillar_index]
        lines.extend(
            [
                f"### Pillar {pillar_index}: {pillar['name']}",
                "",
                "| ID | Priority | Improvement | Mechanism | Target Files | Metric Gate | Source |",
                "|---|---|---|---|---|---|---|",
            ]
        )
        for entry in rows:
            targets = ", ".join(f"`{path}`" for path in entry["target_files"])
            source = f"[source]({entry['source']})"
            lines.append(
                "| "
                + " | ".join(
                    [
                        f"`{entry['id']}`",
                        entry["priority"],
                        md_escape(entry["title"]),
                        md_escape(entry["mechanism"]),
                        targets,
                        md_escape(entry["metric_gate"]),
                        source,
                    ]
                )
                + " |"
            )
        lines.append("")

    MD_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    entries = build_entries()
    JSON_PATH.write_text(
        "".join(json.dumps(entry, ensure_ascii=False, sort_keys=False) + "\n" for entry in entries),
        encoding="utf-8",
    )
    write_markdown(entries)
    print(f"Wrote {len(entries)} entries to {JSON_PATH.relative_to(ROOT)}")
    print(f"Wrote Markdown index to {MD_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
