# WuBu now

Everyone works on main only. Pull before starting, commit small and often, and pull again before each build. No side branches.

## Rules
- Changes land on main once `make wubu-fast` builds. The regression audit runs afterward and queues fixes.
- Never lower a gate threshold. D10/D11/D12 and NIAH stay CONFIRMED_WEAKNESS until a live gate clears p<0.05.

## Goals
- G1 Real model quality: Live wubu_fast scorecard above chance at p<0.05 and lower per-domain val BPC; clear D10/D11/D12 and NIAH.
- G2 GPU cluster that survives outages: Train concurrently on the owner's Kaggle and Colab accounts at $0, with complete resumable saves, no idle GPU time, and CPU fallback. No China-only providers.
- G3 Efficiency: Only Pareto wins over the baseline at matched tokens, params and seed count. Prefer cheap fixed feature maps and packed tables (wubu_ball_linsep) where they hold accuracy.
- G4 Diversified training: Test Arms 2, 5, 6, 7 and 8 of docs/TRAINING_DIVERSIFICATION_DESIGN.md against matched controls. Absorb training discourse per docs/TRAINING_DISCOURSE_ABSORPTION.md and use the wizard tools for absorption and pretraining.
- G6 All modalities and memory: Text, image, video and audio in and out through one unified embedding space (Plato key, tokens-as-RGB credited to @summerAI_O, audio-as-image), plus WuBuMemory recall, each measured on real data.
- G5 Trustworthy, wired system: Every module is wired into the live path with a failing numeric gate; docs match reality.

## Findings
- Arm1 curriculum and Arm3 self-teacher: negative.
- Arm4 distill-first: the earlier win came from unmatched budgets. At matched tokens and compute, controls scored higher on verifier accuracy with overlapping CIs. Do not cite Arm4 as a win.
- Async one-step delay was 0.1007 BPC worse (23dd4be).
- The remote GPU executor in a050441 supports only ModelScope and Radeon, which the owner cannot use.
- Spin Transformer MP-2S (p=1/2): negative same-seed result from Hermes (ade91e0, docs/MP2S_PILOT.md).
- Arm8 async one-step delay: +0.179 BPC worse than sync, +0.141 with error feedback (swarm l103).
- Epsilon-Loxo-Rel: -0.096 BPC on one tiny seed but about 2x latency, so not a Pareto win (5a3640d).
- Two-node DiLoCo sync on a tiny model: 5.314 BPC vs 5.276 single-node at matched tokens (7d6ec34).
- Huginn medium same-seed follow-up: mixed axes, not adopted (63c662f, docs/HUGINN_MEDIUM_FOLLOWUP.md).
- Peer machine: WuBuHermes also trains, on a Linux Mint laptop with 96 GB RAM and an RTX 5050 (8 GB VRAM, sm_120). Training and GPU changes should work there too and keep checkpoints interchangeable.
- Spin Transformer True LLB interior integrator: negative mixed-axes closure from Hermes (f9a8078).

## Machines
- grokbot: cloud host, 4 CPU cores, 8 GB RAM, no GPU. Runs the Agentastic swarm and a CPU trainer. Launches Kaggle and Colab GPU jobs. Can sleep when idle.
- wubuhermes: Linux Mint (Cinnamon) laptop, 96 GB RAM, NVIDIA RTX 5050 with 8 GB VRAM (Blackwell, sm_120). Runs its own training and research arms. Keep GPU work for it inside 8 GB VRAM; large tables and data can live in RAM.
- Checkpoints are not shared between the two machines yet.

## Live training
- training on 7887c5d; val BPC 1.9021; fineweb 2.2862
- CUDA: round 0 failed

## In progress (Grok Bot swarm)
- Reconcile auto-resolved merge conflicts (editing tests/test_gpu_cluster_providers.py)
- Reconcile auto-resolved merge conflicts (editing README.md, docs/GPU_RESILIENCE_PLAN.md, docs/MERGE_LOG.md, docs/NOW.md, docs/PUBLIC_BENCHMARKS.md)
- Share checkpoints between Grok Bot and Hermes (editing Makefile, tools/gpu_cluster/transport.py)
- Seed the GPU cluster from the live checkpoint (editing include/wubu_model.h, src/wubu_main.c, src/wubu_model.c, tests/test_wubu_gpu_us_executor.py, tools/gpu_cluster/coordinator.py)
- Fix failing gate L (editing README.md, docs/NOW.md, scripts/eval_scorecard.py)
- Fix failing gate F1
- Fix failing gate AL

## Recent results
- swarm_l103_async_config: GOAL G4 | OUTCOME negative | METRIC async_val_bpc_delta_vs_sync +0.1790 (async+EF +0.1408) (worker-reported)
- swarm_l104_linsep_sphere_wire: GOAL G3 | OUTCOME neutral | METRIC ball_linsep_real_router_class_acc 0.729037(current_path) -> 0.430245(scorer_off_by_default) (worker-reported)
- swarm_l107_sync_cluster_fix: GOAL G2 | OUTCOME win | METRIC sync_cluster_checks_failed 12 -> 0 (worker-reported)
- swarm_l109_async_config_fix: GOAL G4 | OUTCOME neutral | METRIC async_bpc_delta +0.1790 -> +0.1790 (worker-reported)
- swarm_l111_cuda_train: GOAL G2 | OUTCOME win | METRIC cuda_ondevice_train_path 0 -> 1 (worker-reported)
- swarm_l112_us_free_gpu_fix: GOAL G2 | OUTCOME neutral | METRIC runtime_provider_consumers 0 -> 1 (worker-reported)
- swarm_l108_seed7_fix: GOAL G4 | OUTCOME win | METRIC seed7_bpc_gain -0.0008304083 -> +0.0020673432 (worker-reported)
- swarm_l113_sync_cluster_wire: GOAL G2 | OUTCOME infra | METRIC wired_concurrent_free_gpu_nodes 0 -> 2 (worker-reported)
- swarm_l110_linsep_sphere_wire_fix: GOAL G3 | OUTCOME neutral | METRIC linsep_router_pareto_win 0 -> 0 (worker-reported)
- swarm_l114_cuda_retest_1: GOAL G2 | OUTCOME infra | METRIC cuda_probe_undefined_symbols 1 -> 0 (worker-reported)
