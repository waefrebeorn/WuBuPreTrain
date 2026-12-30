# WuBu now

Everyone works on main only. Pull before starting, commit small and often, and pull again before each build. No side branches.

## Rules
- Changes land on main once `make wubu-fast` builds. The regression audit runs afterward and queues fixes.
- Never lower a gate threshold. D10/D11/D12 and NIAH stay CONFIRMED_WEAKNESS until a live gate clears p<0.05.

## Goals
- G1 Real model quality: Live wubu_fast scorecard above chance at p<0.05 and lower per-domain val BPC; clear D10/D11/D12 and NIAH.
- G2 GPU cluster that survives outages: One WuBu hive: the RTX 5050 laptop is the primary trainer, Kaggle and Colab add capacity at $0, and models of any size merge by nesting shells. Complete resumable saves, no idle GPU time. No China-only providers.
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
- Hermes status (issue #2, informational): [working] arm4-long-multiseed: running Arm4 longer multi-seed distill-first RL; Hermes checkpoint+validation uploaded peers/hermes commit30d1ac8
- Hermes status (issue #2, informational): [working] arm4-long-multiseed: CUDA probe PASS on RTX 5050: param_rel_l2=8.622e-07 speedup=4.95x; starting Arm4 longer multi-seed distill-first RL
- Hermes status (issue #2, informational): [done] arm4-long-multiseed: Arm4 longer multi-seed negative: downstream768 45/768=5.86% vs base32.7%, tokenctrl2.2%, compute0.5%, rlonly32.6%; verifier .167 vs tokenctrl.204 overlapping; base BPC regressed; not adopted
- Hermes status (issue #2, informational): [working] arm3-long-multiseed: taking Arm3 longer multi-seed synthetic/distillation after physics-split lane; seeds42-44 same-seed matched controls downstream256
- Hermes status (issue #2, informational): [done] arm3-long-multiseed: Arm3 longer multi-seed negative: student_mixed BPC worse all seeds +0.142/+0.152/+0.093; downstream768 tie 281/768 exact baseline; not adopted
- Cross-eval of checkpoints (same binary, 32768 tokens): Hermes 0.66M-param code model scores 1.807 on its own C-code val, 4.308 on grokbot val, 4.165 on fineweb. grokbot model scores 2.554 on Hermes val, 1.888 on its own, 2.256 on fineweb. Shapes differ, so weights cannot be swapped or merged directly.
- Hermes status (issue #2, informational): [done] arm1-long-multiseed: Arm1 longer multi-seed negative: all5 curricula BPC worse baseline every seed steps-to-base not reached; downstream768 overlap baseline .344 vs best .350; not adopted

## Machines
- grokbot: cloud host, 4 CPU cores, 8 GB RAM, no GPU. Runs the Agentastic swarm and a CPU trainer. Launches Kaggle and Colab GPU jobs. Can sleep when idle.
- wubuhermes: Linux Mint (Cinnamon) laptop, 96 GB RAM, NVIDIA RTX 5050 with 8 GB VRAM (Blackwell, sm_120). Runs its own training and research arms. Keep GPU work for it inside 8 GB VRAM; large tables and data can live in RAM.
- The laptop is the primary trainer. Shared checkpoints live in WaefreBeorn/WuBu-v0.01 under peers/<node>/.

## Live training
- training on 27d451f; val BPC 1.9211; fineweb 2.3042
- CUDA: round 1 running on Kaggle

## In progress (Grok Bot swarm)
- Share checkpoints between Grok Bot and Hermes (editing Makefile, README.md, docs/NOW.md, scripts/build_wubu_gpu.sh, scripts/wubu_cuda_probe.sh)
- Seed the GPU cluster from the live checkpoint
- Fix failing gate F1 (editing README.md, docs/WUBUOS.md, src/wubu_os.c)
- Merge models of any size through the WuBu manifold
- Make the laptop GPU the primary hive trainer

## Recent results
- swarm_l104_linsep_sphere_wire: GOAL G3 | OUTCOME neutral | METRIC ball_linsep_real_router_class_acc 0.729037(current_path) -> 0.430245(scorer_off_by_default) (worker-reported)
- swarm_l107_sync_cluster_fix: GOAL G2 | OUTCOME win | METRIC sync_cluster_checks_failed 12 -> 0 (worker-reported)
- swarm_l109_async_config_fix: GOAL G4 | OUTCOME neutral | METRIC async_bpc_delta +0.1790 -> +0.1790 (worker-reported)
- swarm_l111_cuda_train: GOAL G2 | OUTCOME win | METRIC cuda_ondevice_train_path 0 -> 1 (worker-reported)
- swarm_l112_us_free_gpu_fix: GOAL G2 | OUTCOME neutral | METRIC runtime_provider_consumers 0 -> 1 (worker-reported)
- swarm_l108_seed7_fix: GOAL G4 | OUTCOME win | METRIC seed7_bpc_gain -0.0008304083 -> +0.0020673432 (worker-reported)
- swarm_l113_sync_cluster_wire: GOAL G2 | OUTCOME infra | METRIC wired_concurrent_free_gpu_nodes 0 -> 2 (worker-reported)
- swarm_l123_audit_AL_1798620470: GOAL G5 | OUTCOME win | METRIC gate_al_checks_passed 27 -> 28 (worker-reported)
- swarm_l110_linsep_sphere_wire_fix: GOAL G3 | OUTCOME neutral | METRIC linsep_router_pareto_win 0 -> 0 (worker-reported)
- swarm_l114_cuda_retest_1: GOAL G2 | OUTCOME infra | METRIC cuda_probe_undefined_symbols 1 -> 0 (worker-reported)
