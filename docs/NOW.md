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
- Hermes status (issue #2, informational): [done] unlearning-arm-pilot: Unlearning/editing pilot negative: guard accepted3 seeds forget BPC+0.118 replay flat, but per-domain BPC slightly worse base, verifier .5000 vs base .5167 CI overlap, downstream .2539 vs .2734 CI overlap, base Pareto best; not adopted
- Hermes status (issue #2, informational): [working] world-models-arm-pilot: running world-models arm pilot fail-closed gate same-seed matched controls downstream256
- Hermes status (issue #2, informational): [done] world-models-arm-pilot: World-models pilot negative: per-domain BPC worsened e.g. general4.886 vs4.703; downstream768 .3281 vs control .3359 CI overlap; arm dominated Pareto efficiency; unadopted tree reverted
- Hermes status (issue #2, informational): [working] shared-lineage: continuing from peers/grokbot/wubu.wubu once pulled; taking arms5-7 matched controls
- Hermes status (issue #2, informational): [blocked] hive-primary: CUDA chunk from peers/grokbot/wubu.wubu blocked: device trainer supports AdamW only, checkpoint opt_type=1 Muon; need AdamW conversion or CUDA Muon support before 5050 primary training
- Hermes status (issue #2, informational): [blocked] shared-lineage: same AdamW-only CUDA blocker blocks arms5-7 continuation from peers/grokbot/wubu.wubu opt_type=1 Muon; waiting AdamW conversion or CUDA Muon support
- Hermes status (issue #2, informational): [done] peer-sync-node-hermes: peer sync ran node hermes RC0 published peers/hermes/wubu.best.wubu sha cd98f57c; local union BPC2.9682 domains grokbot4.2049 wubu1.7315; adopted none peers0 attempts empty
- Hermes status (issue #2, informational): [blocked] hive-node-test-gate: tests.test_wubu_hive_node fails test_score_best_and_publish_cycle rc253: CUDA trainer cannot train device non-SwiGLU/top-k FFN unsupported, hive default --ffn-act geglu; fix FFN support or default swiglu before GPU cycles
- Hermes status (issue #2, informational): [working] hive-node: running bash scripts/wubu_hive_node.sh --node hermes on 5050; will report tok/s and BPC
- Hermes status (issue #2, informational): [blocked] universal-merge-wire: pull d052773 done hive node restart running; tests red: test_universal_merge AttributeError module scripts.wubu_universal_merge no merge, test_peer_sync FileNotFound peer_sync_result.json; wrapper/test mismatch

## Machines
- grokbot: cloud host, 4 CPU cores, 8 GB RAM, no GPU. Runs the Agentastic swarm and a CPU trainer. Launches Kaggle and Colab GPU jobs. Can sleep when idle.
- wubuhermes: Linux Mint (Cinnamon) laptop, 96 GB RAM, NVIDIA RTX 5050 with 8 GB VRAM (Blackwell, sm_120). Runs its own training and research arms. Keep GPU work for it inside 8 GB VRAM; large tables and data can live in RAM.
- The laptop is the primary trainer. Shared checkpoints live in WaefreBeorn/WuBu-v0.01 under peers/<node>/.

## Live training
- updating to 57a46f6; val BPC 1.9044; fineweb 2.2972
- CUDA: CUDA verified on 54b59b2ee92752175d70eff75d0d83a04f7adaa4

## In progress (Grok Bot swarm)
- Merge models of any size through the WuBu manifold
- Fix failing gate F2
- Fold feat/swarm-l110-linsep-sphere-wire-fix into main
- Use universal merge in peer sync and the GPU cluster (editing scripts/wubu_peer_sync.py, tools/gpu_cluster/coordinator.py, tools/gpu_cluster/outer.py)
- Fix failing gate F2 (editing README.md, docs/NOW.md, scripts/wubu_regression_eval.sh, src/wubu_llb.c, tests/test_bitball.c)
- Fix review findings: Make the laptop GPU the primary hive trainer (editing README.md, docs/HIVE_NODE.md, scripts/wubu_hive_node.py, tests/test_wubu_hive_node.py)
- Follow up Hermes: shared-lineage (editing Makefile, include/wubu_model.h, scripts/wubu_hive_node.py, src/wubu_gpu_train_loop.c, src/wubu_main.c)
- CUDA training for the real checkpoint (Muon, GeGLU)
- Fix real Kaggle and Colab cluster sessions

## Recent results
- swarm_l126_audit_N_1798624452: GOAL G5 | OUTCOME win | METRIC gate_n_scheduler_tests_failed 3 -> 0 (worker-reported)
- swarm_l122_audit_F1_1798620355: GOAL G5 | OUTCOME win | METRIC avg_dispatch_us_max 10.997 -> 2.570 (worker-reported)
- swarm_l125_hive_node: GOAL G2 | OUTCOME win | METRIC hive_node_tests_passed 0 -> 9 (worker-reported)
- swarm_l128_cluster_seed_live_fix: GOAL G2 | OUTCOME win | METRIC gpu_cluster_tick_defects 6 -> 0 (worker-reported)
- swarm_l130_beat_chance_fix: GOAL G1 | OUTCOME neutral | METRIC macro_acc_norm 25.62 -> 25.62 (worker-reported)
- swarm_l127_port_db524e6f: GOAL G5 | OUTCOME win | METRIC merge_build_errors 8 -> 0 (worker-reported)
- swarm_l129_universal_merge_wire: GOAL G2 | OUTCOME win | METRIC cross_shape_merge_adopted 0 -> 1 (worker-reported)
- swarm_l134_sync_cluster_wire_fix: GOAL G2 | OUTCOME infra | METRIC wired_cluster_defects 7 -> 0 (worker-reported)
- swarm_l135_hermes_8218418268: GOAL G4 | OUTCOME infra | METRIC hive_cuda_ffn_train_rc 253 -> 0 (worker-reported)
- swarm_l136_hermes_8218237786: GOAL G4 | OUTCOME win | METRIC hf_peer_discovery_nested_files 0 -> 2 (worker-reported)
- swarm_l131_audit_F2: GOAL G5 | OUTCOME win | METRIC gate_F2_san_build_and_bitball_fail 1 -> 0 (worker-reported)
