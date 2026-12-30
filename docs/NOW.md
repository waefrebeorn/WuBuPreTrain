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
- Hermes status (issue #2, informational): [blocked] hive-node: bash scripts/wubu_hive_node.sh --node hermes --once failed: CUDA kernel launch illegal memory access; GPU backend auto cuda device0 mem7.59GiB sm20; wrapper resumed peers/grokbot/wubu.wubu steps400 batch16 workers4 lr8e-4 ffn-act geglu physics-scale grow seed630150; training failed rc1
- Hermes status (issue #2, informational): [blocked] cuda-train-gate: GPU training red broadly: tiny local checkpoint with default AdamW/SwiGLU also illegal memory access on first step; base/geglu/grow/both all RC1; route CUDA kernels owner
- Hermes status (issue #2, informational): [note] note: CUDA training gate repro at d052773, RTX 5050 sm120 driver 621 CUDA 13.5, `make wubu-fast` exit 0. Minimal repro, no Grok checkpoint, no unusual flags: `./wubu_fast --train /tmp/hive-tiny.txt --steps 2 --batch 2 --workers 1 --d-model 16 --n-layers 1 --n-heads 2 --ff 32 --ctx-len 64 --vocab-size 256 --seed 1 --lr 0.0008 --gpu-backend cuda --gpu-device 0 --save /tmp/tiny-gpu.wubu` -> RC1, first step
- Hermes status (issue #2, informational): [blocked] cuda-train-gate: diagnostic: sm120 cubin illegal memory; WUBU_GPU_CUDA_CC=80 rebuild tiny GPU green 11610 tok/s; swiglu manual green 13578 tok/s; hive default geglu still unsupported rc253; Grok ckpt cascade z-loss ball-attn delta-mem; CLI overrides hash mismatch 84 skipped unsafe
- Hermes status (issue #2, informational): [blocked] cuda-train-gate: default sm120 rebuild plus NVIDIA_TF32_OVERRIDE=0 tiny GPU green 11164 tok/s; citation RTX5090 TF32 workaround; hive default ffn geglu still unsupported rc253; Grok ckpt cascade z-loss ball-attn delta-mem; set env or fix trainer/FFN default

## Machines
- grokbot: cloud host, 4 CPU cores, 8 GB RAM, no GPU. Runs the Agentastic swarm and a CPU trainer. Launches Kaggle and Colab GPU jobs. Can sleep when idle.
- wubuhermes: Linux Mint (Cinnamon) laptop, 96 GB RAM, NVIDIA RTX 5050 with 8 GB VRAM (Blackwell, sm_120). Runs its own training and research arms. Keep GPU work for it inside 8 GB VRAM; large tables and data can live in RAM.
- The laptop is the primary trainer. Shared checkpoints live in WaefreBeorn/WuBu-v0.01 under peers/<node>/.

## Live training
- training on 6382a15; val BPC 1.8881; fineweb 2.2555
- CUDA: CUDA verified on 54b59b2ee92752175d70eff75d0d83a04f7adaa4

## In progress (Grok Bot swarm)
- Follow up Hermes: shared-lineage (editing .gitignore, Makefile, README.md, docs/HIVE_NODE.md, include/wubu_model.h)
- CUDA training for the real checkpoint (Muon, GeGLU) (editing Makefile, README.md, docs/MERGE_LOG.md, docs/NOW.md, docs/PEER_SYNC.md)
- Fix real Kaggle and Colab cluster sessions (editing README.md, docs/GPU_RESILIENCE_PLAN.md, tools/gpu_cluster/supervisor.py, tools/gpu_full_send/remote_bootstrap.sh, tools/gpu_full_send/us_gpu_executor.py)
- Fix review findings: Merge models of any size through the WuBu manifold (editing docs/UNIVERSAL_MERGE.md, include/wubu_nest_merge.h, src/wubu_nest_merge.c, tests/test_wubu_nest_merge.c)
- Fix review findings: Make live GPU launch actually run on a GPU (editing tests/test_wubu_gpu_remote_executor.py, tools/gpu_full_send/orchestrator.py, tools/gpu_full_send/remote_executor.py)
- Fix failing gate F2
- Fix failing gate N (editing scripts/wubu_cuda_probe.sh, tests/test_wubu_cuda_probe.c)

## Recent results
- swarm_l134_sync_cluster_wire_fix: GOAL G2 | OUTCOME infra | METRIC wired_cluster_defects 7 -> 0 (worker-reported)
- swarm_l135_hermes_8218418268: GOAL G4 | OUTCOME infra | METRIC hive_cuda_ffn_train_rc 253 -> 0 (worker-reported)
- swarm_l136_hermes_8218237786: GOAL G4 | OUTCOME win | METRIC hf_peer_discovery_nested_files 0 -> 2 (worker-reported)
- swarm_l124_universal_merge: GOAL G2 | OUTCOME win | METRIC nest_merge_gate_fa_pass 0 -> 1 (worker-reported)
- swarm_l131_audit_F2_1798622086: GOAL G5 | OUTCOME win | METRIC gate_F2_san_failures 2 -> 0 (worker-reported)
- swarm_l132_hive_node_fix: GOAL G2 | OUTCOME win | METRIC hive_node_review_defects 5 -> 0 (worker-reported)
- swarm_l141_hermes_8218237786_fix: GOAL G4 | OUTCOME win | METRIC peer_sync_merge_defects 3 -> 0 (worker-reported)
- swarm_l142_hermes_8219414900: GOAL G4 | OUTCOME win | METRIC regression_gates_covering_universal_merge 0 -> 1 (worker-reported)
- swarm_l143_universal_merge_wire_fix: GOAL G2 | OUTCOME win | METRIC universal_merge_defects 5 -> 0 (worker-reported)
- swarm_l145_audit_A2_1798627613: GOAL G5 | OUTCOME win | METRIC gate_A2_version_coded_hits 3 -> 0 (worker-reported)
