# ~ WuBu ~ Public Umbrella Forward Roadmap (Phase 9 → Phase 12)

Public-facing engineering & show-and-tell roadmap for `github.com/waefrebeorn/WuBuPreTrain` (pure C11 non-Euclidean nested Poincaré ball AGI), designed for the **1 Merge Train + 4 Parallel Builders** swarm so every step is pre-staged and ready to fire automatically.

## Phase 9 (Active Now)
- **`merge_train_p8_p3`** (Slot 1 — Single Merge Train): Union-merge Gates AN, AP, AO, and Phase 3 L6 (D10–D12) onto `main` (`ca71960` → 46+ strict gates).
- **`anti_larp_gate_al`** (Slot 2): 8-point anti-LARP Devil's Advocacy wave (Gate AL: kill toy/in-sample gates, live GPU step wiring, KV bytes/token + RULER/NIAH coupling, tuned-baseline parity, compute-matched Euclidean vs. Poincaré ablation, unmodified external harness adapter).
- **`phase9_l1_redteam`** (Slot 3): Independent adversarial red-team audit of Gates AF–AR.
- **`phase9_l2_wiring`** (Slot 4): Wire `--fastpath`, `--kv-recall`, `--wizard-distill` into live `wubu_main.c` / `wubu_fast`.
- **`phase9_l3_gpu`** (Slot 5): GPU pretraining & AetherHub launch readiness, Parquet stream hardening, warm-start preflight.

## Phase 10 (Pre-Staged — Full Live Wiring, Bidirectional Physics & Public Show-and-Tell)
- **`phase10_l1_live_wiring_p8`**: Wire Phase 8 modules (`--nemo-gym`, `--nemo-guard`, `--nemo-speech`, `--nemo-curator`, `--teacher-pool`) into live `wubu_fast` and `wubuos` CLI so zero core `SRCS` modules remain library-only.
- **`phase10_l2_physics_bidir_live`**: Wire bidirectional physics-bounded live atomic growth & shrinking (ball nesting, tangent widening, expert addition, loop spin + Fisher/SVD spectral folding) into live `wubu_fast` training with measured BPC/VRAM/FLOP telemetry.
- **`phase10_l5_wubu_model_family`**: Unified `~ WuBu ~` multi-size base-model family scaling seamlessly across edge/CPU → 4B → frontier sizes via bidirectional physics-bounded grow/shrink from one C11 non-Euclidean base with sealed manifests.
- **`phase10_l3_public_showcase`**: Build a 1-command reproducible public show-and-tell suite (`scripts/wubu_public_showcase.sh` + `docs/PUBLIC_BENCHMARKS.md`) so anyone cloning `WuBuPreTrain` can verify live BPC, compute-matched Euclidean vs. Poincaré curves, KV bytes/token + recall, and external benchmark adapters on CPU or GPU.
- **`phase10_l4_redteam_closure`**: Close every `CONFIRMED_WEAKNESS` and `PARTIAL` item from `phase9_l1_redteam` + `anti_larp_gate_al` into permanent fail-closed regression gates.

## Phase 11 (Pre-Staged — Live GPU Scaling, Mother-Seed Grafting & Frontier RL)
- **`phase11_l1_dory_mother_seed`**: Live streaming Plato's Key absorption & geodesic grafting from Dory2.0 4B (`nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16`) + multi-teacher RLHF/embedding pool (`Gate AR`) into live `.wubu` checkpoints.
- **`phase11_l2_rl_frontier`**: Live GRPO / R1-Zero / ProRL-Gym (`Gate AN`) + `wubuos` tool-use RL (`Gate AI`) on verifiable math, code, and OS tasks (stepping past Qwen2.5-0.5B / Qwen3-0.6B → Gemma 4 E4B → frontier reasoning).
- **`phase11_l3_longctx_1m`**: Live 1M-context paged-KV (`Gate AG`) + 512K output + live RULER/NIAH evaluation on real trained checkpoints (flipping D10/D11/D12 from `CONFIRMED_WEAKNESS` to real `p < 0.05` PASS).

## Phase 12 (Pre-Staged — Public Frontier Gauntlet toward Opus 5.5)
- **`phase12_l1_opus55_eval_gauntlet`**: Automated unmodified external benchmark gauntlet (`MMLU-Pro`, `GPQA-Diamond`, `AIME`, `LiveCodeBench`, `SWE-bench Verified`, `RULER 1M`, `wubuos`) with sealed SHA-256 checkpoint manifests, public scorecards, and continuous live training loop.
