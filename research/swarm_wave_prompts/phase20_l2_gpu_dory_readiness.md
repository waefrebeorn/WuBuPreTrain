# Phase 20 Lane 2: Live GPU / AetherHub & Dory2.0 4B Mother-Seed Streaming Readiness

You are working in an isolated git worktree on branch `feat/phase20-l2-gpu-dory-readiness` based on `main` (`76f736d`).

## Goal
Harden end-to-end live GPU pretraining, AetherHub free-GPU pool dispatch, and Dory2.0 4B (`nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16`) streaming Plato's Key grafting so the moment code dust settles we can launch real GPU training + mother-seed absorption with zero broken imports, zero missing CLI flags, and verified checkpoint round-tripping back to C11 CPU `wubu_fast`.

## Rules
- Never touch `main`, never push, never run full `scripts/wubu_regression_eval.sh`.
- Never print, echo, or commit any secret token (HF, GitHub, NVIDIA, OpenRouter, AetherHub).
- Inspect `scripts/build_wubu_gpu.sh`, `scripts/wubu_gpu_full_send.sh`, `scripts/wubu_aether_sync_gate.py`, `scripts/wubu_dory_live_graft.py`, `scripts/wubu_dory_ripper.py`, and `/workspace/.venvs/wubu-gpu` (note `import aetherhub` raised ModuleNotFoundError — check where `aetherhub` CLI/package actually lives and document/handle it cleanly).
- Fix any real bugs, broken paths, missing flags, or schema mismatches in the GPU backend, AetherHub sync gate, and Dory live-graft pipeline.
- Verify offline/CPU-side dry-run + contract tests: `make -j4 wubu_fast`, `./scripts/check_all_headers.sh`, `test_wubu_gpu_backend`, `test_aether_sync`, `test_dory_mother_seed`, `test_mother_seed_live` (plus their `_san` builds), and `scripts/wubu_aether_sync_gate.py` / `scripts/wubu_dory_live_graft.py` self-tests.
- Update `README.md` and `docs/GPU_AND_DORY_READINESS.md` with exact verified commands, environment checks, and honest readiness status (do not claim a live GPU run succeeded if none ran).
- Remove untracked test binaries before committing. Commit cleanly to this branch only.
