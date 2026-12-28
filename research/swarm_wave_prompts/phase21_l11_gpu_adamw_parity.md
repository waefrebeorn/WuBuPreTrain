# Phase 21 Lane 11: GPU AdamW constants versus the production optimizer

Work in /workspace/WuBuPreTrain-phase21-l11 on branch feat/phase21-l11-gpu-adamw-parity, starting from feat/phase21-l4-gpu-kernel-parity at 7d89ef3.

Do not build another sandbox wrapper. Do not touch the running merge train or other lane worktrees.

## Goal
Phase 21 Lane 4 recorded a CONFIRMED_WEAKNESS: gpu_model_adamw_step uses beta2=0.999 with no weight decay/Muon, while production uses beta2=0.95 plus decoupled weight decay/Muon. It left the training path unchanged. No nvcc/hipcc is installed here, and no CUDA/HIP device run happened.

Measure first. Locate both optimizer implementations and record the actual constants, weight-decay behavior, and whether the GPU step is compiled out of the host build. Do not invent a device benchmark.

If the mismatch is real and the GPU path is meant to match production, make the GPU optimizer constants and decoupled weight decay follow the same config-driven production values, without hardcoding manifold constants or hyperparameters. Add a host test that fails on the old mismatch. If the difference is intentional, do not force them equal; document why and add a regression that records the difference honestly.

Do not claim a live GPU training step or device launch.

Use Keenable for live research if needed: /home/box/.cargo/bin/keenable search and keenable fetch. Do not fabricate sources.

## Rules
- Never touch main, never push, never run the full scripts/wubu_regression_eval.sh.
- Timeless C11 naming only.
- Keep D10/D11/D12 and long-context NIAH 2/4 = 50%, p = 0.2617 as CONFIRMED_WEAKNESS unless you measure otherwise.
- FAST FEATURE VERIFICATION only: build with -Werror, ./scripts/check_all_headers.sh, and only your new/modified tests plus the targeted gate.
- Update README.md and docs/GPU_KERNEL_PARITY.md or docs/GPU_LAUNCH_READINESS.md with exact before/after findings and honest caveats.
- Remove untracked test binaries before committing. Commit cleanly on this branch only.
