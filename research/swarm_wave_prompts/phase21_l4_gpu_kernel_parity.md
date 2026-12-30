# Phase 21 Lane 4: GPU device kernel host-parity contract

Work in /workspace/WuBuPreTrain-phase21-l4 on branch feat/phase21-l4-gpu-kernel-parity, starting from finished commit 1e70f50 on feat/phase20-l2-gpu-dory-readiness.

## Goal
Make the CUDA/HIP device math testable on a host with no nvcc/hipcc. Today src/wubu_gpu_kernels.cu and src/wubu_gpu_kernels.hip have never been compiled on this host, and tests/test_wubu_gpu_backend.c only parity-checks the CPU backend against an independent CPU reference. Extract the pure device math (mobius_add, expmap0/logmap0 and their backward passes, poincare_dist, rmsnorm and backward, gemm) into a host-compilable shared header used by both the .cu and .hip sources, then add a host parity gate that compares that device math against the CPU reference in src/wubu_gpu_backend.c.

Measure first: show that the .cu/.hip files are not compiled or exercised by any host test, and record the existing CPU parity numbers. State honestly that no CUDA/HIP device run happened on this host.

Prefer a shared header (for example src/wubu_gpu_kernel_math.h), a host test (tests/test_wubu_gpu_kernel_parity.c or an extension of the existing GPU backend parity harness), a gate script (scripts/wubu_gpu_kernel_parity_gate.py), and docs/GPU_KERNEL_PARITY.md. Keep the launcher glue out of the host build; if a full host compile of the launch functions is blocked by CUDA syntax, document that blocker and scope the parity test to the shared device-math header. Do not claim a device launch occurred. Parity gates: max_abs < 1e-6 and SNR >= 60 dB, matching tests/test_wubu_gpu_backend.c.

Also measure whether wubu_gpu_model_train_step's AdamW constants match the production training optimizer; if they differ, record it as a CONFIRMED_WEAKNESS (do not silently change the training path in this lane).

Before designing, check the primary sources with /home/box/.cargo/bin/keenable search and keenable fetch:
- CUDA C++ Programming Guide (reference semantics), only if a primary page turns up in live search.
Do not fabricate sources.

## Rules
- Never touch main, never push, never run full scripts/wubu_regression_eval.sh.
- Do not touch the running merge train or the running lanes phase20_l20, phase20_l21, phase20_l24.
- Do not edit any phase20 worktree.
- Timeless C11 naming only. No hardcoded manifold constants; every curvature, clamp epsilon, dimension, transpose flag, tile and block size stays a runtime parameter.
- Keep D10/D11/D12 and long-context NIAH 2/4 = 50%, p = 0.2617 as CONFIRMED_WEAKNESS.
- FAST FEATURE VERIFICATION only: build with -Werror, ./scripts/check_all_headers.sh, and only your new/modified GPU parity tests plus the targeted gate. Never full regression.
- Update README.md and docs/GPU_KERNEL_PARITY.md (and docs/GPU_LAUNCH_READINESS.md if useful) with exact before/after numbers and honest caveats.
- Remove untracked test binaries before committing. Commit cleanly on this branch only.
