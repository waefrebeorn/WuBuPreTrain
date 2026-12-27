# Phase 5 Lane 2: Wire wubu_gpu_backend into Live wubu_fast & Verify AetherHub GPU Full-Send
Owned files (disjoint): `src/wubu_gpu_backend.c`, `include/wubu_gpu_backend.h`, `src/wubu_main.c` (`--gpu-backend` / `--gpu-device` CLI hooks only), `tests/test_wubu_gpu_backend.c`, `scripts/wubu_gpu_full_send.sh`, `Makefile` (promote `src/wubu_gpu_backend.c` into `SRCS`).
Goal:
1. Promote `src/wubu_gpu_backend.c` from `TEST_EXTRA_SRCS` into `SRCS` so live `wubu` and `wubu_fast` binaries link the GPU backend directly (CPU-fallback parity on CPU-only hosts, CUDA/ROCm dispatch ready on GPU pools).
2. Wire `--gpu-backend auto|cpu|cuda|rocm` and `--gpu-device <idx>` into `src/wubu_main.c` so `wubu_fast` initializes, reports backend/device capabilities, and executes real forward/backward steps through the backend dispatch path.
3. Verify numerical parity between CPU reference and `wubu_gpu_backend` dispatch (`max_abs_err < 1e-6`, `SNR >= 60 dB`) in `tests/test_wubu_gpu_backend.c`, plus end-to-end live `wubu_fast --gpu-backend cpu` smoke check.
4. Harden `scripts/wubu_gpu_full_send.sh` with a strict `--dry-run` self-check that verifies AetherHub CLI availability (`/workspace/.venvs/wubu-gpu`), target pool manifest (ModelScope AMD 192GB, AMD Radeon Cloud 48GB, Kaggle Dual T4 30GB, ModelScope A10 24GB, Colab T4 15GB), validation-stamp gating, and zero secret leakage.
Strict numeric failing gates (fail loudly, never warn):
- `test_wubu_gpu_backend` and `test_wubu_gpu_backend_san` must pass 100% with parity error `< 1e-6`.
- `wubu_fast --gpu-backend cpu` must run real steps and produce finite, decreasing loss with `max_bn2 < 0.8`.
- `scripts/wubu_gpu_full_send.sh --dry-run` must exit 0 and emit valid JSON status.
Exit criteria: `make clean && make -j4 all && make -j4 fast` (0 warnings under `-Werror`), `make -j4 test`, `make -j4 san`, and `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` 100% PASS; commit cleanly on branch (keep untracked test binaries out of git).
