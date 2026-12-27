# Phase 8 Lane 1: NeMo SLERM — Riemannian Muon/SOAP Optimizer, Automodel Shell Sharding & Run Harness (Gate AM)

Owned files (disjoint): `include/wubu_nemo_opt.h` (new), `src/wubu_nemo_opt.c` (new), `tests/test_nemo_opt.c` (new), `docs/NEMO_RIEMANN_OPT.md` (new), `research/swarm_wave_prompts/phase8_lane_1_nemo_riemann_opt_automodel.md` (this prompt).
Shared hot-file anchors (append-only, unique to this lane): `Makefile` (`test_nemo_opt`, `test_nemo_opt_san`, link `src/wubu_nemo_opt.c` into `wubu` and `wubu_fast`); `src/wubu_main.c` CLI flag `--nemo-opt` / `--opt-mode riemann-muon` wired into the real training step; `scripts/wubu_regression_eval.sh` Gate `AM` (`gate_AM`, `[AM]="E"`, `GATE_ORDER`/`SCHEDULE_ORDER`/`GATE_DEPS` entry) and `CONFIG_SPEC` keys `gate_am_*`; `scripts/check_all_headers.sh`.

Goal (SLERM NVIDIA-NeMo `Emerging-Optimizers` + `Automodel` + `Nemotron` + `Run` + `FW-CI-templates` into pure C11 non-Euclidean `~ WuBu ~`):
1. Implement **Riemannian Muon / Newton-Schulz tangent-space orthogonalization** on nested Poincaré balls `B_{c_i}^{d_i}` in pure C11 (`src/wubu_nemo_opt.c`): project gradients to tangent space at `x`, apply Nesterov momentum with parallel transport along geodesics, run configurable-iteration Newton-Schulz polar orthogonalization (`||U^T U - I||_F` bounded), apply conformal `WuBuHoloGrad` + `wubu_hclip_tangent`, and retract via exact `exp_x` with provable interior ball closure `max_bn2 < 0.85`.
2. Implement **Automodel atomic shell-sharding & Run manifest** structs: deterministic config/seed/step manifest emission (JSON) and warm-start-compatible optimizer state serialization in `.wubu` named-tensor format.
3. **Wire into real `wubu_fast` training (`src/wubu_main.c`)**: `--opt-mode riemann-muon` must execute inside the real `wubu_fast` training loop (not only in unit tests) and pass a compute-matched head-to-head training check against standard Adam/Euclidean baseline on real corpus bytes.
4. **Anti-LARP verification in `tests/test_nemo_opt.c`**:
   - Finite-difference check on Riemannian transport/retraction steps (`rel_err < 1e-6`).
   - Orthogonalization accuracy (`||U^T U - I||_F < 1e-3` after Newton-Schulz iterations).
   - Compute-matched Euclidean vs WuBu Riemannian-Muon loss/BPC comparison showing real convergence (`final_bpc < init_bpc` and non-degenerate interior closure `max_bn2 < 0.85`).
   - Planted-failing fixture test (e.g., corrupted retraction escaping the ball or NaN gradient must be rejected loudly).
   - All hyperparameters configurable (zero hardcoded `#define` manifold constants); zero version numbers in names.
5. Update `docs/NEMO_RIEMANN_OPT.md` with exact measured numbers and honest caveats.

Exit criteria: `make clean && make -j4 all && make -j4 fast` (0 warnings under `-Werror`), `make -j4 test` (100% pass), `make -j4 san` (ASan+UBSan 100% clean), `scripts/check_all_headers.sh --json` (pass), and `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` 100% PASS with Gate `AM` green; commit cleanly on branch (do NOT push).
