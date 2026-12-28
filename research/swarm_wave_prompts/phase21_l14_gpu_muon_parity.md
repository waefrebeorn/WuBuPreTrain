# Phase 21 Lane 14: execute production Muon / Riemannian-Muon in the GPU model step

Work in `/workspace/WuBuPreTrain-phase21-l14` on branch `feat/phase21-l14-gpu-muon-parity`, starting from `feat/phase21-l11-gpu-adamw-parity` at `611c500`.

Do not build another sandbox wrapper. Do not touch the running merge train or other lane worktrees. Do not edit the live sniff chance-alpha gate, D12 curriculum quality, or BLT/BPC hunks — other lanes own those.

## Measured weakness (verified on 611c500, source inspection, no device run)
Phase 21 Lane 11 (`611c500`) left a documented `CONFIRMED_WEAKNESS`: Muon / Riemannian-Muon is not executed by the GPU model step. Re-verified:

- `src/wubu_gpu_backend.c:1231-1257` — `gpu_model_adamw_step()` is the only optimizer call inside `wubu_gpu_model_train_step()` and always calls `wubu_model_adamw_update(m, grad, lr, clip_scale, &cfg, false, false, 1.0, 1.0, false);`. The `muon_active` and `use_riem_muon` flags are hardwired false and `m->cfg.opt_type` is never read.
- `src/wubu_model.c:8368-8370` — the production CPU path (`apply_optimizer_update`) branches on `tcfg->opt_type` (`WUBU_OPT_MUON` runs the Muon block, `WUBU_OPT_RIEMANN_MUON` runs the `wubu_riem_muon_step` block) before calling the same `wubu_model_adamw_update`.
- `src/wubu_main.c:6197` — the `--gpu-backend` path builds `WuBuConfig gpu_cfg = wubu_preset(scale)` and never calls `apply_pretrain_overrides(&gpu_cfg, &pretrain_ov)`, so `--opt muon|riemann-muon` and `--muon-lr / --muon-mom / --muon-ns-steps / --muon-curv` (parsed at `src/wubu_main.c:5220-5240`) are silently discarded on the GPU path.
- `/tmp/wubu_swarm/phase21_l11_gpu_adamw_parity/final_report.md` and `docs/GPU_KERNEL_PARITY.md` §"Remaining caveats" record the same weakness.

## Goal
Make `wubu_gpu_model_train_step` execute the production optimizer selected by the model config (`m->cfg.opt_type`: `adamw`, `muon`, `riemann-muon`), using the same shared update code as the CPU training loop so the two paths cannot drift.

1. Extract the Muon matrix block and the Riemannian-Muon (`wubu_riem_muon_step`) block out of `apply_optimizer_update` into shared helpers declared in `include/wubu_model.h` (follow the Phase 21 Lane 11 pattern for `wubu_model_adamw_update`). `apply_optimizer_update` and the GPU model step both call them.
2. In `src/wubu_gpu_backend.c`, dispatch on `m->cfg.opt_type`: AdamW → the existing shared AdamW update, Muon → shared Muon helper, Riemannian-Muon → shared Riemannian-Muon helper. With `opt_type = adamw` the result must remain byte-identical to `611c500` (Lane 11's `test_wubu_gpu_adamw_parity` must still pass unchanged). Do not hardcode manifold constants or optimizer hyperparameters: read them from the model config / existing config structs.
3. On the `--gpu-backend` path in `src/wubu_main.c`, apply the existing `--opt` / `--muon-*` overrides (`apply_pretrain_overrides`) to the GPU model config so the optimizer mode is actually reachable from the CLI.
4. Add a host regression test `tests/test_wubu_gpu_muon_parity.c` (registered in the Makefile): drive `wubu_gpu_model_train_step` on a tiny model with `opt_type = muon` and `opt_type = riemann-muon`, compare the updated tracked matrix parameters against an independent reference of the production Muon rule (Nesterov momentum + Newton-Schulz orthogonalization with the config's coefficients), and assert the update differs from the AdamW update by more than tolerance, so the old hardwired-AdamW behavior fails the gate.
5. Update `README.md` and `docs/GPU_KERNEL_PARITY.md` with exact before/after numbers, the test output, and the honest caveat that no `nvcc`/`hipcc` device compile or device launch happened here (host CPU-fallback dispatch path only).

This is a host-only parity change; do not claim a GPU kernel launch or a device benchmark.

## Research (Keenable)
Use `/home/box/.cargo/bin/keenable search` and `keenable fetch` for live research; do not fabricate sources. Starting points already checked:

- "Muon is Scalable for LLM Training", https://arxiv.org/html/2502.16982v1 — Nesterov momentum, Newton-Schulz orthogonalization (Eq. 1-2), weight decay and per-parameter update scale.
- "iMuon: Intrinsic Spectral Optimization on Riemannian Matrix Manifolds", https://arxiv.org/pdf/2605.09238 — spectral-norm LMO / polar-factor Muon update.

## Rules
- Never touch main, never push, never run the full `scripts/wubu_regression_eval.sh`.
- Timeless C11 naming only; no version suffixes; no hardcoded manifold constants or hyperparameters.
- Keep D10/D11/D12 and long-context NIAH (2/4 = 50%, p = 0.2617) as `CONFIRMED_WEAKNESS` unless you measure otherwise.
- FAST FEATURE VERIFICATION only:
  - `make -j4 all && make -j4 fast` (0 warnings under `-Werror`)
  - `./scripts/check_all_headers.sh`
  - only your new/modified tests plus the targeted gate: `make -j4 test_wubu_gpu_muon_parity && ./test_wubu_gpu_muon_parity`, and re-run `make -j4 test_wubu_gpu_adamw_parity && ./test_wubu_gpu_adamw_parity` (must stay green)
- Remove untracked test binaries before committing. Commit cleanly on this branch only.
