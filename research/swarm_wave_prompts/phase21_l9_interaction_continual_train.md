# Phase 21 Lane 9: interaction-time continual training with full safeguards, verified-win gating, and dynamic scaling

Work in /workspace/WuBuPreTrain-phase21-l9 on branch feat/phase21-l9-interaction-continual-train, starting from current main.

## Goal
Implement and wire a real, pure-C11 interaction-time continual-training loop so ~ WuBu ~ can train on every interaction safely, scale dynamically with need (live atomic grow + shrink via `src/wubu_physics_scale.c`), and commit an update ONLY when all safeguards pass and a verified win is measured.

## Required design (pure C11, timeless names, no version numbers)
1. **Measure first.** Inspect existing live RL (`src/wubu_live_rl.c`), OS tool RL (`src/wubu_os_tool_rl.c`), bidirectional physics scaling (`src/wubu_physics_scale.c`), and wizard trace/distill paths. Record what exists today and confirm there is no end-to-end per-interaction shadow-update + rollback + dynamic-scale gate wired into the runtime.
2. **Core module (`include/wubu_continual_train.h`, `src/wubu_continual_train.c`):**
   - Config-driven (zero hardcoded manifold constants or hyperparameters).
   - **Admission & safety gate (fail closed):** reject any interaction carrying tainted/untrusted external instructions, secret prefixes (`ghp_`, `hf_`, `nvapi-`, `sk-`, `xai-`, `AIza`), malformed/empty payloads, or unverified reward signals before touching weights.
   - **Transactional shadow update + KL/ball safeguards:** snapshot live weights/state, apply a bounded online step on a shadow copy with KL-anchor regularization and Riemannian interior ball-closure check (`max_bn2 < cfg.max_bn2_ceiling`, default `< 0.80`) plus finite-value checks.
   - **Verified-win gate + exact rollback:** evaluate a held-out canary set and target interaction metric before and after the shadow step. Commit the shadow weights to live ONLY when target quality improves AND canary BPC does not regress (within strict configured tolerance `<= 0.0` regression) AND `max_bn2` / KL limits hold. On any failure or non-win, roll back atomically so live weights and state hash are bit-for-bit identical to before the turn.
   - **Dynamic scaling with need:** invoke `wubu_physics_scale` bidirectional grow/shrink triggers based on measured curvature pressure, effective-rank saturation, or low-pressure relaxation, subject to the exact same shadow-verify-or-rollback contract so scaling never loses ability.
3. **Runtime wiring:**
   - Wire into `wubu_main.c` / `wubuos` (`--continual-train` or equivalent CLI/runtime hook) so the module is genuinely exercised by the binary and passes `scripts/wubu_wiring_audit.py` and `scripts/wubu_plumber_check.py` without demo-only stubs.
4. **Adversarial tests & gate (`tests/test_continual_train.c`, `scripts/wubu_continual_train_gate.py`, Makefile `eval-continual-train`):**
   - Prove poisoned/secret-bearing/tainted interactions are rejected (`poison_accept == 0`).
   - Prove a deliberately regressing update is rolled back bit-for-bit (`rollback_exact == 1`, zero weight drift).
   - Prove a clean helpful interaction produces a measured held-out win on real `WuBuModel` forward/backward across at least 3 seeds; if any seed fails to win, record it honestly as `CONFIRMED_WEAKNESS` rather than cherry-picking or weakening the gate.
   - Prove live grow and shrink triggers fire under pressure/relaxation while preserving `max_bn2 < 0.80` and zero canary regression.
   - Include planted-failure self-tests in `scripts/wubu_continual_train_gate.py`.
5. **Docs & verification:**
   - Update `README.md` and add `docs/CONTINUAL_INTERACTION_TRAINING.md` with exact measurements, multi-seed tables, and honest caveats. Keep D10/D11/D12 and NIAH 2/4 = 50%, p = 0.2617 marked `CONFIRMED_WEAKNESS`.
   - Fast verification only (do NOT run the full strict regression suite): `make -j4 all && make -j4 fast` (`-Werror`), `./scripts/check_all_headers.sh`, `./test_continual_train`, `./test_continual_train_san` (ASan+UBSan+LSan), `make eval-continual-train`, `python3 scripts/wubu_wiring_audit.py`.
   - Clean untracked build binaries before committing. Do not push. Do not commit secrets.
