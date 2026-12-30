# Single Merge Train: finished Phase 10 Lane 4 through Phase 13 Lane 1

Work in `/workspace/WuBuPreTrain-merge-train-p10-p13` on branch `merge/train-p10-p13`, created off current `main` `379ea13`.

`main` `379ea13` already contains `merge_train_p9_al` (`0d17afe`) plus the catalog labeling commit. Do not redo that train. Do not touch `/workspace/WuBuPreTrain` main.

Union-merge these finished, not-yet-on-main commits sequentially with `git merge --no-ff`:

1. `3c256af` — Phase 10 Lane 4 red-team closure (`feat/phase10-l4-redteam-closure`)
2. `6e42573` — Phase 11 Lane 2 live verifiable RL frontier (`feat/phase11-l2-rl-frontier`)
3. `0e6e6e9` — Phase 12 Lane 1 Opus frontier eval gauntlet (`feat/phase12-l1-opus55-eval-gauntlet`)
4. `4f2adc0` — Phase 11 Lane 1 Dory mother-seed resume (`feat/phase11-l1-dory-mother-seed`)
5. `e047b85` — Phase 12 Lane 2 wubuos persistent shell session (`feat/phase12-l2-wubuos-shell-session`)
6. `22d60b2` — Phase 11 Lane 3 live 1M-context paged-KV (`feat/phase11-l3-longctx-1m`)
7. `42b15c7` — Phase 12 Lane 3 wubuos filesystem journal (`feat/phase12-l3-wubuos-fs-journal`)
8. `b2ced31` — Phase 12 Lane 5 stepwise least-privilege permissions (`feat/phase12-l5-wubuos-step-permission`)
9. `a2d80cd` — Phase 12 Lane 4 wizard geodesic teacher-logit blend (`feat/phase12-l4-wizard-geodesic-blend`)
10. `834220c` — Phase 13 Lane 1 verified checkpoint resume and provenance replay (`feat/phase13-l1-wubuos-resume-provenance`)

Do NOT merge the still-running lanes phase13_l2 effect outbox or phase13_l3 capability delegation.

Rules:
- Resolve EVERY conflict on shared hot files (`Makefile`, `scripts/wubu_regression_eval.sh`, `scripts/check_all_headers.sh`, `README.md`, `src/wubu_main.c`, `src/wubu_os_main.c`, `docs/`) as a strict UNION. Never drop an existing gate. All 48 gates on `379ea13` must remain, plus any new fail-closed checks from these lanes.
- Wire any library-only CLI hooks that a lane left for the merge train, especially dedicated entries that avoided `src/wubu_os_main.c`.
- Update `README.md` and relevant `docs/` accurately with the new gate count, module entries, and honest caveats. `22d60b2` added `docs/LONGCTX_1M_LIVE.md` but did not change `README.md`; add that README note here. Keep D10/D11/D12 explicitly `CONFIRMED_WEAKNESS` unless a real checkpoint clears the stated bar. Preserve confirmed weaknesses instead of rewriting them as passes. Long-context NIAH on the tiny checkpoint was reported as 2/4 = 50%, p = 0.2617, still `CONFIRMED_WEAKNESS`.
- Treat worker self-reports as claims. Re-run verification yourself.
- Run heavy verification ONCE through `/workspace/WuBuPreTrain/scripts/wubu_cpu_gate_lock.sh`:
  - `make clean && make -j4 all && make -j4 fast` (0 warnings under `-Werror`)
  - `./scripts/check_all_headers.sh --json` (100% ok)
  - `/workspace/WuBuPreTrain/scripts/wubu_cpu_gate_lock.sh make -j4 test`
  - `/workspace/WuBuPreTrain/scripts/wubu_cpu_gate_lock.sh make -j4 san` (0 ASan/UBSan/LSan findings)
  - `/workspace/WuBuPreTrain/scripts/wubu_cpu_gate_lock.sh env STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` (100% pass)
- Restore ephemeral Gate S docket diffs if dirty from regression and remove untracked test/wubuos binaries before the final commit.
- Verify zero secrets in `git diff main...HEAD`. Commit cleanly on `merge/train-p10-p13`. Do NOT push. Do NOT modify the finished feature worktrees.
- Zero version-number coding and zero hardcoded manifold constants.
- Do NOT write directly to the `-o` report path. Return the concise final summary with the commit SHA, exact pass counts, gate list, and honest caveats in your final response.
