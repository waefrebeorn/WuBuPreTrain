# Single Merge Train: Gate AL + Phase 9 lanes + Phase 10 research catalog

Work in `/workspace/WuBuPreTrain-merge-train-p9-al` on branch `merge/train-p9-al`, created off current `main` `ef4d58c`.

`main` `ef4d58c` already contains the previous merge train `merge/train-p8-p3` (Gates AN, AP, AO, and Phase 3 Lane 6; 46 strict gates). Do not redo that train.

Union-merge these finished, not-yet-on-main commits sequentially with `git merge --no-ff`:

1. `506e427` — `merge/phase10-gate-al`, which already contains Gate AL `3858e2d` (`feat/anti-larp-gate-al`) plus its README/docs update. Prefer this integration commit over merging `3858e2d` separately. If merging `506e427` drops Gate AL content, merge `3858e2d` as well and keep the union.
2. `97df2b7` — Phase 9 Lane 1 adversarial red-team audit (`audit/phase9-redteam-p7p8`).
3. `e24b6f5` — Phase 9 Lane 2 live CLI wiring of fastpath, paged-KV recall, and wizard distillation (`feat/phase9-l2-live-wiring`).
4. `b4335d9` — Phase 9 Lane 3 GPU launch readiness and pre-flight (`feat/phase9-l3-gpu-readiness`).
5. `3d93c0e` — Phase 10 Lane 0 research catalog of 1500 improvements (`research/wubu-1500-improvements`).

All five branched from `ca71960`, which is an ancestor of `ef4d58c`. Expect conflicts on shared hot files.

Rules:
- Resolve EVERY conflict on shared hot files (`Makefile`, `scripts/wubu_regression_eval.sh`, `scripts/check_all_headers.sh`, `README.md`, `src/wubu_main.c`, `src/wubu_os_main.c`, `docs/`) as a strict UNION. Never drop any existing gate. All 46 gates on `ef4d58c` must remain, plus Gate AL and any new fail-closed checks from the Phase 9 audit.
- Current main gate union to preserve: `A1 A2 B C D F1 F2 D16 E G I J K L H M N0 N O P Q R S T U V W X Y Z AA AB AC AD AE AF AG AH AI AJ AM AN AO AP AQ AR`.
- Update `README.md` and relevant `docs/` accurately with the new gate count, module entries, and honest caveats. Keep D10/D11/D12 explicitly `CONFIRMED_WEAKNESS`. Preserve Phase 9 red-team verdicts (AG/AH/AQ confirmed weaknesses; AF/AI/AJ partial) instead of rewriting them as passes. Note GPU readiness gaps honestly (provider auth unconfigured; no Makefile CUDA/HIP target).
- Treat worker self-reports as claims. Re-run verification yourself.
- Run heavy verification through `/workspace/WuBuPreTrain/scripts/wubu_cpu_gate_lock.sh`:
  - `make clean && make -j4 all && make -j4 fast` (0 warnings under `-Werror`)
  - `./scripts/check_all_headers.sh --json` (100% ok)
  - `/workspace/WuBuPreTrain/scripts/wubu_cpu_gate_lock.sh make -j4 test`
  - `/workspace/WuBuPreTrain/scripts/wubu_cpu_gate_lock.sh make -j4 san` (0 ASan/UBSan/LSan findings)
  - `/workspace/WuBuPreTrain/scripts/wubu_cpu_gate_lock.sh env STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` (100% pass)
- Restore ephemeral Gate S docket diffs (`git checkout -- docs/DEVILS_ADVOCACY_REPORT.md research/devils_advocacy_docket.json` if dirty from regression) and remove untracked test/wubuos binaries before the final commit.
- Verify zero secrets in `git diff main...HEAD`. Commit cleanly on `merge/train-p9-al`. Do NOT push. Do NOT touch `/workspace/WuBuPreTrain` `main`. Do NOT modify the finished feature worktrees.
- Zero version-number coding and zero hardcoded manifold constants.
- Do NOT write directly to the `-o` report path. Return the concise final summary with the commit SHA, exact pass counts, gate list, and honest caveats in your final response.
