# Single Merge Train: finished Phase 13 Lane 2 through Phase 16 Lane 2

Work in /workspace/WuBuPreTrain-merge-train-p13-p16 on branch merge/train-p13-p16, created off current main 76f736d.

main 76f736d already contains merge_train_p10_p13. Do not redo that train. Do not touch /workspace/WuBuPreTrain main.

Union-merge these finished, not-yet-on-main commits sequentially with git merge --no-ff:

1. abfd420 — Phase 13 Lane 2 irreversible-effect outbox (feat/phase13-l2-wubuos-effect-outbox)
2. a7bcbb1 — Phase 13 Lane 3 shrinking capability delegation (feat/phase13-l3-wubuos-capability-delegation)
3. f2d07fc — Phase 13 Lane 4 fetched-content lifecycle (feat/phase13-l4-wubuos-fetched-content)
4. cdeef4d — Phase 13 Lane 5 pre-effect hash-chained taint log (feat/phase13-l5-wubuos-taint-log)
5. c17e5f8 — Phase 14 Lane 1 versioned agent memory (feat/phase14-l1-wubuos-versioned-memory)
6. c240081 — Phase 14 Lane 2 reviewed note provenance (feat/phase14-l2-wubuos-note-provenance)
7. 59bcdcc — Phase 14 Lane 3 rooted restricted file view (feat/phase14-l3-wubuos-restricted-view)
8. 6a0c95b — Phase 14 Lane 4 per-task descriptor table (feat/phase14-l4-wubuos-fd-cap)
9. 99673c5 — Phase 14 Lane 5 process-level effect mediation (feat/phase14-l5-wubuos-process-mediation)
10. 8910eb0 — Phase 15 Lane 1 verified schedule restore (feat/phase15-l1-wubuos-schedule-restore)
11. 93e0d86 — Phase 15 Lane 2 trusted host clock (feat/phase15-l2-wubuos-trusted-clock)
12. 7d50955 — Phase 15 Lane 3 task stop bound to real process (feat/phase15-l3-wubuos-task-stop)
13. 87fdbfd — Phase 15 Lane 4 structured error channel (feat/phase15-l4-wubuos-error-channel)
14. c7ef491 — Phase 15 Lane 5 structured-field permission monitor (feat/phase15-l5-wubuos-permission-monitor)
15. 6080916 — Phase 15 Lane 6 signed skill admission (feat/phase15-l6-wubuos-skill-admission)
16. 47ba1b4 — Phase 16 Lane 1 process-boundary egress policy (feat/phase16-l1-wubuos-egress-policy)
17. 2532bc1 — Phase 16 Lane 2 per-task token quota (feat/phase16-l2-wubuos-token-quota)

Do NOT merge still-running lanes: phase16_l3 config integrity, phase16_l4 sender auth, phase16_l5 effect transactions.

Rules:
- Resolve EVERY conflict on shared hot files (Makefile, scripts/wubu_regression_eval.sh, scripts/check_all_headers.sh, README.md, src/wubu_main.c, src/wubu_os_main.c, docs/) as a strict UNION. Never drop an existing gate. All 50 gates on 76f736d must remain, plus any new fail-closed checks from these lanes.
- Wire library-only CLI hooks that a lane left for the merge train, especially dedicated entries that avoided src/wubu_os_main.c. Read each lane doc's merge-train wiring notes.
- Update README.md and relevant docs/ accurately with the new gate count, module entries, and honest caveats. Keep D10/D11/D12 explicitly CONFIRMED_WEAKNESS unless a real checkpoint clears the stated bar. Preserve confirmed weaknesses instead of rewriting them as passes. Long-context NIAH on the tiny checkpoint was 2/4 = 50%, p = 0.2617, still CONFIRMED_WEAKNESS.
- Treat worker self-reports as claims. Re-run verification yourself.
- Run heavy verification ONCE through /workspace/WuBuPreTrain/scripts/wubu_cpu_gate_lock.sh:
  - make clean && make -j4 all && make -j4 fast (0 warnings under -Werror)
  - ./scripts/check_all_headers.sh --json (100% ok)
  - /workspace/WuBuPreTrain/scripts/wubu_cpu_gate_lock.sh make -j4 test
  - /workspace/WuBuPreTrain/scripts/wubu_cpu_gate_lock.sh make -j4 san (0 ASan/UBSan/LSan findings)
  - /workspace/WuBuPreTrain/scripts/wubu_cpu_gate_lock.sh env STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh (100% pass)
- Restore ephemeral Gate S docket diffs if dirty from regression and remove untracked test/wubuos binaries before the final commit.
- Verify zero secrets in git diff main...HEAD. Commit cleanly on merge/train-p13-p16. Do NOT push. Do NOT modify the finished feature worktrees.
- Zero version-number coding and zero hardcoded manifold constants.
- Do NOT write directly to the -o report path. Return the concise final summary with the commit SHA, exact pass counts, gate list, and honest caveats in your final response.
