# Single Merge Train: land finished merge 017374c plus later finished Phase 21 lanes onto main aee0891

Work in /workspace/WuBuPreTrain-merge-train-p21-l17-l31 on branch merge/train-p21-l17-l31, created from main aee0891.

main aee0891 is one documentation correction on top of 0e2bcef: "Correct trap-fix status: phase21_l5 is committed, not still running". The finished merge train merge/train-p21-l2-l18 at 017374c was built from 0e2bcef and does NOT contain aee0891, so 017374c is not fast-forwardable onto main. Start from aee0891. Do not reset main. Do not touch /workspace/WuBuPreTrain main. Do not push. Do not modify finished feature worktrees.

Union-merge these finished commits sequentially with git merge --no-ff. Confirm each tip still matches before merging:

1. 017374c — finished merge train p21 l2-l18 (merge/train-p21-l2-l18). Keep the aee0891 trap-status correction when resolving README.md and docs conflicts.
2. b836636 — Phase 21 Lane 17 loss-adaptive scale (feat/phase21-l17-loss-adaptive-scale)
3. 30e5a70 — Phase 21 Lane 19 BLT compute-matched (feat/phase21-l19-blt-compute-matched)
4. 7adb300 — Phase 21 Lane 20 live write barrier (feat/phase21-l20-live-write-barrier)
5. 7fbd966 — Phase 21 Lane 21 wizard seed losses (feat/phase21-l21-wizard-seed-losses)
6. 825abdf — Phase 21 Lane 22 continual locality canary (feat/phase21-l22-continual-locality-canary)
7. 8c514ab — Phase 21 Lane 23 WuBuOS agent trace export (feat/phase21-l23-wubuos-agent-trace-export)
8. d70b932 — Phase 21 Lane 23 save error and train bridge (feat/phase21-l23-save-train-bridge)
9. 8d2ad92 — Phase 21 Lane 24 wizard retention gate (feat/phase21-l24-wizard-retention-gate)
10. b6575a9 — Phase 21 Lane 25 locality_ok fix (feat/phase21-l25-locality-ok-fix)
11. a4fa188 — Phase 21 Lane 25b BLT matched fail-closed (feat/phase21-l25b-blt-matched-failclosed)
12. aad213e — Phase 21 Lane 26 WuBuOS agent session persist (feat/phase21-l26-wubuos-agent-session-persist)
13. cba4939 — Phase 21 Lane 27 wizard absorb baseline (feat/phase21-l27-wizard-absorb-baseline)
14. 124d970 — Phase 21 Lane 28 wizard distill rollback (feat/phase21-l28-wizard-distill-rollback)
15. e42685e — Phase 21 Lane 29 tool RL oracle leak (feat/phase21-l29-tool-rl-oracle-leak)
16. 236504c — Phase 21 Lane 31 wizard trace outcome filter (feat/phase21-l31-wizard-trace-outcome-filter)

Do NOT merge still-running phase21_l30_wubuos_agent_audit_chain.

Rules:
- Resolve EVERY conflict on shared hot files (Makefile, scripts/wubu_regression_eval.sh, scripts/check_all_headers.sh, README.md, src/wubu_main.c, src/wubu_os_main.c, docs/) as a strict UNION. Never drop an existing gate. Keep Gate R strict: entropy bytes/sec must be strictly greater than raw bytes/sec.
- Keep the aee0891 correction that phase21_l5 is committed, not still running.
- Wire library-only CLI hooks that a lane left for the merge train, when the lane docs say the merge train owns that wiring. Do not claim a hook is live if the CLI still does not call it.
- Honesty: keep the README headline caveat that 659,844 params / 1.9281 BPC / 9,348 tok/s is an unshipped historical owner-run result. Keep Poincare as step/token-matched only; at equal wall clock Euclidean wins. Keep D10/D11/D12 and long-context NIAH CONFIRMED_WEAKNESS unless this merge's own rerun clears the stated bar. Self-teacher seed 7 remains a confirmed loss after l21; do not claim a general self-teacher win. Lane 29 says Gate AI stays PARTIAL after removing oracle features; do not restore an oracle-inflated score.
- Update README.md and relevant docs/ with the new gate count, module entries, and these caveats.
- Treat worker self-reports as claims. Re-run verification yourself.
- Run heavy verification ONCE through /workspace/WuBuPreTrain/scripts/wubu_cpu_gate_lock.sh:
  - make clean && make -j4 all && make -j4 fast (0 warnings under -Werror)
  - ./scripts/check_all_headers.sh --json (100% ok)
  - /workspace/WuBuPreTrain/scripts/wubu_cpu_gate_lock.sh make -j4 test
  - /workspace/WuBuPreTrain/scripts/wubu_cpu_gate_lock.sh make -j4 san (0 ASan/UBSan/LSan findings)
  - /workspace/WuBuPreTrain/scripts/wubu_cpu_gate_lock.sh env STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh (100% pass)
- If a strict gate fails, fix it on this branch before finishing. Do not report a failing regression as a pass.
- Restore ephemeral Gate S docket diffs if dirty from regression and remove untracked test/wubuos binaries before the final commit.
- Verify zero secrets in the diff against aee0891. Commit cleanly on merge/train-p21-l17-l31. Do NOT push.
- Zero version-number coding and zero hardcoded manifold constants.
- Do NOT write directly to the -o report path. Return the concise final summary with the commit SHA, exact pass counts, gate list, whether the result is fast-forwardable onto main aee0891, and honest caveats.
