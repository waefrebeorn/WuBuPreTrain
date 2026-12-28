# Single Merge Train: finished Phase 20 Lane 8 through Phase 21 Lane 1, on top of merge/train-p16-p20

Work in /workspace/WuBuPreTrain-merge-train-p20-p21 on branch merge/train-p20-p21, created from merge/train-p16-p20 at 2a64e1b.

2a64e1b is the finished Phase 16-20 merge train. It is fast-forwardable onto main ba6c37d, but it has NOT been landed, because its README still calls the Poincare comparison compute-matched and still leads with the unshipped 659,844-parameter, 1.9281 BPC headline. Start from 2a64e1b. Do not start from main. Do not touch /workspace/WuBuPreTrain main. Do not push. Do not modify the finished feature worktrees.

Union-merge these finished commits sequentially with git merge --no-ff. Confirm each branch tip still matches before merging:

1. 741b552 — Phase 20 Lane 8 wizard self-teacher gain (feat/phase20-l8-wizard-self-teacher-gain)
2. 6af3dfe — Phase 20 Lane 10 red-team wizard lanes (feat/phase20-l10-redteam-wizard-lanes)
3. 245e91e — Phase 20 Lane 11 red-team frontier gauntlet (feat/phase20-l11-redteam-frontier-gauntlet)
4. b94e23d — Phase 20 Lane 13 red-team Poincare ablation (feat/phase20-l13-redteam-poincare-ablation)
5. a154e20 — Phase 20 Lane 14 wizard self-teacher fix (feat/phase20-l14-wizard-self-teacher-fix)
6. b7dd60d — Phase 20 Lane 15 frontier gauntlet fixes (feat/phase20-l15-frontier-gauntlet-fixes)
7. 7c0011a — Phase 20 Lane 16 wubuos exec allow (feat/phase20-l16-wubuos-exec-allow)
8. 4761af3 — Phase 20 Lane 17 red-team frontier fixes (feat/phase20-l17-redteam-frontier-fixes)
9. e69bbc7 — Phase 20 Lane 18 red-team self-teacher fix (feat/phase20-l18-redteam-self-teacher-fix)
10. c3bc2c8 — Phase 20 Lane 19 red-team exec allow (feat/phase20-l19-redteam-exec-allow)
11. e3aaec4 — Phase 20 Lane 20 Poincare wall-clock (feat/phase20-l20-poincare-wallclock)
12. 8c7d5b5 — Phase 20 Lane 22 self-teacher seed losses (feat/phase20-l22-self-teacher-seed-losses)
13. f09f694 — Phase 20 Lane 23 shell exec confine (feat/phase20-l23-shell-exec-confine)
14. 0a63690 — Phase 20 Lane 24 whole-repo devil's advocacy audit (feat/phase20-l24-full-repo-devils-advocate)
15. b0aff27 — Phase 21 Lane 1 wubuos seccomp boundary (feat/phase21-l1-wubuos-seccomp-boundary)

Do NOT merge still-running lanes:
- phase20_l21 wubuos proc group
- phase21_l2 wubuos landlock boundary
- phase21_l3 wizard consensus gate
- phase21_l5 lane23 trap failclosed

Rules:
- Resolve EVERY conflict on shared hot files (Makefile, scripts/wubu_regression_eval.sh, scripts/check_all_headers.sh, README.md, src/wubu_main.c, src/wubu_os_main.c, docs/) as a strict UNION. Never drop an existing gate. Keep Gate R strict: entropy bytes/sec must be strictly greater than raw bytes/sec. Do not restore the 5% WUBU_BLT_TPS_REGRESSION_MAX allowance.
- Wire library-only CLI hooks that a lane left for the merge train, including seccomp and exec-allow, when the lane docs say the merge train owns that wiring. Read each lane doc's merge-train wiring notes. Do not claim a hook is live if src/wubu_os_main.c still does not call it.
- Honesty fixes required before this train can be considered ready:
  - README.md must not present the Poincare result as an unqualified compute-matched win. Lane 13 judged the compute-matched and 5/5 seeds claims PARTIAL over-claims. Lane 20 recorded an equal-wall-clock loss: Euclidean 537 steps = 2.9110 BPC vs calibrated Poincare 2.9702, and Euclidean 568 steps = 2.8973 vs default Poincare 2.9871. Keep the step/token-matched numbers only with that wall-clock caveat.
  - The opening README headline 659,844 params / 1.9281 BPC / 9,348 tok/s is an unshipped historical owner-run result. Lane 24 documented that the checkpoint is not in this tree and the audit gates do not reproduce those numbers. Say that in the headline, as Lane 24 did, rather than leading as if it were the current shipped checkpoint.
  - Keep D10/D11/D12 explicitly CONFIRMED_WEAKNESS unless a real checkpoint clears the stated bar. Long-context NIAH stays CONFIRMED_WEAKNESS (2/4 = 50%, p = 0.2617) unless this merge's own rerun measures otherwise.
  - Self-teacher: seed 42 had a small gain, but seeds 43 and 44 remained losses. Do not claim a general self-teacher win.
  - Phase 20 Lane 23 f09f694 closed a raw execve("/bin/sh") path, but a quoted trap payload was reproduced running at shell exit and writing outside the sandbox. The fail-closed fix is still running on phase21_l5 and is NOT in this train. Record that residual. Do not claim the shell is fully confined.
- Update README.md and relevant docs/ with the new gate count, module entries, and these caveats.
- Treat worker self-reports as claims. Re-run verification yourself.
- Run heavy verification ONCE through /workspace/WuBuPreTrain/scripts/wubu_cpu_gate_lock.sh:
  - make clean && make -j4 all && make -j4 fast (0 warnings under -Werror)
  - ./scripts/check_all_headers.sh --json (100% ok)
  - /workspace/WuBuPreTrain/scripts/wubu_cpu_gate_lock.sh make -j4 test
  - /workspace/WuBuPreTrain/scripts/wubu_cpu_gate_lock.sh make -j4 san (0 ASan/UBSan/LSan findings)
  - /workspace/WuBuPreTrain/scripts/wubu_cpu_gate_lock.sh env STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh (100% pass)
- Restore ephemeral Gate S docket diffs if dirty from regression and remove untracked test/wubuos binaries before the final commit.
- Verify zero secrets in git diff 2a64e1b...HEAD. Commit cleanly on merge/train-p20-p21. Do NOT push.
- Zero version-number coding and zero hardcoded manifold constants.
- Do NOT write directly to the -o report path. Return the concise final summary with the commit SHA, exact pass counts, gate list, and honest caveats in your final response.
