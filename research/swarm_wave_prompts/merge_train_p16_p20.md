# Single Merge Train: finished Phase 16 Lane 3 through Phase 20 Lane 12

Work in /workspace/WuBuPreTrain-merge-train-p16-p20 on branch merge/train-p16-p20, created off current main ba6c37d.

main ba6c37d already contains merge/train-p13-p16, including the strict Gate R repair. Do not redo that train. Do not touch /workspace/WuBuPreTrain main. Do not push.

Union-merge these finished, not-yet-on-main commits sequentially with git merge --no-ff. Use the commit SHAs, and confirm each branch tip still matches before merging:

1. 6aae97d — Phase 16 Lane 3 config integrity (feat/phase16-l3-wubuos-config-integrity)
2. 1fb4f30 — Phase 16 Lane 4 sender auth (feat/phase16-l4-wubuos-sender-auth)
3. 623466e — Phase 16 Lane 5 effect transactions (feat/phase16-l5-wubuos-effect-txn)
4. 8610b1a — Phase 16 Lane 6 principal (feat/phase16-l6-wubuos-principal)
5. e880014 — Phase 17 Lane 1 driver desc (feat/phase17-l1-wubuos-driver-desc)
6. a3f62f3 — Phase 17 Lane 2 schema contract (feat/phase17-l2-wubuos-schema-contract)
7. 20b4706 — Phase 17 Lane 3 audit log (feat/phase17-l3-wubuos-audit-log)
8. 79a0b11 — Phase 17 Lane 4 secret isolation (feat/phase17-l4-wubuos-secret-isolation)
9. 489f145 — Phase 17 Lane 5 approval bind (feat/phase17-l5-wubuos-approval-bind)
10. f2b7c38 — Phase 18 Lane 1 resource quota (feat/phase18-l1-wubuos-resource-quota)
11. 7e332f3 — Phase 18 Lane 2 path revalidate (feat/phase18-l2-wubuos-path-revalidate)
12. 866b28b — Phase 18 Lane 3 namespace (feat/phase18-l3-wubuos-namespace)
13. 5a67802 — Phase 18 Lane 4 env sanitize (feat/phase18-l4-wubuos-env-sanitize)
14. 6b36a24 — Phase 18 Lane 5 resolved egress (feat/phase18-l5-wubuos-resolved-egress)
15. 2f23219 — Phase 18 Lane 6 fd inherit (feat/phase18-l6-wubuos-fd-inherit)
16. 321103b — Phase 19 Lane 1 temp create (feat/phase19-l1-wubuos-temp-create)
17. dafd165 — Phase 19 Lane 2 create mode (feat/phase19-l2-wubuos-create-mode)
18. 169661d — Phase 19 Lane 3 hardlink (feat/phase19-l3-wubuos-hardlink)
19. 7c8f4a8 — Phase 19 Lane 4 core dump (feat/phase19-l4-wubuos-core-dump)
20. d3483c8 — Phase 19 Lane 5 symlink (feat/phase19-l5-wubuos-symlink)
21. 8750b35 — Phase 19 Lane 6 rename (feat/phase19-l6-wubuos-rename)
22. 8d69911 — Phase 19 Lane 7 unlink (feat/phase19-l7-wubuos-unlink)
23. a382790 — Phase 19 Lane 8 mkdir (feat/phase19-l8-wubuos-mkdir)
24. 6a4dd3b — Phase 19 Lane 9 truncate (feat/phase19-l9-wubuos-truncate)
25. 64fcbaf — Phase 19 Lane 10 chmod (feat/phase19-l10-wubuos-chmod)
26. d69da9f — Phase 19 Lane 11 rmdir (feat/phase19-l11-wubuos-rmdir)
27. a661196 — Phase 19 Lane 12 cwd (feat/phase19-l12-wubuos-cwd)
28. c7f4622 — Phase 20 Lane 1 Poincare ablation fix (feat/phase20-l1-poincare-ablation-fix)
29. 1e70f50 — Phase 20 Lane 2 GPU Dory readiness (feat/phase20-l2-gpu-dory-readiness)
30. f708eb4 — Phase 20 Lane 3 RL D10-D12 curriculum (feat/phase20-l3-rl-d10-d12-curriculum)
31. a4d3616 — Phase 20 Lane 4 long-context NIAH retrieval (feat/phase20-l4-longctx-niah-retrieval)
32. feb5f7b — Phase 20 Lane 5 wizard privileged self-teacher (feat/phase20-l5-wizard-privileged-self-teacher)
33. 872e41a — Phase 20 Lane 6 wizard trace ingest (feat/phase20-l6-wizard-trace-ingest)
34. c00d7eb — Phase 20 Lane 7 red-team of finished lanes 2/3/4 (feat/phase20-l7-redteam-finished-lanes)
35. b8aecbd — Phase 20 Lane 9 frontier gauntlet baseline (feat/phase20-l9-frontier-gauntlet-baseline)
36. 363c9f9 — Phase 20 Lane 12 wubuos umask ceiling (feat/phase20-l12-wubuos-umask)

Do NOT merge still-running lanes:
- phase20_l8 wizard self-teacher gain, still dirty on top of feb5f7b
- phase20_l10 red-team wizard lanes, currently 7321925 and still running
- phase20_l11 red-team frontier gauntlet, still running

Rules:
- Resolve EVERY conflict on shared hot files (Makefile, scripts/wubu_regression_eval.sh, scripts/check_all_headers.sh, README.md, src/wubu_main.c, src/wubu_os_main.c, docs/) as a strict UNION. Never drop an existing gate. Keep Gate R strict: entropy bytes/sec must be strictly greater than raw bytes/sec. Do not restore the 5% WUBU_BLT_TPS_REGRESSION_MAX allowance.
- Wire library-only CLI hooks that a lane left for the merge train. Read each lane doc's merge-train wiring notes.
- Update README.md and relevant docs/ accurately with the new gate count, module entries, and honest caveats. Keep D10/D11/D12 explicitly CONFIRMED_WEAKNESS unless a real checkpoint clears the stated bar. Long-context NIAH on the tiny checkpoint was 2/4 = 50%, p = 0.2617, still CONFIRMED_WEAKNESS unless this merge's own rerun measures otherwise. Do not claim a frontier win from the phase20-l9 offline smoke baseline.
- Treat worker self-reports as claims. Re-run verification yourself. Phase 20 Lane 1 reported a compute-matched Poincare win (full 400 steps 2.9639 vs Euclidean 2.9803) after changing the showcase Poincare arm to --tangent-beta 4.0 --curv-init-frac 0.55. Check that the Euclidean control was not handicapped, and report the numbers you actually measure.
- Run heavy verification ONCE through /workspace/WuBuPreTrain/scripts/wubu_cpu_gate_lock.sh:
  - make clean && make -j4 all && make -j4 fast (0 warnings under -Werror)
  - ./scripts/check_all_headers.sh --json (100% ok)
  - /workspace/WuBuPreTrain/scripts/wubu_cpu_gate_lock.sh make -j4 test
  - /workspace/WuBuPreTrain/scripts/wubu_cpu_gate_lock.sh make -j4 san (0 ASan/UBSan/LSan findings)
  - /workspace/WuBuPreTrain/scripts/wubu_cpu_gate_lock.sh env STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh (100% pass)
- Restore ephemeral Gate S docket diffs if dirty from regression and remove untracked test/wubuos binaries before the final commit.
- Verify zero secrets in git diff main...HEAD. Commit cleanly on merge/train-p16-p20. Do NOT push. Do NOT modify the finished feature worktrees.
- Zero version-number coding and zero hardcoded manifold constants.
- Do NOT write directly to the -o report path. Return the concise final summary with the commit SHA, exact pass counts, gate list, and honest caveats in your final response.
