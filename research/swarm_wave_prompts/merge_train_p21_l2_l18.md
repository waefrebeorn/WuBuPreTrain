# Single Merge Train: finished Phase 20 Lane 21 and Phase 21 Lanes 2-16 plus Lane 18, on top of merge/train-p20-p21

Work in /workspace/WuBuPreTrain-merge-train-p21-l2-l18 on branch merge/train-p21-l2-l18, created from merge/train-p20-p21 at 0e2bcef.

0e2bcef is the finished Phase 20 L8-L24 + Phase 21 L1 merge train. It is fast-forwardable onto main ba6c37d, but it has NOT been landed yet. Start from 0e2bcef. Do not start from main. Do not touch /workspace/WuBuPreTrain main. Do not push. Do not modify the finished feature worktrees.

Union-merge these finished commits sequentially with git merge --no-ff. Confirm each branch tip still matches before merging:

1. 8de8294 — Phase 20 Lane 21 wubuos process-group signal confinement (feat/phase20-l21-wubuos-proc-group)
2. 35c0fef — Phase 21 Lane 2 wubuos Landlock filesystem path boundary (feat/phase21-l2-wubuos-landlock-boundary)
3. cf5421a — Phase 21 Lane 3 consensus-gated privileged self-teacher (feat/phase21-l3-wizard-consensus-gate)
4. 7d89ef3 — Phase 21 Lane 4 shared device kernel math and host parity gate (feat/phase21-l4-gpu-kernel-parity)
5. 2cd86f1 — Phase 21 Lane 5 close trap escape and fail closed without exec policy (feat/phase21-l5-lane23-trap-failclosed)
6. fd78c90 — Phase 21 Lane 6 curriculum-backed sniff fallback and chance gate (feat/phase21-l6-d10-d12-quality)
7. 939a69a — Phase 21 Lane 7 paged long-context NIAH recall (feat/phase21-l7-paged-niah-recall)
8. 438a7cd — Phase 21 Lane 8 BLT held-out quality gate (feat/phase21-l8-blt-quality-gate)
9. e5a10f4 — Phase 21 Lane 9 interaction-time continual training with verified-win gating (feat/phase21-l9-interaction-continual-train)
10. 28829d6 — Phase 21 Lane 10 BLT entropy boundary-byte causal context (feat/phase21-l10-blt-bpc-improve)
11. 611c500 — Phase 21 Lane 11 production AdamW config with GPU model step (feat/phase21-l11-gpu-adamw-parity)
12. 374b958 — Phase 21 Lane 12 length-normalized D12 choice scoring (feat/phase21-l12-d12-quality)
13. 928d2db — Phase 21 Lane 13 clamp sniff chance-alpha fail-closed (feat/phase21-l13-chance-alpha-clamp)
14. feadcff — Phase 21 Lane 14 production Muon / Riemannian-Muon in GPU model step (feat/phase21-l14-gpu-muon-parity)
15. e7653de — Phase 21 Lane 15 continual training wired to supplied interactions and live chat turns (feat/phase21-l15-continual-live-interaction)
16. aa77689 — Phase 21 Lane 16 opt-in privileged teacher adaptation with fail-closed rollback (feat/phase21-l16-wizard-teacher-adapt)
17. 360200a — Phase 21 Lane 18 gate live continual updates and persist verified chat commits (feat/phase21-l18-live-safeguard-persist)

Do NOT merge still-running lanes:
- phase21_l17 loss adaptive scale
- phase21_l19 BLT compute matched
- phase21_l20 live write barrier
- phase21_l21 wizard seed losses

Rules:
- Resolve EVERY conflict on shared hot files (Makefile, scripts/wubu_regression_eval.sh, scripts/check_all_headers.sh, README.md, src/wubu_main.c, src/wubu_os_main.c, docs/) as a strict UNION. Never drop an existing gate. Keep Gate R strict: entropy bytes/sec must be strictly greater than raw bytes/sec. Do not restore the 5% WUBU_BLT_TPS_REGRESSION_MAX allowance.
- Wire library-only CLI hooks that a lane left for the merge train, including landlock, proc-group, and trap fail-closed behavior, when the lane docs say the merge train owns that wiring. Read each lane doc's merge-train wiring notes. Do not claim a hook is live if the CLI still does not call it.
- Honesty: keep the README headline caveat that 659,844 params / 1.9281 BPC / 9,348 tok/s is an unshipped historical owner-run result. Keep Poincare as step/token-matched only; at equal wall clock Euclidean wins. Keep D10/D11/D12 and long-context NIAH CONFIRMED_WEAKNESS unless this merge's own rerun clears the stated bar. Self-teacher seed 42 was a small gain while seeds 43 and 44 remained losses; do not claim a general self-teacher win. If Lane 5 actually closes the quoted trap EXIT bypass, verify that yourself before changing the residual claim; if it does not, keep the residual open.
- Update README.md and relevant docs/ with the new gate count, module entries, and these caveats.
- Treat worker self-reports as claims. Re-run verification yourself.
- Run heavy verification ONCE through /workspace/WuBuPreTrain/scripts/wubu_cpu_gate_lock.sh:
  - make clean && make -j4 all && make -j4 fast (0 warnings under -Werror)
  - ./scripts/check_all_headers.sh --json (100% ok)
  - /workspace/WuBuPreTrain/scripts/wubu_cpu_gate_lock.sh make -j4 test
  - /workspace/WuBuPreTrain/scripts/wubu_cpu_gate_lock.sh make -j4 san (0 ASan/UBSan/LSan findings)
  - /workspace/WuBuPreTrain/scripts/wubu_cpu_gate_lock.sh env STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh (100% pass)
- Restore ephemeral Gate S docket diffs if dirty from regression and remove untracked test/wubuos binaries before the final commit.
- Verify zero secrets in git diff 0e2bcef...HEAD. Commit cleanly on merge/train-p21-l2-l18. Do NOT push.
- Zero version-number coding and zero hardcoded manifold constants.
- Do NOT write directly to the -o report path. Return the concise final summary with the commit SHA, exact pass counts, gate list, and honest caveats in your final response.
