# Merge lane: integrate Gate AN hyperbolic ProRL gym (phase8_l2) into current main

You are in git worktree /workspace/WuBuPreTrain-merge-phase8-l2 on branch merge/phase8-l2, created from main e194283 of ~ WuBu ~ (C11). Main currently includes Gates through AF, AH, AI, and AM.

Goal: merge feat/phase8-l2-nemo-rl-gym at dc6af86 (Phase 8 lane 2: hyperbolic ProRL agent gym, auto-experimenter and hardener, Gate AN) into this branch with `git merge --no-ff dc6af86`.

That feature commit was built on older base c5d856c, which does not contain main e194283. Main has since added Gates AF, AI, and AM. Expect conflicts in the shared hot files: Makefile, scripts/wubu_regression_eval.sh, scripts/check_all_headers.sh, README.md, and possibly src/wubu_os_main.c or docs.

Rules:
- Resolve every conflict as a UNION. Keep every Makefile target, test suite, header check, CONFIG_SPEC key, and gate from both sides, including AF, AH, AI, AM, and AN. Never drop a gate or test. JSON stays valid. No gate-letter collisions. Every gate stays numerically fail-closed.
- Do not merge merge/integ-p7p8, and do not touch /workspace/WuBuPreTrain main or that integration worktree. Gates AG, AQ, AR, and AJ are being combined separately.
- No version numbers in names, no hardcoded hyperparameters, no secrets, no built binaries committed. Remove untracked test_* binaries before finishing.
- Update README.md and docs/NEMO_HYPERBOLIC_GYM.md so they describe Gate AN accurately, including honest caveats: the gym is wired into the wubuos CLI (`wubuos --gym-eval`, `--auto-experiment`, `--gym-harden`), not into live wubu_fast training; scores come from deterministic synthetic task fixtures on CPU; and the module has not yet received an independent red-team audit. Keep the README gate count equal to the gates actually present after the union.
- Verify: make clean && make -j4 all && make -j4 fast (0 warnings under -Werror), make -j4 test, make -j4 san (0 findings), scripts/check_all_headers.sh --json (ok), STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh (all gates pass). If another agent's run collides on fixed /tmp paths, use a unique temp dir and rerun. Fix real failures; never loosen gates.
- Confirm git merge-base --is-ancestor main HEAD, and that dc6af86 is an ancestor of HEAD.
- Verify no secrets in git diff main...HEAD.
- Commit "Merge Gate AN hyperbolic ProRL gym (phase8_l2)". Do NOT push, do NOT touch main.
- Write the final report (commit SHA, exact pass counts, gate list, caveats) to /tmp/wubu_swarm/merge_phase8_l2/final_report.md.
