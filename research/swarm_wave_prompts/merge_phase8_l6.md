# Merge lane: integrate Gate AR wubuos teacher/embedding RLHF pool (phase8_l6) into main

You are in a fresh git worktree /workspace/WuBuPreTrain-merge-phase8-l6 on branch merge/phase8-l6 created from main (e5fe3c7: Gates through AE, AH, AI, AM) of ~ WuBu ~ (C11).

Goal: merge feat/phase8-l6-wubuos-teacher-pool (7a95f08: scripts/wubu_teacher_pool.py, tests/test_teacher_pool.py, docs/WUBU_TEACHER_RLHF_POOL.md, Gate AR in scripts/wubu_regression_eval.sh incl. nvapi- pattern in Gate D, eval-teacher-pool Makefile target, check_all_headers.sh manifest) into this branch.

Rules:
- Expected conflicts: Makefile, scripts/check_all_headers.sh, scripts/wubu_regression_eval.sh, README.md. Resolve by UNION: keep every target, suite, header and gate from both sides (incl. AH, AI, AM, AR). Never drop a gate or test. No gate-letter collisions; every gate fail-closed.
- SECRETS: never print, log, or commit any API key value; keys stay only in /home/box/.wubu_secrets.env / env. Verify git diff main...HEAD contains no key material. Gate AR must stay offline-runnable (mocked HTTP) in regression.
- No version numbers in names, no hardcoded hyperparameters, no built binaries committed; remove untracked test_* binaries.
- Update README.md (status, docs index, gate count, Gate AR description with honest caveats: teacher pool is a data-generation tool depending on external providers, not yet wired into wubu_fast training loop, not red-team audited) and docs/ as needed.
- Verify: make clean && make -j4 all && make -j4 fast (0 warnings), make -j4 test, make -j4 san, STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh (all pass; rerun on /tmp collisions with other agents), scripts/check_all_headers.sh --json. Fix real failures; never loosen gates.
- Confirm git merge-base --is-ancestor main HEAD.
- Commit "Merge Gate AR wubuos teacher/embedding RLHF pool (phase8_l6)". Do NOT push, do NOT touch main. Final report to /tmp/wubu_swarm/merge_phase8_l6/final_report.md: SHA, exact pass counts, caveats.