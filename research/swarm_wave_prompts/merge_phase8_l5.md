# Merge lane: integrate Gate AQ NeMo hyperbolic speech/voice (phase8_l5) into main

You are in a fresh git worktree /workspace/WuBuPreTrain-merge-phase8-l5 on branch merge/phase8-l5 created from main (e5fe3c7: Gates through AE, AH, AI, AM incl. Riemannian Muon optimizer / tests/test_nemo_opt.c) of ~ WuBu ~ (C11).

Goal: merge feat/phase8-l5-nemo-speech-voice (9328e49: include/wubu_nemo_speech.h, src/wubu_nemo_speech.c linked into wubu_fast, tests/test_nemo_speech.c, Gate AQ in scripts/wubu_regression_eval.sh with gate_aq_* config, scripts/check_all_headers.sh entry, docs/NEMO_HYPERBOLIC_SPEECH.md) into this branch.

Rules:
- Expected conflicts: Makefile, scripts/check_all_headers.sh, scripts/wubu_regression_eval.sh, README.md, docs. Resolve by UNION: keep every target, test suite, header, and gate from both sides (incl. AH, AI, AM, AQ). Never drop a gate or test. JSON stays valid. No gate-letter collisions; every gate stays numerically fail-closed.
- No version numbers in names, no hardcoded hyperparameters, no secrets, no built binaries committed. Remove untracked test_* binaries before finishing.
- Update README.md (status, docs index, gate count, headline Gate AQ numbers with honest caveats: synthetic signals, CPU-only, not red-team audited, voice turns not yet wired into live chat) and docs/ as needed.
- Verify: make clean && make -j4 all && make -j4 fast (0 warnings), make -j4 test, make -j4 san (0 findings), STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh (all gates pass; if another agent's run collides on fixed /tmp paths, rerun), scripts/check_all_headers.sh --json (ok). Fix real failures; never loosen gates.
- Confirm git merge-base --is-ancestor main HEAD.
- Commit "Merge Gate AQ NeMo hyperbolic speech/voice (phase8_l5)". Do NOT push, do NOT touch main. Final report to /tmp/wubu_swarm/merge_phase8_l5/final_report.md: commit SHA, exact pass counts, caveats.