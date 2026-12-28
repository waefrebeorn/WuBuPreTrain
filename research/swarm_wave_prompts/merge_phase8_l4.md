# Merge Gate AP (phase8_l4 NeMo guardrails/Switchyard/Lens/eval) onto current main

Work in worktree /workspace/WuBuPreTrain-merge-phase8-l4 on branch merge/phase8-l4 (created off main ca71960, which already contains Gates AF/AG/AH/AI/AJ/AM/AQ/AR).
Merge feat/phase8-l4-nemo-guard-eval (feature 5f3de13; it was verified 40/40 against older main e194283) with `git merge --no-ff`. Resolve every conflict in shared hot files (Makefile, scripts/wubu_regression_eval.sh, scripts/check_all_headers.sh, README.md, docs/, src/wubu_main.c) as a UNION: keep every existing gate, CONFIG_SPEC key, Makefile target, and CLI flag, and add Gate AP.
Update README.md (accurate gate count/list, Gate AP module, honest caveats: synthetic fixtures, CPU only, no independent red-team audit) and the relevant docs/ files.
Run all gates: make clean && make -j4 all && make -j4 fast (0 warnings under -Werror), make -j4 test, make -j4 san, scripts/check_all_headers.sh --json, and STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh. All must pass. If a gate flakes because of a /tmp collision with another agent, use unique temp dirs and rerun.
Make sure git diff main...HEAD contains no secrets. Commit on merge/phase8-l4. Do NOT push and do NOT touch /workspace/WuBuPreTrain main. Write the final report (SHA, pass counts, caveats) to /tmp/wubu_swarm/merge_phase8_l4/final_report.md.
