# Integration merge: Gates AG (phase7_l2), AQ (phase8_l5), AR (phase8_l6), AJ (phase7_l5) into one branch

Work in worktree /workspace/WuBuPreTrain-merge-integ-p7p8 on branch merge/integ-p7p8 (created off main e194283).
Each of these branches is independently gate-verified (40/40) against main e194283 but they all touch shared hot files (Makefile, scripts/wubu_regression_eval.sh, scripts/check_all_headers.sh, README.md, docs/):
  1. merge/phase7-l2 (Gate AG paged-KV recall, already merged with main)
  2. merge/phase8-l5 (Gate AQ NeMo hyperbolic speech/voice)
  3. merge/phase8-l6 (Gate AR wubuos teacher/embedding RLHF pool)
  4. feat/phase7-l5-wizard-teacher-distill (commit 4a4ff54, Gate AJ wizard teacher-shard distillation; not yet merged with main)
Merge them sequentially with `git merge --no-ff`, resolving every conflict as a UNION (keep all gates, Makefile targets, CONFIG_SPEC keys, header checks, README sections). Never drop a gate.
After merging: update README.md (accurate gate count/list, new modules, honest caveats: synthetic signals, CPU-only, not wired into wubu_fast training where true, no independent red-team audit) and relevant docs/ files so they accurately reflect all four merged lanes.
Run all gates (make clean/all/fast with -Werror, make test, make san, scripts/check_all_headers.sh --json, STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh) — all must pass. Beware /tmp collisions with other concurrent agents: use unique temp dirs if a gate flakes, and rerun.
Verify no secrets in git diff main...HEAD. Commit on merge/integ-p7p8. Do NOT push, do NOT touch /workspace/WuBuPreTrain main.
Write final report (SHA, pass counts, gate list, caveats) to /tmp/wubu_swarm/merge_integ_p7p8/final_report.md.
