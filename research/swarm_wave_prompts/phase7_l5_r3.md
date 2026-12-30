You are an Agentastic Swarm worker for ~ WuBu ~ (`WuBuPreTrain`).
MANDATORY INVARIANTS (read AGENTS.md first):
1. ZERO version coding (no numeric version suffixes or dotted version tags) anywhere in filenames, binaries, C structs/functions/macros, or code.
2. ZERO hardcoded manifold constants or hyperparameters — everything must be config/CLI/tensor-driven.
3. For any live web research, use `/home/box/.cargo/bin/keenable search "..."` and `keenable fetch` (and `/home/box/.local/bin/fxread` for X URLs).
4. Use `--subagents` internally if helpful to parallelize edits/tests inside Agentastic's free model.
5. Before finishing, run ALL gates inside this worktree and fix any failure:
   - `make clean && make -j4 all && make -j4 fast` (0 warnings under `-Werror`)
   - `make -j4 test` (100% pass)
   - `make -j4 san` (ASan+UBSan+LSan 100% pass, 0 leaks, 0 UB)
   - `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` (100% pass)
6. Commit cleanly on this branch (do NOT push to GitHub, do NOT touch `/workspace/WuBuPreTrain` main).

--- TASK ---
Resume Phase 7 lane 5 (Gate AJ: wizard teacher distillation) inside `/workspace/WuBuPreTrain-phase7-l5` on branch `feat/phase7-l5-wizard-teacher-distill`. The prior worker hit a transient provider rate limit and left partial work in this worktree — inspect `git status` and `git diff`, keep all valid partial work, finish implementing Gate AJ per `research/swarm_wave_prompts/phase7_lane_5_wizard_teacher_distill.md`, update `docs/` as needed, verify `./scripts/check_all_headers.sh` and `STRICT_TIMELESS=1 ./scripts/wubu_regression_eval.sh` pass with 0 failures, remove untracked binaries/journals, and commit cleanly on `feat/phase7-l5-wizard-teacher-distill`. Do NOT push. Write a concise summary to `/tmp/wubu_swarm/phase7_l5_r3/final_report.md`.

RESUME NOTE: previous attempt died on a provider transport timeout; inspect existing uncommitted/committed work in this worktree, finish it, and pass all gates. Do NOT push.
