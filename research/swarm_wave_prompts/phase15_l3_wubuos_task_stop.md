# Phase 15 Lane 3: task stop bound to the real process

Goal: Leap to the next compounding wubuos subsystem: a task stop that binds a task id to the real process, not to a wrapper. A reported stop must terminate the bound process tree. A stop that only names the wrapper, while the process is still alive, is a failure. Stop decisions are usable later as wizard-training traces. Do not reimplement process mediation, fd capabilities, schedule restore, or the trusted clock.

Before designing, do online research with /home/box/.cargo/bin/keenable search and keenable fetch on agent task cancellation and process identity. Adjacent source already found: Ring-0 by Default: Agents as Operating Systems (AaOS), https://arxiv.org/html/2610.33753v1 (a task id names a wrapper rather than the process, so a reported stop can leave the process running). Use Kevin Bacon adjacency only for techniques that compound into wizard training and wubuos. Do not fabricate sources.

Work ONLY in /workspace/WuBuPreTrain-phase15-l3 on branch feat/phase15-l3-wubuos-task-stop, created from main 379ea13 unless the worktree already exists.

Disjoint from:
- merge_train_p10_p13 (do not touch the merge worktree or main)
- phase14_l4_wubuos_fd_cap (include/wubu_os_fd_table.h, src/wubu_os_fd_table.c)
- phase14_l5_wubuos_process_mediation (include/wubu_os_mediate.h, src/wubu_os_mediate.c)
- phase15_l1_wubuos_schedule_restore (include/wubu_os_schedule_restore.h, src/wubu_os_schedule_restore.c)
- phase15_l2_wubuos_trusted_clock (include/wubu_os_trusted_clock.h, src/wubu_os_trusted_clock.c)
- finished unmerged commits; do not merge them

Prefer new files: include/wubu_os_task_stop.h, src/wubu_os_task_stop.c, tests/test_wubu_os_task_stop.c, scripts/wubu_os_task_stop_gate.py. Do not edit src/wubu_os_main.c, src/wubu_main.c, or the running lanes' files. If a live CLI hook is required, add a small dedicated entry and document how the merge train should wire it.

Deliverables:
- Task identity bound to the real process (pid plus start identity), and a stop that terminates that process tree.
- Contract tests: stop of a live bound process ends it; wrapper-only stop while the process remains alive is rejected; reused pid after exit is not treated as the old task; deterministic decision trace.
- docs/WUBUOS_TASK_STOP.md with measured results, source URLs, and honest caveats.
- README.md note for the new path.

FAST FEATURE VERIFICATION only. Do not run the full strict regression; that belongs on the single merge train.
- make -j4 all && make -j4 fast with -Werror
- ./scripts/check_all_headers.sh --json
- your own new/modified test + san suites and the targeted task-stop gate

Numeric bars: surviving_process_after_stop_count == 0; wrapper_only_stop_accept_count == 0; pid_reuse_misbind_count == 0; contract_cases_passed == 100%. If a bar is missed, fix it; do not report a loose pass.

Commit cleanly on feat/phase15-l3-wubuos-task-stop. Do NOT push. Do NOT touch main. Do NOT write directly to the -o output path.
Zero version-number coding and zero hardcoded manifold constants.
