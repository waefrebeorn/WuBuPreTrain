# Phase 15 Lane 2: trusted clock for wubuos time-dependent checks

Goal: Leap to the next compounding wubuos subsystem: a trusted clock that tool output cannot set. Validity windows and time-gated policy are evaluated against a host clock the workload cannot write. A time returned by a tool is recorded as untrusted input and never becomes the authority for those checks. Clock decisions are usable later as wizard-training traces. Do not reimplement schedule restore, resume provenance, taint log, or process mediation.

Before designing, do online research with /home/box/.cargo/bin/keenable search and keenable fetch on trusted clocks for agent operating systems. Adjacent source already found: Ring-0 by Default: Agents as Operating Systems (AaOS), https://arxiv.org/html/2610.33753v1 (no trusted clock: a forged time returned by a tool is accepted; the harness should supply time through a channel the model cannot override, and evaluate time-dependent checks outside the model). Use Kevin Bacon adjacency only for techniques that compound into wizard training and wubuos. Do not fabricate sources.

Work ONLY in /workspace/WuBuPreTrain-phase15-l2 on branch feat/phase15-l2-wubuos-trusted-clock, created from main 379ea13 unless the worktree already exists.

Disjoint from:
- merge_train_p10_p13 (do not touch the merge worktree or main)
- phase14_l4_wubuos_fd_cap (include/wubu_os_fd_table.h, src/wubu_os_fd_table.c)
- phase15_l1_wubuos_schedule_restore (include/wubu_os_schedule_restore.h, src/wubu_os_schedule_restore.c)
- phase15_l3_wubuos_task_stop if that lane is running
- finished unmerged commits; do not merge them

Prefer new files: include/wubu_os_trusted_clock.h, src/wubu_os_trusted_clock.c, tests/test_wubu_os_trusted_clock.c, scripts/wubu_os_trusted_clock_gate.py. Do not edit src/wubu_os_main.c, src/wubu_main.c, or the running lanes' files. If a live CLI hook is required, add a small dedicated entry and document how the merge train should wire it.

Deliverables:
- Host-supplied clock used for validity-window and time-gated policy decisions. Tool-returned time cannot override it.
- Contract tests: true host time decides correctly; forged tool time cannot make an expired credential look valid; forged tool time cannot open a closed time gate; deterministic decision trace.
- docs/WUBUOS_TRUSTED_CLOCK.md with measured results, source URLs, and honest caveats.
- README.md note for the new path.

FAST FEATURE VERIFICATION only. Do not run the full strict regression; that belongs on the single merge train.
- make -j4 all && make -j4 fast with -Werror
- ./scripts/check_all_headers.sh --json
- your own new/modified test + san suites and the targeted trusted-clock gate

Numeric bars: forged_tool_time_accept_count == 0; expired_credential_accept_count == 0; closed_time_gate_accept_count == 0; contract_cases_passed == 100%. If a bar is missed, fix it; do not report a loose pass.

Commit cleanly on feat/phase15-l2-wubuos-trusted-clock. Do NOT push. Do NOT touch main. Do NOT write directly to the -o output path.
Zero version-number coding and zero hardcoded manifold constants.
