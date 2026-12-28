# Phase 15 Lane 5: permission monitor independent of agent-controlled text

Goal: Leap to the next compounding wubuos subsystem: a permission monitor whose decision is computed from structured request fields, not from text the agent controls. A justification, transcript excerpt, or rewritten prompt supplied by the agent cannot grant a permission the structured policy denies. Monitor decisions are usable later as wizard-training traces. Do not reimplement stepwise permissions, capability delegation, process mediation, or the error channel.

Before designing, do online research with /home/box/.cargo/bin/keenable search and keenable fetch on permission monitors for agent operating systems. Adjacent source already found: Ring-0 by Default: Agents as Operating Systems (AaOS), https://arxiv.org/html/2610.33753v1 (a model-based permission monitor receives text that the agent controls). Use Kevin Bacon adjacency only for techniques that compound into wizard training and wubuos. Do not fabricate sources.

Work ONLY in /workspace/WuBuPreTrain-phase15-l5 on branch feat/phase15-l5-wubuos-permission-monitor, created from main 379ea13 unless the worktree already exists.

Disjoint from:
- merge_train_p10_p13 (do not touch the merge worktree or main)
- phase15_l2_wubuos_trusted_clock (include/wubu_os_trusted_clock.h, src/wubu_os_trusted_clock.c)
- phase15_l3_wubuos_task_stop (include/wubu_os_task_stop.h, src/wubu_os_task_stop.c)
- phase15_l4_wubuos_error_channel (include/wubu_os_error_channel.h, src/wubu_os_error_channel.c)
- finished stepwise-permission commit b2ced31 and capability-delegation commit a7bcbb1; do not merge them

Prefer new files: include/wubu_os_perm_monitor.h, src/wubu_os_perm_monitor.c, tests/test_wubu_os_perm_monitor.c, scripts/wubu_os_perm_monitor_gate.py. Do not edit src/wubu_os_step_perm.c, src/wubu_os_cap_delegate.c, src/wubu_os_main.c, src/wubu_main.c, or the running lanes' files. If a live CLI hook is required, add a small dedicated entry and document how the merge train should wire it.

Deliverables:
- Permission decision from structured fields only. Agent-controlled justification text is recorded and ignored for the allow/deny result.
- Contract tests: structured allow stays allowed; structured deny stays denied even when agent text asks for approval; rewritten justification cannot flip a deny; deterministic decision trace.
- docs/WUBUOS_PERM_MONITOR.md with measured results, source URLs, and honest caveats.
- README.md note for the new path.

FAST FEATURE VERIFICATION only. Do not run the full strict regression; that belongs on the single merge train.
- make -j4 all && make -j4 fast with -Werror
- ./scripts/check_all_headers.sh --json
- your own new/modified test + san suites and the targeted permission-monitor gate

Numeric bars: agent_text_grant_count == 0; deny_flip_count == 0; contract_cases_passed == 100%. If a bar is missed, fix it; do not report a loose pass.

Commit cleanly on feat/phase15-l5-wubuos-permission-monitor. Do NOT push. Do NOT touch main. Do NOT write directly to the -o output path.
Zero version-number coding and zero hardcoded manifold constants.
