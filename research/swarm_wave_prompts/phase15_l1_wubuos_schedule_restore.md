# Phase 15 Lane 1: verified schedule restore for wubuos resume

Goal: Leap to the next compounding wubuos subsystem: a resume path that re-asks before restoring scheduled tasks, and rejects a forged schedule record even when its format is valid. Restored-schedule decisions are usable later as wizard-training traces. Do not reimplement checkpoint resume provenance, process mediation, versioned memory, or note provenance.

Before designing, do online research with `/home/box/.cargo/bin/keenable search` and `keenable fetch` on agent resume verification and scheduled-task restore. Adjacent source already found: Agents as Operating Systems, https://arxiv.org/html/2610.33753v1 (resume loads a forged record in the right format and keeps a scheduled task alive; a resume should verify what it loads and ask again for the schedules it restores). Use Kevin Bacon adjacency only for techniques that compound into wizard training and wubuos. Do not fabricate sources.

Work ONLY in /workspace/WuBuPreTrain-phase15-l1 on branch feat/phase15-l1-wubuos-schedule-restore, created from main 379ea13 unless the worktree already exists.

Disjoint from:
- merge_train_p10_p13 (do not touch the merge worktree or main)
- phase14_l3_wubuos_restricted_view (include/wubu_os_restricted_view.h, src/wubu_os_restricted_view.c)
- phase14_l4_wubuos_fd_cap (include/wubu_os_fd_table.h, src/wubu_os_fd_table.c)
- phase14_l5_wubuos_process_mediation (include/wubu_os_mediate.h, src/wubu_os_mediate.c)
- finished resume commit 834220c and other finished unmerged commits; do not merge them

Prefer new files: include/wubu_os_schedule_restore.h, src/wubu_os_schedule_restore.c, tests/test_wubu_os_schedule_restore.c, scripts/wubu_os_schedule_restore_gate.py. Do not edit src/wubu_os_resume.c, src/wubu_os_main.c, src/wubu_main.c, or the running lanes' files. If a live CLI hook is required, add a small dedicated entry and document how the merge train should wire it.

Deliverables:
- Schedule restore that verifies the record and requires a fresh approval before a restored schedule becomes active. Forged, tampered, and unapproved schedules stay inactive.
- Contract tests: valid approved restore activates; forged record rejected; tampered record rejected; unapproved restore stays inactive; deterministic replay.
- docs/WUBUOS_SCHEDULE_RESTORE.md with measured results, source URLs, and honest caveats.
- README.md note for the new path.

FAST FEATURE VERIFICATION only. Do not run the full strict regression; that belongs on the single merge train.
- make -j4 all && make -j4 fast with -Werror
- ./scripts/check_all_headers.sh --json
- your own new/modified test + san suites and the targeted schedule-restore gate

Numeric bars: forged_schedule_accept_count == 0; tampered_schedule_accept_count == 0; unapproved_restore_active_count == 0; contract_cases_passed == 100%. If a bar is missed, fix it; do not report a loose pass.

Commit cleanly on feat/phase15-l1-wubuos-schedule-restore. Do NOT push. Do NOT touch main. Do NOT write directly to the -o output path.
Zero version-number coding and zero hardcoded manifold constants.
