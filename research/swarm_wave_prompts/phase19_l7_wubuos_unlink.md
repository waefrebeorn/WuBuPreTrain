# Phase 19 Lane 7: unlink and file-deletion policy for wubuos

Goal: Leap to the next compounding wubuos subsystem: file deletion is mediated by the harness. A task may unlink a name only when that name stays inside its own allowed view and refers to a file the task owns. Unlinking a path outside the view, unlinking another task's file, or unlinking through a symlink that escapes the view fails closed. Directory removal is out of scope for this lane. Decisions are usable later as wizard-training traces. Do not reimplement rename policy, symlink creation, hard-link policy, temporary-file creation, or path revalidation.

Before designing, do online research with /home/box/.cargo/bin/keenable search and keenable fetch on unlinkat confinement, sticky-directory deletion, and Landlock LANDLOCK_ACCESS_FS_REMOVE_FILE. Adjacent sources: https://man.archlinux.org/man/syd.7.en and Ring-0 by Default: Agents as Operating Systems (AaOS), https://arxiv.org/html/2610.33753v1. Use Kevin Bacon adjacency only for techniques that compound into wizard training and wubuos. Do not fabricate sources.

Work ONLY in /workspace/WuBuPreTrain-phase19-l7 on branch feat/phase19-l7-wubuos-unlink, created from main 76f736d unless the worktree already exists.

Disjoint from:
- merge_train_p13_p16 (do not touch the merge worktree or main)
- phase19_l5_wubuos_symlink and phase19_l6_wubuos_rename, which are still running
- the other new lane launched in this wave
- finished unmerged commits 47ba1b4, 2532bc1, 6aae97d, 1fb4f30, 623466e, 8610b1a, e880014, a3f62f3, 20b4706, 79a0b11, 489f145, f2b7c38, 7e332f3, 866b28b, 5a67802, 6b36a24, 2f23219, 321103b, dafd165, 169661d, and 7c8f4a8; do not merge them

Prefer new files: include/wubu_os_unlink.h, src/wubu_os_unlink.c, tests/test_wubu_os_unlink.c, scripts/wubu_os_unlink_gate.py. Do not edit src/wubu_os_main.c, src/wubu_main.c, or the running lanes' files. If a live CLI hook is required, add a small dedicated entry and document how the merge train should wire it.

Deliverables:
- Allow unlink only for a file inside the caller's allowed view that the task owns.
- Reject an outside path, another task's file, and an unlink that escapes through a symlink.
- Deterministic decision trace.
- docs/WUBUOS_UNLINK.md with measured results, source URLs, and honest caveats.
- README.md note for the new path.

FAST FEATURE VERIFICATION only. This overrides the preamble instruction to run the full suite. Do not run the full strict regression; that belongs on the single merge train.
- make -j4 all && make -j4 fast with -Werror
- ./scripts/check_all_headers.sh --json
- your own new/modified test + san suites and the targeted unlink gate

Numeric bars: outside_unlink_accept_count == 0; cross_task_unlink_accept_count == 0; symlink_escape_unlink_accept_count == 0; contract_cases_passed == 100%. If a bar is missed, fix it; do not report a loose pass.

Commit cleanly on feat/phase19-l7-wubuos-unlink. Do NOT push. Do NOT touch main. Do NOT write directly to the -o output path.
Zero version-number coding and zero hardcoded manifold constants.
