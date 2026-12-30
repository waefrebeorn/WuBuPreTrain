# Phase 19 Lane 5: symlink creation and follow policy for wubuos

Goal: Leap to the next compounding wubuos subsystem: symbolic-link creation and following are mediated by the harness. A task may create a symlink only when the resolved target stays inside its own allowed view. Creating a symlink whose target escapes that view, following a symlink owned by another task inside a sticky world-writable directory, or using a symlink to alias a path outside the view fails closed. Decisions are usable later as wizard-training traces. Do not reimplement hard-link policy, temporary-file creation, path revalidation, or the rooted restricted file view.

Before designing, do online research with /home/box/.cargo/bin/keenable search and keenable fetch on fs.protected_symlinks and restricting symlink creation and following across privilege or task boundaries. Kernel documentation: https://docs.kernel.org/admin-guide/sysctl/fs.html. Adjacent source already used by nearby lanes: Ring-0 by Default: Agents as Operating Systems (AaOS), https://arxiv.org/html/2610.33753v1. Use Kevin Bacon adjacency only for techniques that compound into wizard training and wubuos. Do not fabricate sources.

Work ONLY in /workspace/WuBuPreTrain-phase19-l5 on branch feat/phase19-l5-wubuos-symlink, created from main 76f736d unless the worktree already exists.

Disjoint from:
- merge_train_p13_p16 (do not touch the merge worktree or main)
- phase19_l1_wubuos_temp_create
- phase19_l2_wubuos_create_mode
- phase19_l3_wubuos_hardlink
- phase19_l4_wubuos_core_dump
- the other new phase19 lane launched in this wave
- finished unmerged commits 47ba1b4, 2532bc1, 6aae97d, 1fb4f30, 623466e, 8610b1a, e880014, a3f62f3, 20b4706, 79a0b11, 489f145, f2b7c38, 7e332f3, 866b28b, 5a67802, 6b36a24, 2f23219, 321103b, and dafd165; do not merge them

Prefer new files only. Do not edit src/wubu_os_main.c, src/wubu_main.c, or the running lanes' files. If a live CLI hook is required, add a small dedicated entry and document how the merge train should wire it.

FAST FEATURE VERIFICATION only. This overrides the preamble instruction to run the full suite. Do not run the full strict regression; that belongs on the single merge train.
- make -j4 all && make -j4 fast with -Werror
- ./scripts/check_all_headers.sh --json
- your own new/modified test + san suites and the targeted symlink gate

Numeric bars: escaping_symlink_accept_count == 0; cross_task_symlink_follow_accept_count == 0; contract_cases_passed == 100%. If a bar is missed, fix it; do not report a loose pass.

Commit cleanly on feat/phase19-l5-wubuos-symlink. Do NOT push. Do NOT touch main. Do NOT write directly to the -o output path.
Zero version-number coding and zero hardcoded manifold constants.

Prefer new files: include/wubu_os_symlink.h, src/wubu_os_symlink.c, tests/test_wubu_os_symlink.c, scripts/wubu_os_symlink_gate.py.

Deliverables:
- Allow symlink creation only when the resolved target stays inside the caller's allowed view.
- Reject an escaping target and a cross-task follow in a sticky world-writable directory.
- Deterministic decision trace.
- docs/WUBUOS_SYMLINK.md with measured results, source URLs, and honest caveats.
- README.md note for the new path.
