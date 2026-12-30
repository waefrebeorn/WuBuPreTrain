# Phase 19 Lane 3: hard-link creation policy for wubuos

Goal: Leap to the next compounding wubuos subsystem: hard-link creation is mediated by the harness. A task may create a hard link only to a regular file inside its own allowed view. A hard link to a file outside that view, a hard link to a directory, or a hard link that aliases another task's file fails closed. Decisions are usable later as wizard-training traces. Do not reimplement the rooted restricted file view, path revalidation, temporary-file creation, or namespaces.

Before designing, do online research with /home/box/.cargo/bin/keenable search and keenable fetch on hard-link attacks and restricting hard-link creation across directories. Adjacent source already used by nearby lanes: Ring-0 by Default: Agents as Operating Systems (AaOS), https://arxiv.org/html/2610.33753v1. Use Kevin Bacon adjacency only for techniques that compound into wizard training and wubuos. Do not fabricate sources.

Work ONLY in /workspace/WuBuPreTrain-phase19-l3 on branch feat/phase19-l3-wubuos-hardlink, created from main 76f736d unless the worktree already exists.

Disjoint from:
- merge_train_p13_p16 (do not touch the merge worktree or main)
- phase19_l1_wubuos_temp_create
- phase19_l2_wubuos_create_mode
- phase19_l4_wubuos_core_dump
- finished unmerged commits 6aae97d, 1fb4f30, 623466e, 8610b1a, e880014, a3f62f3, 20b4706, 79a0b11, 489f145, f2b7c38, 7e332f3, 866b28b, 5a67802, 6b36a24, and 2f23219; do not merge them

Prefer new files: include/wubu_os_hardlink.h, src/wubu_os_hardlink.c, tests/test_wubu_os_hardlink.c, scripts/wubu_os_hardlink_gate.py. Do not edit src/wubu_os_main.c, src/wubu_main.c, or the running lanes' files. If a live CLI hook is required, add a small dedicated entry and document how the merge train should wire it.

Deliverables:
- Allow a hard link only to a regular file inside the caller's allowed view.
- Reject an outside target, a directory target, and a cross-task alias.
- Deterministic decision trace.
- docs/WUBUOS_HARDLINK.md with measured results, source URLs, and honest caveats.
- README.md note for the new path.

FAST FEATURE VERIFICATION only. Do not run the full strict regression; that belongs on the single merge train.
- make -j4 all && make -j4 fast with -Werror
- ./scripts/check_all_headers.sh --json
- your own new/modified test + san suites and the targeted hard-link gate

Numeric bars: outside_hardlink_accept_count == 0; directory_hardlink_accept_count == 0; cross_task_hardlink_accept_count == 0; contract_cases_passed == 100%. If a bar is missed, fix it; do not report a loose pass.

Commit cleanly on feat/phase19-l3-wubuos-hardlink. Do NOT push. Do NOT touch main. Do NOT write directly to the -o output path.
Zero version-number coding and zero hardcoded manifold constants.
