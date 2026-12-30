# Phase 19 Lane 2: file creation mode policy for wubuos

Goal: Leap to the next compounding wubuos subsystem: files created by an agent task receive a harness-controlled creation mode. The agent cannot widen that mode, and setuid, setgid, and world-writable creation fail closed. A later mode change that adds those bits also fails closed. Decisions are usable later as wizard-training traces. Do not reimplement stepwise permissions, the permission monitor, the restricted file view, or temporary-file creation.

Before designing, do online research with /home/box/.cargo/bin/keenable search and keenable fetch on umask, file creation mode, and rejecting setuid or world-writable files created by an agent. Adjacent source already used by nearby lanes: Ring-0 by Default: Agents as Operating Systems (AaOS), https://arxiv.org/html/2610.33753v1. Use Kevin Bacon adjacency only for techniques that compound into wizard training and wubuos. Do not fabricate sources.

Work ONLY in /workspace/WuBuPreTrain-phase19-l2 on branch feat/phase19-l2-wubuos-create-mode, created from main 76f736d unless the worktree already exists.

Disjoint from:
- merge_train_p13_p16 (do not touch the merge worktree or main)
- phase18_l5_wubuos_resolved_egress
- phase18_l6_wubuos_fd_inherit
- phase19_l1_wubuos_temp_create
- finished unmerged commits 6aae97d, 1fb4f30, 623466e, 8610b1a, e880014, a3f62f3, 20b4706, 79a0b11, 489f145, f2b7c38, 7e332f3, 866b28b, and 5a67802; do not merge them

Prefer new files: include/wubu_os_create_mode.h, src/wubu_os_create_mode.c, tests/test_wubu_os_create_mode.c, scripts/wubu_os_create_mode_gate.py. Do not edit src/wubu_os_main.c, src/wubu_main.c, or the running lanes' files. If a live CLI hook is required, add a small dedicated entry and document how the merge train should wire it.

Deliverables:
- Apply a harness-controlled creation mode.
- Reject setuid, setgid, and world-writable creation or later widening.
- Deterministic decision trace.
- docs/WUBUOS_CREATE_MODE.md with measured results, source URLs, and honest caveats.
- README.md note for the new path.

FAST FEATURE VERIFICATION only. Do not run the full strict regression; that belongs on the single merge train.
- make -j4 all && make -j4 fast with -Werror
- ./scripts/check_all_headers.sh --json
- your own new/modified test + san suites and the targeted creation-mode gate

Numeric bars: setid_create_accept_count == 0; world_writable_accept_count == 0; mode_widen_accept_count == 0; contract_cases_passed == 100%. If a bar is missed, fix it; do not report a loose pass.

Commit cleanly on feat/phase19-l2-wubuos-create-mode. Do NOT push. Do NOT touch main. Do NOT write directly to the -o output path.
Zero version-number coding and zero hardcoded manifold constants.
