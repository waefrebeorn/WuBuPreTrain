# Phase 18 Lane 6: descriptor inheritance control for wubuos

Goal: Leap to the next compounding wubuos subsystem: control which open descriptors a child process inherits. A child starts with only the descriptors the harness explicitly passes. An inherited descriptor outside that pass list, including a descriptor opened by another task, is closed before exec, and a launch that would keep a forbidden descriptor fails closed. Inheritance decisions are usable later as wizard-training traces. Do not reimplement the per-task descriptor cap, environment sanitization, process mediation, or namespaces.

Before designing, do online research with /home/box/.cargo/bin/keenable search and keenable fetch on close-on-exec and restricting file descriptor inheritance for child processes. Adjacent source already used by nearby lanes: Ring-0 by Default: Agents as Operating Systems (AaOS), https://arxiv.org/html/2610.33753v1. Use Kevin Bacon adjacency only for techniques that compound into wizard training and wubuos. Do not fabricate sources.

Work ONLY in /workspace/WuBuPreTrain-phase18-l6 on branch feat/phase18-l6-wubuos-fd-inherit, created from main 76f736d unless the worktree already exists.

Disjoint from:
- merge_train_p13_p16 (do not touch the merge worktree or main)
- phase18_l3_wubuos_namespace
- phase18_l4_wubuos_env_sanitize
- phase18_l5_wubuos_resolved_egress
- finished unmerged commits 6aae97d, 1fb4f30, 623466e, 8610b1a, e880014, a3f62f3, 20b4706, 79a0b11, 489f145, f2b7c38, and 7e332f3; do not merge them

Prefer new files: include/wubu_os_fd_inherit.h, src/wubu_os_fd_inherit.c, tests/test_wubu_os_fd_inherit.c, scripts/wubu_os_fd_inherit_gate.py. Do not edit src/wubu_os_main.c, src/wubu_main.c, or the running lanes' files. If a live CLI hook is required, add a small dedicated entry and document how the merge train should wire it.

Deliverables:
- Pass only explicitly allowed descriptors to a child.
- Close descriptors outside the pass list before exec, including descriptors owned by another task.
- Fail closed if a forbidden descriptor would remain open.
- Deterministic decision trace.
- docs/WUBUOS_FD_INHERIT.md with measured results, source URLs, and honest caveats.
- README.md note for the new path.

FAST FEATURE VERIFICATION only. Do not run the full strict regression; that belongs on the single merge train.
- make -j4 all && make -j4 fast with -Werror
- ./scripts/check_all_headers.sh --json
- your own new/modified test + san suites and the targeted descriptor-inheritance gate

Numeric bars: forbidden_inherit_accept_count == 0; cross_task_inherit_accept_count == 0; contract_cases_passed == 100%. If a bar is missed, fix it; do not report a loose pass.

Commit cleanly on feat/phase18-l6-wubuos-fd-inherit. Do NOT push. Do NOT touch main. Do NOT write directly to the -o output path.
Zero version-number coding and zero hardcoded manifold constants.
