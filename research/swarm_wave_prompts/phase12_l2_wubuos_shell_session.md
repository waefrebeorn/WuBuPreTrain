# Phase 12 Lane 2: wubuos Persistent Sandboxed Shell Session Manager

Goal: Leap from the finished Phase 11 verifiable RL frontier and the running long-context / mother-seed / frontier-gauntlet lanes to the next compounding wubuos subsystem: a persistent, sandboxed shell session manager for the wubuos OS-agent (catalog P0 WUBU-0801..0803). Sessions must survive across tool turns, fail closed on escape attempts, reap orphan processes, and be callable from the live wubuos CLI rather than remaining a library-only stub.

Before designing, do online research with `/home/box/.cargo/bin/keenable search` and `keenable fetch` on persistent sandboxed agent shell sessions, process-group cleanup, and session replay. Use Kevin Bacon adjacency only to pick techniques that compound into wizard training and wubuos; do not restart already-running lanes.

Work ONLY in /workspace/WuBuPreTrain-phase12-l2 on branch feat/phase12-l2-wubuos-shell-session, created from main ef4d58c unless the worktree already exists.

Disjoint from:
- merge_train_p9_al (do not touch the merge worktree or main)
- phase11_l1_dory_mother_seed
- phase11_l3_longctx_1m
- phase12_l1_opus55_eval_gauntlet
- finished unmerged commits 3c256af (phase10 l4) and 6e42573 (phase11 l2); do not merge them

Deliverables:
- Persistent shell session manager wired into wubuos / wubuos_fast CLI.
- Contract tests for sandbox escape, orphan processes, interrupted sessions, and replay.
- docs/WUBUOS_SHELL_SESSION.md with measured results and honest caveats.
- README.md note for the new CLI path if you add one.

FAST FEATURE VERIFICATION only (do not run the full 43+ gate regression; that belongs on the single merge train):
- make -j4 all && make -j4 fast with -Werror
- ./scripts/check_all_headers.sh --json
- your own new/modified test + san suites and the targeted session-manager gate

Numeric bars: sandbox_escape_count == 0; orphan_process_count == 0; contract_cases_passed == 100%. If a bar is missed, fix it; do not report a loose pass.

Commit cleanly on feat/phase12-l2-wubuos-shell-session. Do NOT push. Do NOT touch main. Do NOT write directly to the -o output path.
Zero version-number coding and zero hardcoded manifold constants.
