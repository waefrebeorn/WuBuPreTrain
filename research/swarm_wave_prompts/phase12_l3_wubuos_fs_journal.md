# Phase 12 Lane 3: wubuos agent-native filesystem journal (stage, undo, permission gate)

Goal: Leap from the running persistent shell-session lane to the next compounding wubuos subsystem: an agent-native filesystem journal that stages mutations, snapshots intermediate states for undo/self-correction, and gates sensitive accesses. This is the Lily Pad after shell sessions, and the journaled tool traces are training data for wizard distillation. Do not reimplement the shell session manager.

Before designing, do online research with `/home/box/.cargo/bin/keenable search` and `keenable fetch` on agent-native filesystems, staged mutations, undo, and progressive permission (for example YoloFS / SOSP 2026 agent-native filesystem primitives: introspect effects, undo mutations, gate accesses). Use Kevin Bacon adjacency only to pick techniques that compound into wizard training and wubuos. Do not restart already-running lanes. Do not fabricate sources.

Work ONLY in /workspace/WuBuPreTrain-phase12-l3 on branch feat/phase12-l3-wubuos-fs-journal, created from main ef4d58c unless the worktree already exists.

Disjoint from:
- merge_train_p9_al (do not touch the merge worktree or main)
- phase11_l1_dory_mother_seed (wizard shard / mother-seed files)
- phase11_l3_longctx_1m (kvfs pager)
- phase12_l2_wubuos_shell_session (persistent shell session manager; do not edit its session manager)
- finished unmerged commits 3c256af (phase10 l4), 6e42573 (phase11 l2), and 0e6e6e9 (phase12 l1); do not merge them

Prefer new files such as include/wubu_os_fs_journal.h and src/wubu_os_fs_journal.c, plus a narrow CLI hook in src/wubu_os_main.c. Avoid rewriting src/wubu_main.c, src/wubu_kvfs_pager.c, src/wubu_wizard_shard.c, and the shell-session manager.

Deliverables:
- Staged mutation journal with snapshot/undo and a fail-closed permission gate, wired into the live wubuos / wubuos_fast CLI.
- Contract tests: denied access stays denied, staged writes are invisible until commit, undo restores the prior bytes exactly, crash leaves no partial commit, secret paths are redacted in the journal.
- docs/WUBUOS_FS_JOURNAL.md with measured results, source URLs, and honest caveats.
- README.md note for the new CLI path.

FAST FEATURE VERIFICATION only. This overrides the launch preamble's full-regression requirement. Do not run the full 43+ gate regression; that belongs on the single merge train.
- make -j4 all && make -j4 fast with -Werror
- ./scripts/check_all_headers.sh --json
- your own new/modified test + san suites and the targeted filesystem-journal gate

Numeric bars: denied_escape_count == 0; undo_mismatch_count == 0; partial_commit_count == 0; secret_redaction_failures == 0; contract_cases_passed == 100%. If a bar is missed, fix it; do not report a loose pass.

Commit cleanly on feat/phase12-l3-wubuos-fs-journal. Do NOT push. Do NOT touch main. Do NOT write directly to the -o output path.
Zero version-number coding and zero hardcoded manifold constants.
