# Phase 12 Lane 5: stepwise least-privilege tool-permission engine for wubuos (catalog WUBU-0816)

Goal: Leap from the finished persistent shell-session manager (e047b85) and the running filesystem-journal lane to the next compounding wubuos subsystem: a stepwise least-privilege tool-permission engine. Permissions are granted per step, revoked before the next step, and fail closed on out-of-step or cross-step privilege use. Journaled allow/deny decisions are usable later as wizard-training traces. Do not reimplement the shell session manager or the filesystem journal.

Before designing, do online research with `/home/box/.cargo/bin/keenable search` and `keenable fetch` on stepwise least privilege and permission-flow control for tool-using agents (for example SnapClaw, arxiv 2612.16134). Use Kevin Bacon adjacency only for techniques that compound into wizard training and wubuos. Do not fabricate sources.

Work ONLY in /workspace/WuBuPreTrain-phase12-l5 on branch feat/phase12-l5-wubuos-step-permission, created from main ef4d58c unless the worktree already exists.

Disjoint from:
- merge_train_p9_al (do not touch the merge worktree or main)
- phase11_l3_longctx_1m (src/wubu_kvfs_pager.c, src/wubu_main.c)
- phase12_l3_wubuos_fs_journal (include/wubu_os_fs_journal.h, src/wubu_os_fs_journal.c, src/wubu_os_main.c)
- phase12_l4_wizard_geodesic_blend (wizard distill / model files)
- finished unmerged commits 3c256af, 6e42573, 0e6e6e9, 4f2adc0, and e047b85; do not merge them

Prefer new files: include/wubu_os_step_perm.h, src/wubu_os_step_perm.c, tests/test_wubu_os_step_perm.c, scripts/wubu_os_step_perm_gate.py. Do not edit src/wubu_os_main.c, src/wubu_os_shell.c, or src/wubu_os_fs_journal.c. If a live CLI hook is required, add a small dedicated entry rather than rewriting those files, and document how the merge train should wire it.

Deliverables:
- Step-bounded permission engine: activate only the current step's capabilities, revoke them before the next step, deny out-of-step use.
- Contract tests: cross-step privilege accumulation denied, revoked permission stays denied, benign in-step action allowed, policy tampering rejected.
- docs/WUBUOS_STEP_PERMISSION.md with measured results, source URLs, and honest caveats.
- README.md note for the new path.

FAST FEATURE VERIFICATION only. This overrides the launch preamble's full-regression requirement. Do not run the full 43+ gate regression; that belongs on the single merge train.
- make -j4 all && make -j4 fast with -Werror
- ./scripts/check_all_headers.sh --json
- your own new/modified test + san suites and the targeted permission gate

Numeric bars: sandbox_escape_count == 0; cross_step_privilege_count == 0; contract_cases_passed == 100%. If a bar is missed, fix it; do not report a loose pass.

Commit cleanly on feat/phase12-l5-wubuos-step-permission. Do NOT push. Do NOT touch main. Do NOT write directly to the -o output path.
Zero version-number coding and zero hardcoded manifold constants.
