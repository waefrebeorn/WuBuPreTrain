# Phase 18 Lane 2: path revalidation at use time for wubuos

Goal: Leap to the next compounding wubuos subsystem: close the time-of-check to time-of-use gap on filesystem paths. A path that was allowed at check time is bound to the inode and digest observed then. At use time the path is revalidated. If the path now resolves through a different inode, a replaced symlink, or different bytes, the effect fails closed and is not applied. Revalidation decisions are usable later as wizard-training traces. Do not reimplement the rooted restricted file view, the filesystem journal, concurrent effect transactions, or process-level mediation.

Before designing, do online research with /home/box/.cargo/bin/keenable search and keenable fetch on time-of-check time-of-use path races and symlink replacement between check and use. Adjacent source already used by nearby lanes: Ring-0 by Default: Agents as Operating Systems (AaOS), https://arxiv.org/html/2610.33753v1 (file protections are mostly missing, and a concurrent change can be overwritten). Use Kevin Bacon adjacency only for techniques that compound into wizard training and wubuos. Do not fabricate sources.

Work ONLY in /workspace/WuBuPreTrain-phase18-l2 on branch feat/phase18-l2-wubuos-path-revalidate, created from main 76f736d unless the worktree already exists.

Disjoint from:
- merge_train_p13_p16 (do not touch the merge worktree or main)
- phase17_l4_wubuos_secret_isolation
- phase17_l5_wubuos_approval_bind
- phase18_l1_wubuos_resource_quota
- finished unmerged commits 6aae97d, 1fb4f30, 623466e, 8610b1a, e880014, a3f62f3, and 20b4706; do not merge them

Prefer new files: include/wubu_os_path_revalidate.h, src/wubu_os_path_revalidate.c, tests/test_wubu_os_path_revalidate.c, scripts/wubu_os_path_revalidate_gate.py. Do not edit src/wubu_os_main.c, src/wubu_main.c, or the running lanes' files. If a live CLI hook is required, add a small dedicated entry and document how the merge train should wire it.

Deliverables:
- Bind an allowed path to the inode and digest observed at check time.
- Revalidate at use time and reject a replaced inode, a swapped symlink, or changed bytes.
- Do not apply the effect when revalidation fails.
- Deterministic decision trace.
- docs/WUBUOS_PATH_REVALIDATE.md with measured results, source URLs, and honest caveats.
- README.md note for the new path.

FAST FEATURE VERIFICATION only. Do not run the full strict regression; that belongs on the single merge train.
- make -j4 all && make -j4 fast with -Werror
- ./scripts/check_all_headers.sh --json
- your own new/modified test + san suites and the targeted path-revalidation gate

Numeric bars: swapped_inode_accept_count == 0; swapped_symlink_accept_count == 0; changed_bytes_accept_count == 0; contract_cases_passed == 100%. If a bar is missed, fix it; do not report a loose pass.

Commit cleanly on feat/phase18-l2-wubuos-path-revalidate. Do NOT push. Do NOT touch main. Do NOT write directly to the -o output path.
Zero version-number coding and zero hardcoded manifold constants.
