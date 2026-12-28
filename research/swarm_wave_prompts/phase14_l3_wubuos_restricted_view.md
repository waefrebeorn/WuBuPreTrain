# Phase 14 Lane 3: restricted file view for wubuos agents

Goal: Leap from the finished fetched-content lane (f2d07fc) and the running taint-log, versioned-memory, and note-provenance lanes to the next compounding wubuos subsystem: a restricted file view. An agent task sees only an allowed root, and path resolution fails closed on traversal, symlink escape, and access outside that root. Denied and allowed resolutions are usable later as wizard-training traces. Do not reimplement fetched-content lifecycle, the taint log, versioned memory, note provenance, the shell session manager, or the filesystem journal.

Before designing, do online research with `/home/box/.cargo/bin/keenable search` and `keenable fetch` on restricted file views, chroot or mount-namespace isolation, and agent path confinement. Adjacent source already found: Agents as Operating Systems, https://arxiv.org/html/2610.33753v1 (no restricted file view; the main OS isolation primitive is absent; enforcement is per tool, and the shell can bypass per-tool checks). Use Kevin Bacon adjacency only for techniques that compound into wizard training and wubuos. Do not fabricate sources.

Work ONLY in /workspace/WuBuPreTrain-phase14-l3 on branch feat/phase14-l3-wubuos-restricted-view, created from main 379ea13 unless the worktree already exists.

Disjoint from:
- merge_train_p10_p13 (do not touch the merge worktree or main)
- phase13_l5_wubuos_taint_log (include/wubu_os_taint_log.h, src/wubu_os_taint_log.c)
- phase14_l1_wubuos_versioned_memory (include/wubu_os_versioned_memory.h, src/wubu_os_versioned_memory.c)
- phase14_l2_wubuos_note_provenance (include/wubu_os_note_prov.h, src/wubu_os_note_prov.c)
- finished commits f2d07fc, abfd420, and a7bcbb1; do not merge them

Prefer new files: include/wubu_os_restricted_view.h, src/wubu_os_restricted_view.c, tests/test_wubu_os_restricted_view.c, scripts/wubu_os_restricted_view_gate.py. Do not edit src/wubu_os_main.c, src/wubu_main.c, src/wubu_os_shell.c, or the running lanes' files. If a live CLI hook is required, add a small dedicated entry and document how the merge train should wire it.

Deliverables:
- Restricted file view rooted at an allowed directory, with fail-closed rejection of .. traversal, absolute paths outside the root, and symlink escape.
- Contract tests: in-root path allowed; dot-dot escape denied; absolute outside path denied; symlink escape denied; deterministic resolution.
- docs/WUBUOS_RESTRICTED_VIEW.md with measured results, source URLs, and honest caveats.
- README.md note for the new path.

FAST FEATURE VERIFICATION only. Do not run the full strict regression; that belongs on the single merge train.
- make -j4 all && make -j4 fast with -Werror
- ./scripts/check_all_headers.sh --json
- your own new/modified test + san suites and the targeted restricted-view gate

Numeric bars: traversal_escape_count == 0; symlink_escape_count == 0; outside_root_accept_count == 0; contract_cases_passed == 100%. If a bar is missed, fix it; do not report a loose pass.

Commit cleanly on feat/phase14-l3-wubuos-restricted-view. Do NOT push. Do NOT touch main. Do NOT write directly to the -o output path.
Zero version-number coding and zero hardcoded manifold constants.
