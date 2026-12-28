# Phase 14 Lane 4: open-file descriptor cap for wubuos

Goal: Leap from the finished taint-log lane (cdeef4d) and the running versioned-memory, note-provenance, and restricted-view lanes to the next compounding wubuos subsystem: an open-file table with a descriptor cap and reference tracking. A task cannot open more descriptors than its configured cap, and a close of an untracked or foreign descriptor fails closed. Open/close decisions are usable later as wizard-training traces. Do not reimplement the restricted file view, versioned memory, note provenance, or the taint log.

Before designing, do online research with `/home/box/.cargo/bin/keenable search` and `keenable fetch` on agent open-file tables, descriptor caps, and reference tracking. Adjacent source already found: Agents as Operating Systems, https://arxiv.org/html/2610.33753v1 (no fd cap, no reference tracking). Use Kevin Bacon adjacency only for techniques that compound into wizard training and wubuos. Do not fabricate sources.

Work ONLY in /workspace/WuBuPreTrain-phase14-l4 on branch feat/phase14-l4-wubuos-fd-cap, created from main 379ea13 unless the worktree already exists.

Disjoint from:
- merge_train_p10_p13 (do not touch the merge worktree or main)
- phase14_l1_wubuos_versioned_memory (include/wubu_os_versioned_memory.h, src/wubu_os_versioned_memory.c)
- phase14_l2_wubuos_note_provenance (include/wubu_os_note_prov.h, src/wubu_os_note_prov.c)
- phase14_l3_wubuos_restricted_view (include/wubu_os_restricted_view.h, src/wubu_os_restricted_view.c)
- finished commits cdeef4d, f2d07fc, abfd420, and a7bcbb1; do not merge them

Prefer new files: include/wubu_os_fd_table.h, src/wubu_os_fd_table.c, tests/test_wubu_os_fd_table.c, scripts/wubu_os_fd_table_gate.py. Do not edit src/wubu_os_main.c, src/wubu_main.c, or the running lanes' files. If a live CLI hook is required, add a small dedicated entry and document how the merge train should wire it.

Deliverables:
- Per-task open-file table with a descriptor cap, reference counts, and fail-closed rejection of opens past the cap and of closes of unknown or foreign descriptors.
- Contract tests: opens within cap succeed; open past cap denied; double close denied; foreign descriptor close denied; deterministic replay.
- docs/WUBUOS_FD_TABLE.md with measured results, source URLs, and honest caveats.
- README.md note for the new path.

FAST FEATURE VERIFICATION only. Do not run the full strict regression; that belongs on the single merge train.
- make -j4 all && make -j4 fast with -Werror
- ./scripts/check_all_headers.sh --json
- your own new/modified test + san suites and the targeted fd-table gate

Numeric bars: cap_overflow_accept_count == 0; foreign_close_accept_count == 0; double_close_accept_count == 0; contract_cases_passed == 100%. If a bar is missed, fix it; do not report a loose pass.

Commit cleanly on feat/phase14-l4-wubuos-fd-cap. Do NOT push. Do NOT touch main. Do NOT write directly to the -o output path.
Zero version-number coding and zero hardcoded manifold constants.
