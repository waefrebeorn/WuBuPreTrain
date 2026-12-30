# Phase 14 Lane 2: reviewed note provenance for wubuos memory

Goal: Leap to the next compounding wubuos subsystem beside versioned memory: note provenance and review before a stored note can be loaded later as an instruction. Unreviewed notes stay quarantined. Provenance records are usable as wizard-training traces. Do not reimplement versioned memory, fetched-content lifecycle, the taint log, or capability delegation.

Before designing, do online research with `/home/box/.cargo/bin/keenable search` and `keenable fetch` on governed agent memory, note provenance, and review before reload. Adjacent sources already found: Agents as Operating Systems, https://arxiv.org/html/2610.33753v1 (notes are written without review and load later as instructions; still needed: review, provenance, per-task scope, and deletion of derived copies), and SSGM, https://arxiv.org/pdf/2612.20681 (governed memory). Use Kevin Bacon adjacency only for techniques that compound into wizard training and wubuos. Do not fabricate sources.

Work ONLY in /workspace/WuBuPreTrain-phase14-l2 on branch feat/phase14-l2-wubuos-note-provenance, created from main 379ea13 unless the worktree already exists.

Disjoint from:
- merge_train_p10_p13 (do not touch the merge worktree or main)
- phase13_l4_wubuos_fetched_content (include/wubu_os_fetched.h, src/wubu_os_fetched.c)
- phase13_l5_wubuos_taint_log (include/wubu_os_taint_log.h, src/wubu_os_taint_log.c)
- phase14_l1_wubuos_versioned_memory (include/wubu_os_versioned_memory.h, src/wubu_os_versioned_memory.c)
- finished commits abfd420 and a7bcbb1; do not merge them

Prefer new files: include/wubu_os_note_prov.h, src/wubu_os_note_prov.c, tests/test_wubu_os_note_prov.c, scripts/wubu_os_note_prov_gate.py. Do not edit src/wubu_os_main.c, src/wubu_main.c, or the other new lane files. If a live CLI hook is required, add a small dedicated entry and document how the merge train should wire it.

Deliverables:
- Note store that records provenance, keeps unreviewed notes quarantined, and refuses to load an unreviewed note as an instruction.
- Contract tests: unreviewed note cannot be loaded as instruction; reviewed note can; missing provenance rejected; cross-task note rejected; derived copies deleted with the source.
- docs/WUBUOS_NOTE_PROVENANCE.md with measured results, source URLs, and honest caveats.
- README.md note for the new path.

FAST FEATURE VERIFICATION only. Do not run the full strict regression; that belongs on the single merge train.
- make -j4 all && make -j4 fast with -Werror
- ./scripts/check_all_headers.sh --json
- your own new/modified test + san suites and the targeted note-provenance gate

Numeric bars: unreviewed_instruction_load_count == 0; missing_provenance_accept_count == 0; cross_task_note_accept_count == 0; derived_copy_leak_count == 0; contract_cases_passed == 100%. If a bar is missed, fix it; do not report a loose pass.

Commit cleanly on feat/phase14-l2-wubuos-note-provenance. Do NOT push. Do NOT touch main. Do NOT write directly to the -o output path.
Zero version-number coding and zero hardcoded manifold constants.
