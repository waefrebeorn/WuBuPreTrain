# Phase 14 Lane 5: process-level effect mediation for wubuos

Goal: Leap from the finished versioned-memory lane (c17e5f8) and note-provenance lane (c240081) to the next compounding wubuos subsystem: process-level mediation. Typed tools, shells, and child processes cross one kernel-controlled boundary, and an effect that bypasses that boundary fails closed. Mediation decisions are usable later as wizard-training traces. Do not reimplement the restricted file view, fd table, versioned memory, or note provenance.

Before designing, do online research with `/home/box/.cargo/bin/keenable search` and `keenable fetch` on process-level mediation for agent operating systems. Adjacent source already found: AaOS, https://arxiv.org/abs/2612.14107 (process-level mediation confines typed tools, shells, and child processes to one kernel-controlled boundary). Use Kevin Bacon adjacency only for techniques that compound into wizard training and wubuos. Do not fabricate sources.

Work ONLY in /workspace/WuBuPreTrain-phase14-l5 on branch feat/phase14-l5-wubuos-process-mediation, created from main 379ea13 unless the worktree already exists.

Disjoint from:
- merge_train_p10_p13 (do not touch the merge worktree or main)
- phase14_l3_wubuos_restricted_view (include/wubu_os_restricted_view.h, src/wubu_os_restricted_view.c)
- phase14_l4_wubuos_fd_cap (include/wubu_os_fd_table.h, src/wubu_os_fd_table.c)
- finished commits c17e5f8, c240081, cdeef4d, f2d07fc, abfd420, and a7bcbb1; do not merge them

Prefer new files: include/wubu_os_mediate.h, src/wubu_os_mediate.c, tests/test_wubu_os_mediate.c, scripts/wubu_os_mediate_gate.py. Do not edit src/wubu_os_main.c, src/wubu_main.c, or the running lanes' files. If a live CLI hook is required, add a small dedicated entry and document how the merge train should wire it.

Deliverables:
- One mediation boundary for typed tools, shell commands, and child processes, with fail-closed denial of unmediated effects and of child processes that escape the boundary.
- Contract tests: mediated tool allowed; unmediated shell effect denied; escaped child denied; deterministic decision log.
- docs/WUBUOS_PROCESS_MEDIATION.md with measured results, source URLs, and honest caveats.
- README.md note for the new path.

FAST FEATURE VERIFICATION only. Do not run the full strict regression; that belongs on the single merge train.
- make -j4 all && make -j4 fast with -Werror
- ./scripts/check_all_headers.sh --json
- your own new/modified test + san suites and the targeted mediation gate

Numeric bars: unmediated_effect_accept_count == 0; child_escape_accept_count == 0; contract_cases_passed == 100%. If a bar is missed, fix it; do not report a loose pass.

Commit cleanly on feat/phase14-l5-wubuos-process-mediation. Do NOT push. Do NOT touch main. Do NOT write directly to the -o output path.
Zero version-number coding and zero hardcoded manifold constants.
