# Phase 14 Lane 1: versioned wubuos memory with read-modify-write checks

Goal: Leap from the finished capability-delegation lane (a7bcbb1) and the running fetched-content and taint-log lanes to the next compounding wubuos subsystem: versioned agent memory. Every read-modify-write checks the version it read, and a stale write fails closed instead of overwriting a concurrent edit. Versioned memory records are usable later as wizard-training traces. Do not reimplement fetched-content lifecycle, the taint log, capability delegation, or the effect outbox.

Before designing, do online research with `/home/box/.cargo/bin/keenable search` and `keenable fetch` on versioned agent memory and read-modify-write conflict checks. Adjacent source already found: Agents as Operating Systems, https://arxiv.org/html/2610.33753v1 (a read-modify-write overwrites a concurrent edit unless the tool adds a version check). Use Kevin Bacon adjacency only for techniques that compound into wizard training and wubuos. Do not fabricate sources.

Work ONLY in /workspace/WuBuPreTrain-phase14-l1 on branch feat/phase14-l1-wubuos-versioned-memory, created from main 379ea13 unless the worktree already exists.

Disjoint from:
- merge_train_p10_p13 (do not touch the merge worktree or main)
- phase13_l4_wubuos_fetched_content (include/wubu_os_fetched.h, src/wubu_os_fetched.c)
- phase13_l5_wubuos_taint_log (include/wubu_os_taint_log.h, src/wubu_os_taint_log.c)
- finished commits abfd420 and a7bcbb1; do not merge them

Prefer new files: include/wubu_os_versioned_memory.h, src/wubu_os_versioned_memory.c, tests/test_wubu_os_versioned_memory.c, scripts/wubu_os_versioned_memory_gate.py. Do not edit src/wubu_os_main.c, src/wubu_main.c, or the running lanes' files. If a live CLI hook is required, add a small dedicated entry and document how the merge train should wire it.

Deliverables:
- Versioned memory store: reads return a version, writes succeed only if the expected version matches, stale writes are rejected, and history can roll back one version.
- Contract tests: matching version writes; stale write rejected; concurrent overwrite prevented; rollback restores prior bytes; deterministic replay.
- docs/WUBUOS_VERSIONED_MEMORY.md with measured results, source URLs, and honest caveats.
- README.md note for the new path.

FAST FEATURE VERIFICATION only. Do not run the full strict regression; that belongs on the single merge train.
- make -j4 all && make -j4 fast with -Werror
- ./scripts/check_all_headers.sh --json
- your own new/modified test + san suites and the targeted versioned-memory gate

Numeric bars: stale_write_accept_count == 0; lost_update_count == 0; rollback_mismatch_count == 0; contract_cases_passed == 100%. If a bar is missed, fix it; do not report a loose pass.

Commit cleanly on feat/phase14-l1-wubuos-versioned-memory. Do NOT push. Do NOT touch main. Do NOT write directly to the -o output path.
Zero version-number coding and zero hardcoded manifold constants.
