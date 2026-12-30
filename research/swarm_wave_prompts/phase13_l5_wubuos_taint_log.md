# Phase 13 Lane 5: pre-effect hash-chained taint log for wubuos

Goal: Leap to the next compounding wubuos subsystem beside the running outbox, delegation, and fetched-content lanes: a hash-chained log written before every effect, plus a taint gate that refuses an effect whose inputs are tainted and unreviewed. The log is replayable as wizard-training evidence. Do not reimplement the effect outbox, capability delegation, fetched-content lifecycle, resume provenance, or filesystem journal.

Before designing, do online research with `/home/box/.cargo/bin/keenable search` and `keenable fetch` on taint gates and hash-chained pre-effect logs for agent operating systems. Adjacent source already found: AaOS, https://arxiv.org/abs/2612.14107 (a taint gate and a hash-chained log written before every effect). Use Kevin Bacon adjacency only for techniques that compound into wizard training and wubuos. Do not fabricate sources.

Work ONLY in /workspace/WuBuPreTrain-phase13-l5 on branch feat/phase13-l5-wubuos-taint-log, created from main 379ea13 unless the worktree already exists.

Disjoint from:
- merge_train_p10_p13 (do not touch the merge worktree or main)
- phase13_l2_wubuos_effect_outbox (include/wubu_os_effect_outbox.h, src/wubu_os_effect_outbox.c)
- phase13_l3_wubuos_capability_delegation (include/wubu_os_cap_delegate.h, src/wubu_os_cap_delegate.c)
- phase13_l4_wubuos_fetched_content (include/wubu_os_fetched.h, src/wubu_os_fetched.c)
- finished unmerged commits listed for the merge train; do not merge them

Prefer new files: include/wubu_os_taint_log.h, src/wubu_os_taint_log.c, tests/test_wubu_os_taint_log.c, scripts/wubu_os_taint_log_gate.py. Do not edit src/wubu_os_main.c, src/wubu_main.c, or the other phase 13 lane files. If a live CLI hook is required, add a small dedicated entry and document how the merge train should wire it.

Deliverables:
- Hash-chained log appended before an effect is allowed, and a taint gate that denies tainted unreviewed effects.
- Contract tests: missing pre-log denies the effect; broken hash chain rejected; tainted unreviewed effect denied; reviewed clean effect allowed; replay is deterministic.
- docs/WUBUOS_TAINT_LOG.md with measured results, source URLs, and honest caveats.
- README.md note for the new path.

FAST FEATURE VERIFICATION only. Do not run the full strict regression; that belongs on the single merge train.
- make -j4 all && make -j4 fast with -Werror
- ./scripts/check_all_headers.sh --json
- your own new/modified test + san suites and the targeted taint-log gate

Numeric bars: unlogged_effect_count == 0; broken_chain_accept_count == 0; tainted_unreviewed_accept_count == 0; replay_mismatch_count == 0; contract_cases_passed == 100%. If a bar is missed, fix it; do not report a loose pass.

Commit cleanly on feat/phase13-l5-wubuos-taint-log. Do NOT push. Do NOT touch main. Do NOT write directly to the -o output path.
Zero version-number coding and zero hardcoded manifold constants.
