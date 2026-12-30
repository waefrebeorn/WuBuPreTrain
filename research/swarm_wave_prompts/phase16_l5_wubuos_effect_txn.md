# Phase 16 Lane 5: transactions for concurrent wubuos effects

Goal: Leap to the next compounding wubuos subsystem: transactions and locking for concurrent tool effects. Two concurrent effects on the same resource cannot both commit if they conflict, and an aborted transaction leaves no partial effect. Transaction decisions are usable later as wizard-training traces. Do not reimplement the filesystem journal, effect outbox, sender authentication, or versioned memory.

Before designing, do online research with /home/box/.cargo/bin/keenable search and keenable fetch on transactions for concurrent agent effects. Adjacent source already found: Ring-0 by Default: Agents as Operating Systems (AaOS), https://arxiv.org/html/2610.33753v1 (parallel tool calls and sub-agents add concurrency and messaging without locks, transactions, or sender authentication). Use Kevin Bacon adjacency only for techniques that compound into wizard training and wubuos. Do not fabricate sources.

Work ONLY in /workspace/WuBuPreTrain-phase16-l5 on branch feat/phase16-l5-wubuos-effect-txn, created from main 379ea13 unless the worktree already exists.

Disjoint from:
- merge_train_p10_p13, which is finished and waiting to be fast-forwarded; do not touch that worktree or main
- phase16_l1_wubuos_egress_policy
- phase16_l2_wubuos_token_quota
- phase16_l3_wubuos_config_integrity
- phase16_l4_wubuos_sender_auth
- finished filesystem-journal commit 42b15c7 and effect-outbox commit abfd420; do not merge them

Prefer new files: include/wubu_os_effect_txn.h, src/wubu_os_effect_txn.c, tests/test_wubu_os_effect_txn.c, scripts/wubu_os_effect_txn_gate.py. Do not edit src/wubu_os_fs_journal.c, src/wubu_os_effect_outbox.c, src/wubu_os_main.c, src/wubu_main.c, or the running lanes' files. If a live CLI hook is required, add a small dedicated entry and document how the merge train should wire it.

Deliverables:
- Transaction boundary for concurrent effects on one resource, with conflict abort and no partial commit.
- Contract tests: non-conflicting effects commit; conflicting concurrent commit rejected; aborted transaction leaves no partial effect; deterministic decision trace.
- docs/WUBUOS_EFFECT_TXN.md with measured results, source URLs, and honest caveats.
- README.md note for the new path.

FAST FEATURE VERIFICATION only. Do not run the full strict regression; that belongs on the single merge train.
- make -j4 all && make -j4 fast with -Werror
- ./scripts/check_all_headers.sh --json
- your own new/modified test + san suites and the targeted effect-transaction gate

Numeric bars: conflicting_commit_accept_count == 0; partial_abort_effect_count == 0; contract_cases_passed == 100%. If a bar is missed, fix it; do not report a loose pass.

Commit cleanly on feat/phase16-l5-wubuos-effect-txn. Do NOT push. Do NOT touch main. Do NOT write directly to the -o output path.
Zero version-number coding and zero hardcoded manifold constants.
