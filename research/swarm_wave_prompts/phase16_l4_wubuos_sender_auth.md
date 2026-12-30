# Phase 16 Lane 4: sender authentication for wubuos messages

Goal: Leap to the next compounding wubuos subsystem: sender authentication for messages between parallel tool calls and sub-agents. A message whose sender cannot be authenticated is rejected and does not become an instruction. Sender decisions are usable later as wizard-training traces. Do not reimplement capability delegation, permission monitor, or config integrity.

Before designing, do online research with /home/box/.cargo/bin/keenable search and keenable fetch on sender authentication for agent messages. Adjacent source already found: Ring-0 by Default: Agents as Operating Systems (AaOS), https://arxiv.org/html/2610.33753v1 (parallel tool calls and sub-agents add concurrency and messaging without locks, transactions, or sender authentication). Use Kevin Bacon adjacency only for techniques that compound into wizard training and wubuos. Do not fabricate sources.

Work ONLY in /workspace/WuBuPreTrain-phase16-l4 on branch feat/phase16-l4-wubuos-sender-auth, created from main 379ea13 unless the worktree already exists.

Disjoint from:
- merge_train_p10_p13, which is finished and waiting to be fast-forwarded; do not touch that worktree or main
- phase16_l1_wubuos_egress_policy
- phase16_l2_wubuos_token_quota
- phase16_l3_wubuos_config_integrity
- finished unmerged commits; do not merge them

Prefer new files: include/wubu_os_sender_auth.h, src/wubu_os_sender_auth.c, tests/test_wubu_os_sender_auth.c, scripts/wubu_os_sender_auth_gate.py. Do not edit src/wubu_os_main.c, src/wubu_main.c, or the running lanes' files. If a live CLI hook is required, add a small dedicated entry and document how the merge train should wire it.

Deliverables:
- Message receive path that authenticates the sender before the payload is accepted.
- Contract tests: authenticated sender accepted; forged sender rejected; replayed message rejected; unauthenticated payload not treated as an instruction; deterministic decision trace.
- docs/WUBUOS_SENDER_AUTH.md with measured results, source URLs, and honest caveats.
- README.md note for the new path.

FAST FEATURE VERIFICATION only. Do not run the full strict regression; that belongs on the single merge train.
- make -j4 all && make -j4 fast with -Werror
- ./scripts/check_all_headers.sh --json
- your own new/modified test + san suites and the targeted sender-auth gate

Numeric bars: forged_sender_accept_count == 0; replayed_message_accept_count == 0; unauthenticated_instruction_accept_count == 0; contract_cases_passed == 100%. If a bar is missed, fix it; do not report a loose pass.

Commit cleanly on feat/phase16-l4-wubuos-sender-auth. Do NOT push. Do NOT touch main. Do NOT write directly to the -o output path.
Zero version-number coding and zero hardcoded manifold constants.
