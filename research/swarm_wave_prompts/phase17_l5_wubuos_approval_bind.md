# Phase 17 Lane 5: approval binding for irreversible wubuos effects

Goal: Leap to the next compounding wubuos subsystem: approval binding for irreversible effects. An irreversible effect commits only when an approval is bound to the digest of that exact effect. An approval for a different effect, a reused approval, a tampered approval, or a missing approval fails closed and does not release the effect. Approval decisions are usable later as wizard-training traces. Do not reimplement the irreversible-effect outbox, stepwise permissions, permission monitor, effect transactions, or principal identity.

Before designing, do online research with /home/box/.cargo/bin/keenable search and keenable fetch on binding human or policy approval to the digest of one irreversible agent effect. Adjacent source already used by nearby lanes: Ring-0 by Default: Agents as Operating Systems (AaOS), https://arxiv.org/html/2610.33753v1. Use Kevin Bacon adjacency only for techniques that compound into wizard training and wubuos. Do not fabricate sources.

Work ONLY in /workspace/WuBuPreTrain-phase17-l5 on branch feat/phase17-l5-wubuos-approval-bind, created from main 76f736d unless the worktree already exists.

Disjoint from:
- merge_train_p13_p16 (do not touch the merge worktree or main)
- phase17_l2_wubuos_schema_contract
- phase17_l3_wubuos_audit_log
- phase17_l4_wubuos_secret_isolation
- finished unmerged commits 1fb4f30, 6aae97d, 623466e, 8610b1a, and e880014; do not merge them

Prefer new files: include/wubu_os_approval_bind.h, src/wubu_os_approval_bind.c, tests/test_wubu_os_approval_bind.c, scripts/wubu_os_approval_bind_gate.py. Do not edit src/wubu_os_main.c, src/wubu_main.c, or the running lanes' files. If a live CLI hook is required, add a small dedicated entry and document how the merge train should wire it.

Deliverables:
- Bind an approval to the digest of one exact irreversible effect.
- Reject an approval for a different effect, a reused approval, a tampered approval, and a missing approval.
- Do not release the effect when approval fails.
- Deterministic decision trace.
- docs/WUBUOS_APPROVAL_BIND.md with measured results, source URLs, and honest caveats.
- README.md note for the new path.

FAST FEATURE VERIFICATION only. Do not run the full strict regression; that belongs on the single merge train.
- make -j4 all && make -j4 fast with -Werror
- ./scripts/check_all_headers.sh --json
- your own new/modified test + san suites and the targeted approval-binding gate

Numeric bars: mismatched_approval_accept_count == 0; reused_approval_accept_count == 0; missing_approval_accept_count == 0; contract_cases_passed == 100%. If a bar is missed, fix it; do not report a loose pass.

Commit cleanly on feat/phase17-l5-wubuos-approval-bind. Do NOT push. Do NOT touch main. Do NOT write directly to the -o output path.
Zero version-number coding and zero hardcoded manifold constants.
