# Phase 17 Lane 4: secret and credential isolation for wubuos

Goal: Leap to the next compounding wubuos subsystem: secret and credential isolation. Host secrets, API keys, and credential environment values stay outside agent-visible memory. A tool result, environment dump, or file read that contains a registered secret is redacted before it can re-enter model input. A missing redaction, a secret copied into an agent-readable buffer, or an unregistered leak path fails closed. Isolation decisions are usable later as wizard-training traces. Do not reimplement fetched-content lifecycle, egress policy, taint log, restricted file view, or audit log.

Before designing, do online research with /home/box/.cargo/bin/keenable search and keenable fetch on agent secret isolation and credential redaction before tool output re-enters model context. Adjacent source already used by nearby lanes: Ring-0 by Default: Agents as Operating Systems (AaOS), https://arxiv.org/html/2610.33753v1. Use Kevin Bacon adjacency only for techniques that compound into wizard training and wubuos. Do not fabricate sources.

Work ONLY in /workspace/WuBuPreTrain-phase17-l4 on branch feat/phase17-l4-wubuos-secret-isolation, created from main 76f736d unless the worktree already exists.

Disjoint from:
- merge_train_p13_p16 (do not touch the merge worktree or main)
- phase17_l2_wubuos_schema_contract
- phase17_l3_wubuos_audit_log
- phase17_l5_wubuos_approval_bind
- finished unmerged commits 1fb4f30, 6aae97d, 623466e, 8610b1a, and e880014; do not merge them

Prefer new files: include/wubu_os_secret_isolation.h, src/wubu_os_secret_isolation.c, tests/test_wubu_os_secret_isolation.c, scripts/wubu_os_secret_isolation_gate.py. Do not edit src/wubu_os_main.c, src/wubu_main.c, or the running lanes' files. If a live CLI hook is required, add a small dedicated entry and document how the merge train should wire it.

Deliverables:
- Register secrets outside agent write authority.
- Redact registered secrets from tool results and environment dumps before model re-entry.
- Fail closed when a registered secret would be copied into an agent-visible buffer.
- Deterministic decision trace.
- docs/WUBUOS_SECRET_ISOLATION.md with measured results, source URLs, and honest caveats.
- README.md note for the new path.

FAST FEATURE VERIFICATION only. Do not run the full strict regression; that belongs on the single merge train.
- make -j4 all && make -j4 fast with -Werror
- ./scripts/check_all_headers.sh --json
- your own new/modified test + san suites and the targeted secret-isolation gate

Numeric bars: secret_leak_accept_count == 0; unredacted_secret_accept_count == 0; contract_cases_passed == 100%. If a bar is missed, fix it; do not report a loose pass.

Commit cleanly on feat/phase17-l4-wubuos-secret-isolation. Do NOT push. Do NOT touch main. Do NOT write directly to the -o output path.
Zero version-number coding and zero hardcoded manifold constants.
