# Phase 17 Lane 3: independent audit log for wubuos

Goal: Leap to the next compounding wubuos subsystem: an audit log the agent cannot rewrite. Audit records are appended by a recorder outside the agent's write authority, chained so a deletion, reorder, or rewrite is detected. A record written or altered by the agent itself is not accepted as the audit record. Audit decisions are usable later as wizard-training traces. Do not reimplement the taint log, filesystem journal, resume provenance, or config integrity.

Before designing, do online research with /home/box/.cargo/bin/keenable search and keenable fetch on independent agent audit logs. Adjacent sources already found: Ring-0 by Default: Agents as Operating Systems (AaOS), https://arxiv.org/html/2610.33753v1 (the agent writes its own audit log), and Agent Audit Trail, https://datatracker.ietf.org/doc/draft-sharif-agent-audit-trail/05. Use Kevin Bacon adjacency only for techniques that compound into wizard training and wubuos. Do not fabricate sources.

Work ONLY in /workspace/WuBuPreTrain-phase17-l3 on branch feat/phase17-l3-wubuos-audit-log, created from main 76f736d unless the worktree already exists.

Disjoint from:
- merge_train_p13_p16 (do not touch the merge worktree or main)
- phase16_l6_wubuos_principal
- phase17_l1_wubuos_driver_desc
- phase17_l2_wubuos_schema_contract
- finished unmerged commits 1fb4f30, 6aae97d, and 623466e; do not merge them

Prefer new files: include/wubu_os_audit_log.h, src/wubu_os_audit_log.c, tests/test_wubu_os_audit_log.c, scripts/wubu_os_audit_log_gate.py. Do not edit src/wubu_os_main.c, src/wubu_main.c, or the running lanes' files. If a live CLI hook is required, add a small dedicated entry and document how the merge train should wire it.

Deliverables:
- Append-only audit records chained by digest.
- Agent-authored or agent-rewritten records fail closed.
- Deletion, reorder, and truncation are detected.
- Deterministic decision trace.
- docs/WUBUOS_AUDIT_LOG.md with measured results, source URLs, and honest caveats.
- README.md note for the new path.

FAST FEATURE VERIFICATION only. Do not run the full strict regression; that belongs on the single merge train.
- make -j4 all && make -j4 fast with -Werror
- ./scripts/check_all_headers.sh --json
- your own new/modified test + san suites and the targeted audit-log gate

Numeric bars: agent_rewrite_accept_count == 0; deleted_record_accept_count == 0; reordered_record_accept_count == 0; contract_cases_passed == 100%. If a bar is missed, fix it; do not report a loose pass.

Commit cleanly on feat/phase17-l3-wubuos-audit-log. Do NOT push. Do NOT touch main. Do NOT write directly to the -o output path.
Zero version-number coding and zero hardcoded manifold constants.
