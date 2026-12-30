# Phase 17 Lane 2: tool-schema contract for wubuos

Goal: Leap to the next compounding wubuos subsystem: tool schemas treated as contracts rather than free natural-language text. A tool call is admitted only when its arguments match the pinned schema contract. A schema that changed after pinning, an argument that violates the pinned schema, or a schema that carries an instruction payload fails closed. Schema decisions are usable later as wizard-training traces. Do not reimplement driver-description admission, skill admission, or fetched-content checks.

Before designing, do online research with /home/box/.cargo/bin/keenable search and keenable fetch on tool-schema contracts. Adjacent sources already found: Ring-0 by Default: Agents as Operating Systems (AaOS), https://arxiv.org/html/2610.33753v1 (tool schemas are natural-language contracts), and JSON Contracts, https://github.com/json-contracts/json-contracts. Use Kevin Bacon adjacency only for techniques that compound into wizard training and wubuos. Do not fabricate sources.

Work ONLY in /workspace/WuBuPreTrain-phase17-l2 on branch feat/phase17-l2-wubuos-schema-contract, created from main 76f736d unless the worktree already exists.

Disjoint from:
- merge_train_p13_p16 (do not touch the merge worktree or main)
- phase16_l6_wubuos_principal
- phase17_l1_wubuos_driver_desc
- phase17_l3_wubuos_audit_log
- finished unmerged commits 1fb4f30, 6aae97d, and 623466e; do not merge them

Prefer new files: include/wubu_os_schema_contract.h, src/wubu_os_schema_contract.c, tests/test_wubu_os_schema_contract.c, scripts/wubu_os_schema_contract_gate.py. Do not edit src/wubu_os_main.c, src/wubu_main.c, or the running lanes' files. If a live CLI hook is required, add a small dedicated entry and document how the merge train should wire it.

Deliverables:
- Pin a tool schema contract at admission.
- A changed schema after pinning fails closed.
- Arguments that violate the pinned schema fail closed.
- A schema containing an embedded instruction payload fails closed.
- Deterministic decision trace.
- docs/WUBUOS_SCHEMA_CONTRACT.md with measured results, source URLs, and honest caveats.
- README.md note for the new path.

FAST FEATURE VERIFICATION only. Do not run the full strict regression; that belongs on the single merge train.
- make -j4 all && make -j4 fast with -Werror
- ./scripts/check_all_headers.sh --json
- your own new/modified test + san suites and the targeted schema-contract gate

Numeric bars: changed_schema_accept_count == 0; schema_violation_accept_count == 0; instruction_schema_accept_count == 0; contract_cases_passed == 100%. If a bar is missed, fix it; do not report a loose pass.

Commit cleanly on feat/phase17-l2-wubuos-schema-contract. Do NOT push. Do NOT touch main. Do NOT write directly to the -o output path.
Zero version-number coding and zero hardcoded manifold constants.
